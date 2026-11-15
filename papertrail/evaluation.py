"""通过真实 MCP 执行固定问题集的关键词、向量与混合检索评测。"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from statistics import mean
from typing import Any, Awaitable, Callable

from papertrail.config import ROOT, Settings
from papertrail.mcp_client import connect_library


def score_case(case: dict[str, Any], matches: list[dict[str, Any]]) -> dict[str, Any]:
    r"""计算文档召回、参考页命中与倒数排名。

    使用 :math:`R@k=|D_{expected}\cap D_{retrieved}|/|D_{expected}|`
    与 :math:`RR=1/\min(rank_{relevant})`。
    """
    expected = set(case["expected_papers"])
    retrieved = {item["paper_id"] for item in matches}
    ranks = [
        rank for rank, item in enumerate(matches, 1) if item["paper_id"] in expected
    ]
    pages = set(case.get("expected_pages", []))
    return {
        "document_recall": len(expected & retrieved) / len(expected)
        if expected
        else None,
        "page_hit": float(
            any(
                item["paper_id"] in expected and item["page"] in pages
                for item in matches
            )
        )
        if pages
        else None,
        "reciprocal_rank": 1.0 / min(ranks) if ranks else 0.0,
        "negative_hit": bool(matches) if not case["answerable"] else None,
    }


async def evaluate_retrieval(
    settings: Settings,
    mode: str = "all",
    on_event: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    benchmark_path: Path | None = None,
) -> dict[str, Any]:
    """运行真实检索评测，不调用聊天模型或将得分包装为答案准确率。

    Parameters
    ----------
    settings : Settings
        论文库和云端向量接口配置。
    mode : str
        keyword、dense、hybrid 或 all。
    on_event : callable | None
        向界面报告已完成题目数。
    benchmark_path : pathlib.Path | None
        测试时可注入小型基准。

    Returns
    -------
    dict
        各模式的实际指标、逐题记录与报告路径。
    """
    if mode not in {"keyword", "dense", "hybrid", "all"}:
        raise ValueError("评测模式不合法。")
    benchmark = json.loads(
        (benchmark_path or ROOT / "evaluation" / "benchmark.json").read_text(
            encoding="utf-8"
        )
    )
    cases = benchmark["cases"]
    modes = ["keyword", "dense", "hybrid"] if mode == "all" else [mode]
    summaries, details = [], []
    async with connect_library(settings) as client:
        inventory = await client.call("list_papers", {})
        available = {paper["paper_id"] for paper in inventory["papers"]}
        required = {paper for case in cases for paper in case["expected_papers"]}
        if not required.issubset(available):
            raise ValueError("当前资料库缺少评测使用的固定版本演示论文。")
        total, completed = len(cases) * len(modes), 0
        for current_mode in modes:
            if current_mode != "keyword" and not settings.embedding_enabled:
                summaries.append(
                    {
                        "mode": current_mode,
                        "status": "skipped",
                        "reason": "云端 Embedding 未配置",
                    }
                )
                completed += len(cases)
                continue
            scores, latencies = [], []
            for case in cases:
                started = time.perf_counter()
                response = await client.call(
                    "search_passages",
                    {
                        "query": case["question"],
                        "top_k": benchmark.get("top_k", 5),
                        "mode": current_mode,
                    },
                )
                elapsed = time.perf_counter() - started
                score = score_case(case, response["matches"])
                scores.append(score)
                latencies.append(elapsed)
                details.append(
                    {
                        "id": case["id"],
                        "question": case["question"],
                        "mode": current_mode,
                        **score,
                        "latency_seconds": elapsed,
                        "retrieved": [
                            {
                                "paper_id": item["paper_id"],
                                "page": item["page"],
                                "chunk_id": item["chunk_id"],
                            }
                            for item in response["matches"]
                        ],
                    }
                )
                completed += 1
                if on_event:
                    await on_event(
                        {
                            "node": "evaluate",
                            "status": "running",
                            "current": completed,
                            "total": total,
                            "mode": current_mode,
                            "case": case["id"],
                        }
                    )
            positives = [
                score for score in scores if score["document_recall"] is not None
            ]
            page_scores = [
                score["page_hit"] for score in scores if score["page_hit"] is not None
            ]
            negatives = [
                float(score["negative_hit"])
                for score in scores
                if score["negative_hit"] is not None
            ]
            summaries.append(
                {
                    "mode": current_mode,
                    "status": "completed",
                    "case_count": len(cases),
                    "document_recall_at_5": mean(
                        score["document_recall"] for score in positives
                    ),
                    "reference_page_hit_at_5": mean(page_scores)
                    if page_scores
                    else None,
                    "mrr_at_5": mean(score["reciprocal_rank"] for score in positives),
                    "negative_query_hit_rate": mean(negatives) if negatives else None,
                    "mean_latency_seconds": mean(latencies),
                }
            )
    directory = ROOT / "outputs" / "evaluations"
    directory.mkdir(parents=True, exist_ok=True)
    identifier = uuid.uuid4().hex
    result = {
        "id": identifier,
        "description": benchmark.get("description", ""),
        "summaries": summaries,
        "details": details,
        "scope": "小型固定语料检索检查；不代表生成准确率或外部领域泛化能力。",
    }
    json_path = directory / (identifier + ".json")
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# PaperTrail 检索评测",
        "",
        result["description"],
        "",
        "| 模式 | 文档 Recall@5 | 参考页命中@5 | MRR@5 | 无答案问题返回片段比例 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in summaries:
        if row["status"] == "completed":
            lines.append(
                f"| {row['mode']} | {row['document_recall_at_5']:.1%} | "
                f"{row['reference_page_hit_at_5']:.1%} | {row['mrr_at_5']:.3f} | "
                f"{row['negative_query_hit_rate']:.1%} |"
            )
        else:
            lines.append(f"| {row['mode']} | 未运行 | 未运行 | 未运行 | 未运行 |")
    lines.extend(
        [
            "",
            "负例返回片段仅表示检索阶段仍召回内容，不等于最终回答捏造事实。",
            "",
            result["scope"],
        ]
    )
    report = directory / (identifier + ".md")
    report.write_text("\n".join(lines), encoding="utf-8")
    result["report"], result["json_report"] = str(report), str(json_path)
    return result
