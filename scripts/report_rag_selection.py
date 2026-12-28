"""从技术选型真实记录生成阶段报告，不发起API请求或覆盖原始实验。"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def rows(path: Path) -> list[dict[str, Any]]:
    """只读完整JSONL，报告阶段不修改原始记录。"""
    if not path.exists():
        return []
    content = path.read_bytes()
    return [json.loads(line) for line in content[:content.rfind(b"\n") + 1].split(b"\n") if line]


def average(values: list[Any]) -> float | None:
    """缺失分数不补零，每项分数附真实有效分母。"""
    known = [value for value in values if value is not None]
    return sum(known) / len(known) if known else None


def number(value: float | None, percentage: bool = False) -> str:
    """Markdown显示未知，不把它写作失败率或零费用。"""
    if value is None:
        return "未测/未知"
    return f"{value * 100:.2f}%" if percentage else f"{value:.2f}"


def usage_totals(requests: list[dict[str, Any]], model: str) -> dict[str, Any]:
    """逐请求累加API真实usage；价目表范围和账户扣款分开。"""
    totals = Counter()
    lower, upper = 0.0, 0.0
    peak = (.006, .3, 1.2) if model == "flash" else (.044, 1.32, 3.96)
    for request in requests:
        totals["requests"] += 1
        if request["usage_status"] != "reported":
            field = "inflight_reserved_tokens" if request["usage_status"] == "pending" else "unknown_reserved_tokens"
            totals[field] += request["charged_tokens"]
            continue
        usage = request["usage"]
        incoming, outgoing = usage["input_tokens"], usage["output_tokens"]
        totals.update(input_tokens=incoming, output_tokens=outgoing,
                      total_tokens=usage["total_tokens"])
        details = usage.get("input_token_details", {})
        hits = details.get("cache_read")
        reasoning = usage.get("output_token_details", {}).get("reasoning")
        if reasoning is not None:
            totals["known_reasoning_tokens"] += reasoning
            totals["reasoning_usage_requests"] += 1
        else:
            totals["unknown_reasoning_requests"] += 1
        if hits is not None:
            totals["cache_hit_tokens"] += hits
            totals["cache_miss_tokens"] += incoming - hits
            maximum = (hits * peak[0] + (incoming - hits) * peak[1] + outgoing * peak[2]) / 1e6
            lower += maximum / 2
            upper += maximum
        else:
            totals["unknown_cache_requests"] += 1
            lower += (incoming * peak[0] + outgoing * peak[2]) / 2e6
            upper += (incoming * peak[1] + outgoing * peak[2]) / 1e6
    return {**totals, "tariff_estimate_lower_usd": lower,
            "tariff_estimate_upper_usd": upper, "actual_billed_usd": None}


def report(directory: Path) -> dict[str, Any]:
    """按范围、规模、题型列出实测分母，保留失败与未完成。"""
    config = json.loads((directory / "config.json").read_text("utf-8"))
    kinds = {c["id"]: c["task_type"] for c in rows(
        Path("outputs/evaluations/engineering/benchmark-v1/labels.jsonl"))}
    retrieval = rows(directory / "retrieval.jsonl")
    generation = rows(directory / "generations.jsonl")
    scores = {r["key"]: r for r in rows(directory / "scores.jsonl")}
    audit = rows(directory / "annotation_audit.jsonl")
    grouped: dict[Any, list[Any]] = defaultdict(list)
    for row in retrieval:
        grouped[(row["scope"], row["group"])].append(row)
    retrieval_summary = []
    text = ["# 第5项：RAG技术选型阶段结果", "",
        "由原始记录生成；原篇内实验保留。多候选论文检索不等于跨论文综合推理。", "",
        "## 题目审核与检索", "",
        f"审核记录{len(audit)}条；开放问题通过{sum(r['standalone'] for r in audit)}条。",
        "问题独立性与参考支持均为模型/助手复核，不冒充人工金标；不使用算法得分挑题。", "",
        "| 范围 | 策略 | 完成 | 排除歧义 | 证据Recall@5 | 有效题数 | 全证据召回 | 论文Recall@5 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for (scope, group), items in sorted(grouped.items()):
        done = [r for r in items if r["status"] == "completed"]
        recalls = [r["metrics"]["recall@5"] for r in done]
        result = {"scope": scope, "group": group, "completed": len(done),
            "excluded": sum(r["status"] != "completed" for r in items),
            "recall@5": average(recalls), "recall_n": sum(v is not None for v in recalls),
            "all_evidence@5": average([r["metrics"]["all_evidence@5"] for r in done]),
            "paper_recall@5": average([r["metrics"]["paper_recall@5"] for r in done]),
            "mrr@5": average([r["metrics"]["mrr@5"] for r in done]),
            "mean_retrieval_seconds": average([r["retrieval_seconds"] for r in done]),
            "miss_causes": dict(Counter(c for r in done for c in r["miss_diagnostics"]))}
        retrieval_summary.append(result)
        text.append(f"| {scope} | {group} | {len(done)} | {result['excluded']} | "
                    f"{number(result['recall@5'], True)} | {result['recall_n']} | "
                    f"{number(result['all_evidence@5'], True)} | {number(result['paper_recall@5'], True)} |")
    text += ["", "论文Recall对生产返回的8片段去重后取前5篇；不是独立召回5篇全文。",
        "首次Dense查询含真实查询Embedding，后续策略可能命中共享查询缓存，冷/暖耗时不可直接混比。", "",
        "## 端到端回答", "",
        f"生成记录{len(generation)}条；已评分{len(scores)}条。没有记录的任务保持未执行，不补预期分数。", "",
        "| 实验/范围/篇数 | 题型 | 策略 | 完成/记录 | 已评分 | 有效语义分母 | 语义得分 | 累计真实Token |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    grouped.clear()
    plan_path = directory / "generation_plan.json"
    plan = json.loads(plan_path.read_text("utf-8")) if plan_path.exists() else []
    core_ids = {r["id"] for r in plan if r["scope"] == "known" and r["group"] == "grep"}
    scale_ids = {r["id"] for r in plan if r["scope"] == "open" and r["scale"] == 5}
    for row in generation:
        views = []
        if row["id"] in core_ids and row["scope"] == "known" and row["scale"] == 1:
            views.append("core")
        if row["id"] in scale_ids and row["group"] in {"full", "keyword", "hybrid", "agent"}:
            views.append("scale")
        for view in views:
            grouped[(view, row["scope"], row["scale"], kinds[row["id"]], row["group"])].append(row)
    generation_summary = []
    for (view, scope, scale, kind, group), items in sorted(grouped.items()):
        values = [scores[r["key"]]["judge"]["correctness"] for r in items if r["key"] in scores]
        result = {"view": view, "scope": scope, "scale": scale, "kind": kind, "group": group,
            "recorded": len(items), "completed": sum(r["status"] == "completed" for r in items),
            "scored": len(values), "valid_score_n": sum(v is not None for v in values),
            "correctness": average(values), "reported_tokens": sum(r["reported_total_tokens"] for r in items),
            "status_counts": dict(Counter(r["status"] for r in items))}
        generation_summary.append(result)
        text.append(f"| {view}/{scope}/{scale} | {kind} | {group} | {result['completed']}/{len(items)} | "
                    f"{len(values)} | {result['valid_score_n']} | {number(result['correctness'], True)} | "
                    f"{result['reported_tokens']} |")
    ledgers = {}
    for name in ("generation", "judge"):
        path = directory / (name + "_ledger.json")
        data = json.loads(path.read_text("utf-8")) if path.exists() else {"requests": []}
        ledgers[name] = usage_totals(data["requests"], "flash" if name == "generation" else "pro")
    embeddings = {r["id"]: r for r in rows(directory / "runtime-data/embedding_usage.jsonl")
                  if not r.get("control_event")}
    text += ["", "## 消耗边界", "",
        "核心43题六组对照与规模6题四组对照分开汇总，避免把额外单篇规模题混入核心均分。"
        "重合任务可同时进入两种分析视图，实际请求与总费用只计一次。",
        "生成与裁判分开统计，详情见stage_report.json；所有模型轮次累计，未确认预留不当作0。",
        f"Embedding请求（含复用建库）{len(embeddings)}次；已报告Token为"
        f"{sum(r.get('usage', {}).get('total_tokens', 0) for r in embeddings.values())}。",
        "Embedding事件按请求ID去重，开始/结算不重复计费。共享缓存来源在实验目录中保留。",
        "按价目表计算的费用范围不是账户实际扣款；PDF解析、长期维护和Embedding实际金额未测。", "",
        "## 当前可支持的决策", "",
        "检索指标与最终回答分开解释。生成和评分未齐时，不宣布RAG、Hybrid或Agent优于其他方案，"
        "不修改生产默认策略。4题旧先导只作诊断，不能替代本批对照。"]
    result = {"retrieval": retrieval_summary, "generation": generation_summary,
        "model_usage": ledgers, "embedding_requests": len(embeddings),
        "embedding_reported_tokens": sum(r.get("usage", {}).get("total_tokens", 0) for r in embeddings.values()),
        "actual_billed_cost": None, "source_sha256": config["source_sha256"]}
    (directory / "stage_report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (directory / "stage_report.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    arguments = parser.parse_args()
    result = report(arguments.directory)
    print(json.dumps({"retrieval_groups": len(result["retrieval"]),
                      "generation_groups": len(result["generation"])}, ensure_ascii=False))
