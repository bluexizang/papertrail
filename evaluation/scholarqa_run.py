"""复用真实 Agent 执行 ScholarQA；生成与评分分阶段持久化。"""

from __future__ import annotations

import asyncio
import csv
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, AsyncIterator
from unittest.mock import patch
from urllib.parse import unquote

from evaluation.live import BudgetedModel
from evaluation.metrics import mean_known
from evaluation.runner import append_row, read_rows, source_hashes
from evaluation.scholarqa import (
    DEFAULT_SCHOLAR_DATASET,
    digest,
    load_scholar_dataset,
    prepare_scholar_dataset,
    research_prompt,
)
from evaluation.scholarqa_scoring import SCORING_VERSION, score_synthesis
from papertrail.config import (
    FLASH_MODEL,
    FLASH_PRICE_UPPER_PER_MILLION,
    ROOT,
    Settings,
    require_flash_model,
)
from papertrail.errors import error_summary
from papertrail.library import PaperLibrary
from papertrail.mcp_client import connect_research_tools
from papertrail.model import create_chat_model
from papertrail.runtime import run_question
from papertrail.sessions import SessionStore
from scripts.evaluate_qasper import save_json

BLOCKED_WEB_TOOLS = {"search_web", "open_webpage", "find_in_webpage"}


def benchmark_url(url: str) -> bool:
    """识别已知基准仓库和标注路径，不宣称覆盖所有答案转载。"""
    decoded = unquote(url).lower()
    return "scholarqa" in decoded or "test_configs_snippets.json" in decoded


@asynccontextmanager
async def literature_tools(
    settings: Settings, online: bool = False, allow_web_search: bool = False
) -> AsyncIterator[Any]:
    """使用真实MCP；网页实验显式开放工具并过滤已知基准答案路径。"""
    async with connect_research_tools(settings, online=online) as client:

        class RestrictedClient:
            """评测范围内的工具可见性和执行双重限制。"""

            async def tools(self) -> list[Any]:
                """公开论文工具，保留下载、导入与本地原文读取。"""
                return [
                    t
                    for t in await client.tools()
                    if allow_web_search or t.name not in BLOCKED_WEB_TOOLS
                ]

            async def call(
                self, name: str, arguments: dict[str, Any]
            ) -> dict[str, Any]:
                """拒绝未公开的泛网页工具，即使模型构造了工具名。"""
                if name in BLOCKED_WEB_TOOLS and not allow_web_search:
                    raise ValueError("本评测仅允许文献服务，不允许访问基准答案网页。")
                if name == "open_webpage" and benchmark_url(arguments.get("url", "")):
                    return {"error": "评测不允许打开已知基准标注或答案路径。"}
                payload = await client.call(name, arguments)
                if name == "search_web":
                    blocked = [
                        item.get("source_url", "")
                        for item in payload.get("matches", [])
                        if benchmark_url(item.get("source_url", ""))
                    ]
                    payload = {
                        **payload,
                        "matches": [
                            item
                            for item in payload.get("matches", [])
                            if not benchmark_url(item.get("source_url", ""))
                        ],
                        "blocked_benchmark_urls": blocked,
                    }
                return payload

        yield RestrictedClient()


def corpus_files(directory: Path | None) -> dict[str, str]:
    """冻结用户显式提供的完整候选语料，不按专家答案挑选相关论文。"""
    if directory is None:
        return {}
    directory = directory.resolve(strict=True)
    if not directory.is_dir():
        raise ValueError("--corpus 必须为独立正文目录。")
    files = {
        str(path): digest(path.read_bytes())
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.suffix.lower() in {".txt", ".md", ".pdf"}
    }
    if not files:
        raise ValueError("候选语料目录中没有 PDF、TXT 或 Markdown。")
    return files


def frozen_generations(
    directory: Path,
    manifest: dict[str, Any],
    identifiers: set[str],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """从明确指定的既有实验读取冻结回答，保存指纹，不修改旧实验。"""
    directory = directory.resolve()
    if not directory.is_relative_to(ROOT / "outputs"):
        raise ValueError("生成来源必须是 outputs 中的既有实验。")
    config_bytes = (directory / "config.json").read_bytes()
    source_config = json.loads(config_bytes)
    if source_config.get("dataset") != manifest:
        raise ValueError("既有回答使用的数据或标注与当前基准不同。")
    content = (directory / "generations.jsonl").read_bytes()
    if not content.endswith(b"\n"):
        raise ValueError("生成记录尾部未完成，不能将其作为冻结来源。")
    records = [json.loads(line) for line in content.split(b"\n")[:-1]]
    rows = {row["id"]: row for row in records}
    if len(rows) != len(records) or not identifiers <= set(rows):
        raise ValueError("生成来源包含重复 ID 或缺少所选问题的记录。")
    provenance = {
        "directory": str(directory),
        "config_sha256": digest(config_bytes),
        "generations_sha256": digest(content),
        "agent_source_sha256": source_config["source_sha256"],
    }
    return {i: rows[i] for i in identifiers}, source_config, provenance


def response_evidence(settings: Settings, thread_id: str) -> dict[str, Any]:
    """从执行会话归档复制已取得的证据，评分不依赖后来的联网变化。"""
    store = SessionStore(settings.data_dir)
    state = store.get(thread_id)
    if state is None:
        return {}
    evidence = dict(state.get("evidence", {}))
    result = state.get("result", {})
    requested = {
        c["chunk_id"] for f in result.get("claims", []) for c in f.get("citations", [])
    } | {key for a in result.get("analyses", []) for key in a.get("basis", [])}
    for key in requested | set(evidence):
        archived = store.get_evidence(thread_id, state["scope_id"], key)
        if archived:
            evidence[key] = archived
    return evidence


async def generate_case(
    task: dict[str, Any],
    settings: Settings,
    model: Any,
    mode: str,
    files: dict[str, str],
    timeout: float,
    allow_web_search: bool = False,
) -> dict[str, Any]:
    """每题使用独立库、会话与真实 LangGraph，传入全部候选论文范围。"""
    thread_id = "scholarqa-" + uuid.uuid4().hex
    row: dict[str, Any] = {"id": task["id"], "thread_id": thread_id, "status": "failed"}
    start = time.perf_counter()
    try:
        library = PaperLibrary(settings)
        try:
            paper_ids = [
                library.ingest(Path(p), keyword_only=True)["paper_id"] for p in files
            ]
        finally:
            library.close()
        with (
            patch("papertrail.runtime.create_chat_model", return_value=model),
            patch(
                "papertrail.runtime.connect_research_tools",
                partial(literature_tools, allow_web_search=allow_web_search),
            ),
        ):
            result = await asyncio.wait_for(
                run_question(
                    settings,
                    research_prompt(task, mode, allow_web_search=allow_web_search),
                    thread_id=thread_id,
                    paper_ids=paper_ids if mode == "local" else None,
                    source_mode=mode,
                    task_type="review",
                ),
                timeout=timeout,
            )
        row.update(result)
        row["status"] = (
            "completed"
            if result["session_status"] == "ready"
            and result["result"].get("kind") == "answer"
            else "incomplete"
        )
    except Exception as error:
        row.update(
            error=error_summary(
                error,
                (
                    settings.deepseek_api_key,
                    settings.embedding_api_key,
                    settings.tavily_api_key,
                ),
            ),
            error_type=type(error).__name__,
        )
    finally:
        row["evidence"] = response_evidence(settings, thread_id)
        row["duration_seconds"] = time.perf_counter() - start
        row["trace"] = row.get(
            "trace", str(ROOT / "outputs" / thread_id / "trace.json")
        )
    return row


def write_scholar_report(directory: Path, ledger: dict[str, Any]) -> dict[str, Any]:
    """报告完成率、各指标实际分母及未知用量，不将未完成题补成好成绩。"""
    config = json.loads((directory / "config.json").read_text("utf-8"))
    generations = read_rows(directory / "generations.jsonl")
    scores = read_rows(directory / "scores.jsonl")
    scored = [s for s in scores if s["status"] == "completed"]
    planned = len(config["ids"])
    requests = ledger["requests"]
    metrics = {}
    for name in sorted({k for r in scored for k in r["metrics"]}):
        values = [r["metrics"].get(name) for r in scored]
        metrics[name] = {
            "mean_per_question": mean_known(values),
            "n": sum(v is not None for v in values),
        }
    summary = {
        "dataset": "ScholarQA-CS",
        "official_comparable": False,
        "scoring_version": SCORING_VERSION,
        "planned": planned,
        "generation_completed": sum(g["status"] == "completed" for g in generations),
        "generation_failed": sum(g["status"] == "failed" for g in generations),
        "generation_incomplete": sum(g["status"] == "incomplete" for g in generations),
        "generation_pending": planned - len(generations),
        "generation_reused": sum("generation_origin" in g for g in generations),
        "scored": len(scored),
        "scoring_failed": sum(s["status"] == "failed" for s in scores),
        "metrics": metrics,
        "human_review": "pending",
        "judge_same_model_as_agent": config["model"] == config["judge_model"],
        "reported_tokens": sum(
            r["charged_tokens"] for r in requests if r["usage_status"] == "reported"
        ),
        "unknown_usage_requests": sum(r["usage_status"] == "unknown" for r in requests),
        "reserved_or_reported_tokens": sum(r["charged_tokens"] for r in requests),
        "cost_upper_usd": sum(r["charged_tokens"] for r in requests)
        * ledger["price_upper_per_million"]
        / 1e6,
        "billing_cost_actual": None,
        "protocol": config["source_mode"],
        "limitations": [
            "Custom model scoring; not official scores or human verification.",
            "Support excludes unbound message claims; those are reported separately.",
            "Online sources can change; retrieved text and traces are preserved.",
            "A completed agent turn is not proof of answer correctness.",
        ],
    }
    summary["run_status"] = (
        "usage_unknown"
        if summary["unknown_usage_requests"]
        else "completed"
        if summary["generation_completed"] == planned and len(scored) == planned
        else "incomplete"
    )
    save_json(directory / "summary.json", summary)
    with (directory / "summary.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=["metric", "mean_per_question", "n"])
        writer.writeheader()
        writer.writerows({"metric": name, **values} for name, values in metrics.items())
    lines = [
        "# ScholarQA-CS 补充评测结果",
        "",
        f"计划 {planned} 题；生成完成 {summary['generation_completed']}；"
        f"失败 {summary['generation_failed']}；"
        f"未完成 {summary['generation_incomplete']}；"
        f"待执行 {summary['generation_pending']}。",
        f"评分完成 {len(scored)}；评分失败 {summary['scoring_failed']}；"
        "人工复核 pending。",
        "",
        "这是 PaperTrail 自定义模型评分，不能与官方排行榜直接比较。",
        "",
        "| 指标 | 逐题均值 | 有效题数 |",
        "| --- | ---: | ---: |",
    ]
    for name, values in metrics.items():
        value = values["mean_per_question"]
        lines.append(
            f"| {name} | {'N/A' if value is None else f'{value:.4f}'} | {values['n']} |"
        )
    lines += [
        "",
        "structured_claim_support_rate 只衡量结构化事实/分析，不能称为全文事实正确率。",
        "message正文没有进行完整事实核验；来源锚点合法不等于语义支持。",
        "",
        f"服务明确返回 {summary['reported_tokens']} Token；用量未知请求 "
        f"{summary['unknown_usage_requests']}；"
        f"费用保守上界 ${summary['cost_upper_usd']:.4f}。",
        "同模型生成与裁判："
        + str(summary["judge_same_model_as_agent"])
        + "；评分仍需人工抽查。",
        "",
        "原始数据：generations.jsonl、scores.jsonl、judge_requests.jsonl、ledger.json。",
    ]
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


async def run_scholarqa(arguments: Any) -> dict[str, Any]:
    """执行冻结数据的独立任务，已完成生成可直接继续评分而不重复收费。"""
    if not arguments.allow_api:
        raise ValueError("真实评测需要显式指定 --allow-api。准备数据不需要此参数。")
    if getattr(arguments, "judge_model", None) is not None:
        require_flash_model(arguments.judge_model)
    if arguments.timeout is None:
        arguments.timeout = 900.0
    dataset = Path(arguments.dataset or DEFAULT_SCHOLAR_DATASET).resolve()
    tasks, labels, manifest = load_scholar_dataset(dataset)
    tasks = [
        t for t in tasks if arguments.split == "all" or t["split"] == arguments.split
    ]
    selected_ids = set(arguments.case_id or [])
    if selected_ids:
        if not selected_ids <= {t["id"] for t in tasks}:
            raise ValueError("指定题目 ID 不属于当前划分。")
        tasks = [t for t in tasks if t["id"] in selected_ids]
    if arguments.limit < 0:
        raise ValueError("题目上限不能为负。")
    if arguments.limit:
        tasks = tasks[: arguments.limit]
    if not tasks:
        raise ValueError("没有选中任务。")
    output = Path(arguments.output).resolve()
    if (
        not output.is_relative_to(ROOT / "outputs")
        or output == dataset
        or output.is_relative_to(dataset)
    ):
        raise ValueError("实验输出必须位于 outputs 且与冻结数据分离。")
    imported, source_config, generation_origin = {}, {}, None
    if getattr(arguments, "score_from", None):
        source = Path(arguments.score_from).resolve()
        if source == output:
            raise ValueError("重新评分必须使用新输出目录，保留原始实验。")
        imported, source_config, generation_origin = frozen_generations(
            source, manifest, {t["id"] for t in tasks}
        )
        files = source_config["corpus_sha256"]
    else:
        files = corpus_files(Path(arguments.corpus) if arguments.corpus else None)
        if any(Path(p).is_relative_to(dataset) for p in files):
            raise ValueError("不能将评测题目和标签目录作为候选正文。")
        if arguments.source_mode == "local" and not files:
            raise ValueError("本地模式需要 --corpus 提供独立候选文献。")
    allow_web_search = bool(
        source_config.get(
            "allow_web_search", getattr(arguments, "allow_web_search", False)
        )
    )
    base_settings = Settings.from_env()
    require_flash_model(base_settings.deepseek_model)
    if allow_web_search and not imported:
        if arguments.source_mode != "combined":
            raise ValueError("网页评测需要 combined 模式。")
        if not base_settings.tavily_api_key:
            raise ValueError(
                "网页评测尚未启动：本机未配置 TAVILY_API_KEY；"
                "请在项目 .env 中填写，不要发送到聊天中。"
            )
    settings = replace(
        base_settings,
        embedding_api_key="",
        embedding_base_url="",
        tavily_api_key=base_settings.tavily_api_key if allow_web_search else "",
    )
    judge_name = arguments.judge_model or settings.deepseek_model
    prices = {FLASH_MODEL: FLASH_PRICE_UPPER_PER_MILLION}
    if settings.deepseek_base_url.rstrip("/") != "https://api.deepseek.com" or (
        settings.deepseek_model not in prices or judge_name not in prices
    ):
        raise ValueError("本评测仅支持官方 DeepSeek Flash 及其费用上界。")
    token_budget = (
        arguments.token_budget if arguments.token_budget is not None else 20000000
    )
    cost_budget = arguments.cost_budget if arguments.cost_budget is not None else 50.0
    if token_budget <= 0 or cost_budget <= 0 or arguments.timeout <= 0:
        raise ValueError("实验预算和任务超时必须为正数。")
    config = {
        "dataset": manifest,
        "source_sha256": source_hashes(),
        "ids": [t["id"] for t in tasks],
        "source_mode": source_config.get("source_mode", arguments.source_mode),
        "shared_scholarly_rate_dir": os.getenv("PAPERTRAIL_SCHOLARLY_RATE_DIR"),
        "corpus_sha256": files,
        "model": source_config.get("model", settings.deepseek_model),
        "judge_model": judge_name,
        "judge_max_tokens": 16384,
        "agent_parameters": {
            k: getattr(settings, k)
            for k in (
                "deepseek_thinking",
                "max_output_tokens",
                "max_model_rounds",
                "max_retrieval_rounds",
                "max_tool_calls",
                "max_context_tokens",
                "turn_token_budget",
                "session_token_budget",
                "request_timeout",
            )
        },
        "timeout": arguments.timeout,
        "token_budget": token_budget,
        "cost_budget": cost_budget,
        "scoring_version": SCORING_VERSION,
        "prompt_version": source_config.get(
            "prompt_version",
            (
                "scholarqa-research-v2-web"
                if allow_web_search
                else "scholarqa-research-v1"
            ),
        ),
        "generation_origin": generation_origin,
        "official_comparable": False,
        "allow_web_search": allow_web_search,
        "web_provider": "tavily" if allow_web_search else None,
        "web_benchmark_filter": "known_url_paths" if allow_web_search else None,
        "blocked_tools": [] if allow_web_search else sorted(BLOCKED_WEB_TOOLS),
        "embedding": "disabled",
        "pricing_checked": "2026-12-04",
        "pricing_source": "https://api-docs.deepseek.com/quick_start/pricing/",
    }
    if source_config:
        config["agent_parameters"] = source_config["agent_parameters"]
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text("utf-8")) != config:
        raise ValueError("恢复时配置、源码或数据不同，请使用新输出目录。")
    save_json(config_path, config)
    ledger_path = output / "ledger.json"
    ledger = (
        json.loads(ledger_path.read_text("utf-8"))
        if ledger_path.exists()
        else {
            "path": str(ledger_path),
            "token_budget": token_budget,
            "cost_budget": cost_budget,
            "price_upper_per_million": max(
                prices[settings.deepseek_model], prices[judge_name]
            ),
            "requests": [],
        }
    )
    save_json(ledger_path, ledger)
    agent = BudgetedModel(
        create_chat_model(settings).model_copy(update={"max_retries": 0}),
        ledger,
        max_output_tokens=settings.max_output_tokens,
        purpose="agent",
    )
    judge_settings = replace(
        settings,
        deepseek_model=judge_name,
        deepseek_thinking=False,
        max_output_tokens=16384,
    )
    judge = BudgetedModel(
        create_chat_model(judge_settings)
        .model_copy(update={"max_retries": 0})
        .bind(response_format={"type": "json_object"}),
        ledger,
        max_output_tokens=16384,
        purpose="judge",
    )
    generations = {g["id"]: g for g in read_rows(output / "generations.jsonl")}
    for identifier, generation in imported.items():
        if identifier not in generations:
            generation = {**generation, "generation_origin": generation_origin}
            append_row(output / "generations.jsonl", generation)
            generations[identifier] = generation
    scores = {s["id"]: s for s in read_rows(output / "scores.jsonl")}
    try:
        for task in tasks:
            if any(r["usage_status"] == "unknown" for r in ledger["requests"]):
                raise RuntimeError("存在用量未知请求，已保存预留；停止新的收费请求。")
            identifier = task["id"]
            if identifier not in generations:
                case_settings = replace(
                    settings, data_dir=output / "cases" / identifier
                )
                generation = await generate_case(
                    task,
                    case_settings,
                    agent,
                    arguments.source_mode,
                    files,
                    arguments.timeout,
                    allow_web_search=allow_web_search,
                )
                append_row(output / "generations.jsonl", generation)
                generations[identifier] = generation
                print(
                    f"ScholarQA {identifier} generation={generation['status']}",
                    flush=True,
                )
                write_scholar_report(output, ledger)
            generation = generations[identifier]
            if generation["status"] != "completed" or identifier in scores:
                continue
            score_row: dict[str, Any] = {"id": identifier, "status": "failed"}
            start = time.perf_counter()
            try:
                score_row.update(
                    await score_synthesis(
                        task,
                        labels[identifier],
                        generation,
                        judge,
                        output / "judge_requests.jsonl",
                    )
                )
                score_row["status"] = "completed"
            except Exception as error:
                score_row.update(
                    error=error_summary(error, (settings.deepseek_api_key,)),
                    error_type=type(error).__name__,
                )
            score_row["duration_seconds"] = time.perf_counter() - start
            append_row(output / "scores.jsonl", score_row)
            scores[identifier] = score_row
            print(f"ScholarQA {identifier} scoring={score_row['status']}", flush=True)
            write_scholar_report(output, ledger)
    finally:
        write_scholar_report(output, ledger)
    return write_scholar_report(output, ledger)


def scholarqa_cli(arguments: Any) -> dict[str, Any]:
    """统一 CLI 的 ScholarQA 分支，准备数据不调用聊天或向量服务。"""
    if arguments.prepare:
        return prepare_scholar_dataset(
            Path(arguments.dataset or DEFAULT_SCHOLAR_DATASET), arguments.seed
        )
    if getattr(arguments, "workers", 1) > 1 or getattr(arguments, "reuse_from", []):
        from evaluation.scholarqa_batch import run_batch

        return asyncio.run(run_batch(arguments))
    return asyncio.run(run_scholarqa(arguments))
