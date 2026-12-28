"""独立进程并行科研评测；逐题隔离、共享来源限流、复用已完成记录。"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import subprocess
import time
from collections import deque
from contextlib import closing
from pathlib import Path
from typing import Any

from evaluation.metrics import mean_known
from evaluation.runner import source_hashes
from evaluation.scholarqa import DEFAULT_SCHOLAR_DATASET, digest, load_scholar_dataset
from evaluation.scholarqa_scoring import SCORING_VERSION
from papertrail.config import (
    FLASH_PRICE_UPPER_PER_MILLION,
    PYTHON,
    ROOT,
    Settings,
    require_flash_model,
)
from scripts.evaluate_qasper import save_json


def complete_rows(path: Path) -> list[dict[str, Any]]:
    """只读完整行，不改动作为复用来源的原始实验。"""
    if not path.exists():
        return []
    data = path.read_bytes()
    return [
        json.loads(line) for line in data[: data.rfind(b"\n") + 1].split(b"\n")[:-1]
    ]


def reuse_completed(
    directories: list[str],
    tasks: list[dict[str, Any]],
    manifest: dict[str, Any],
    model: str,
    judge_model: str,
    parameters: dict[str, Any] | None = None,
    allow_web_search: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """仅复用同数据、同模型和同评分协议的完整题目，保存实际来源指纹。"""
    wanted = {t["id"] for t in tasks}
    reused, origins = {}, []
    for name in directories:
        directory = Path(name).resolve()
        if not directory.is_relative_to(ROOT / "outputs"):
            raise ValueError("复用来源必须位于 outputs。")
        config = json.loads((directory / "config.json").read_text("utf-8"))
        if (
            config.get("dataset") != manifest
            or config.get("model") != model
            or config.get("judge_model") != judge_model
            or config.get("scoring_version") != SCORING_VERSION
            or config.get("prompt_version")
            != (
                "scholarqa-research-v2-web"
                if allow_web_search
                else "scholarqa-research-v1"
            )
            or config.get("allow_web_search", False) != allow_web_search
            or (parameters is not None and config.get("agent_parameters") != parameters)
        ):
            raise ValueError("复用来源的数据、模型或评分协议不一致。")
        origin = {
            "directory": str(directory),
            "sha256": {
                n: digest((directory / n).read_bytes())
                for n in (
                    "config.json",
                    "generations.jsonl",
                    "scores.jsonl",
                )
            },
            "source_sha256": config["source_sha256"],
        }
        origins.append(origin)
        generations = {
            g["id"]: g for g in complete_rows(directory / "generations.jsonl")
        }
        for score in complete_rows(directory / "scores.jsonl"):
            identifier = score["id"]
            generation = generations.get(identifier, {})
            if (
                identifier in wanted
                and identifier not in reused
                and (generation.get("status") == score.get("status") == "completed")
            ):
                reused[identifier] = {
                    "id": identifier,
                    "generation": generation,
                    "score": score,
                    "origin": origin,
                    "reused": True,
                }
    return reused, origins


async def run_child(command: list[str], environment: dict[str, str], log: Path) -> int:
    """实际启动指定解释器，每个子进程只处理一题，取消时回收自身进程。"""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as stream:
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=str(ROOT),
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        try:
            return await process.wait()
        finally:
            if process.returncode is None:
                process.terminate()
                await process.wait()


def child_outcome(identifier: str, directory: Path, code: int) -> dict[str, Any]:
    """保留实际生成和评分失败；进程失败不能伪装成空答案的正常评分。"""
    generations = complete_rows(directory / "generations.jsonl")
    scores = complete_rows(directory / "scores.jsonl")
    generation = next((r for r in generations if r["id"] == identifier), None)
    score = next((r for r in scores if r["id"] == identifier), None)
    return {
        "id": identifier,
        "generation": generation,
        "score": score,
        "reused": False,
        "worker_exit_code": code,
        "directory": str(directory),
    }


def incremental_usage(directory: Path) -> dict[str, Any]:
    """只统计本批新增请求，未知用量保留预留，不重复计入复用实验账本。"""
    requests = []
    per_case = {}
    for path in (directory / "cases").glob("*/ledger.json"):
        current = json.loads(path.read_text("utf-8"))["requests"]
        requests.extend(current)
        per_case[path.parent.name] = sum(r["charged_tokens"] for r in current)
    return {
        "reported_tokens": sum(
            r["charged_tokens"] for r in requests if r["usage_status"] == "reported"
        ),
        "reserved_unknown_tokens": sum(
            r["charged_tokens"] for r in requests if r["usage_status"] == "unknown"
        ),
        "requests": len(requests),
        "unknown_requests": sum(r["usage_status"] == "unknown" for r in requests),
        "case_charged_tokens": per_case,
    }


def batch_report(
    directory: Path,
    config: dict[str, Any],
    outcomes: dict[str, Any],
    active: int,
    started: float,
    stopped: bool = False,
) -> dict[str, Any]:
    """汇总全部已记录题目，质量分保留有效分母，消耗分开新增与历史复用。"""
    ordered = [outcomes[i] for i in config["ids"] if i in outcomes]
    generations = [o["generation"] for o in ordered if o.get("generation")]
    scores = [o["score"] for o in ordered if o.get("score")]
    valid = [s for s in scores if s["status"] == "completed"]
    metrics = {}
    for name in sorted({k for s in valid for k in s["metrics"]}):
        values = [s["metrics"].get(name) for s in valid]
        metrics[name] = {
            "mean_per_question": mean_known(values),
            "n": sum(v is not None for v in values),
        }
    usage = incremental_usage(directory)
    pending = len(config["ids"]) - len(outcomes)
    result = {
        "planned": len(config["ids"]),
        "recorded": len(outcomes),
        "pending": pending,
        "active_workers": active,
        "max_workers": config["workers"],
        "reused": sum(o["reused"] for o in ordered),
        "generation_completed": sum(g["status"] == "completed" for g in generations),
        "generation_failed_or_incomplete": sum(
            g["status"] != "completed" for g in generations
        ),
        "worker_failed_before_generation": len(outcomes) - len(generations),
        "scored": len(valid),
        "scoring_failed": sum(s["status"] == "failed" for s in scores),
        "metrics": metrics,
        "new_usage": usage,
        "new_cost_upper_usd": (
            usage["reported_tokens"] + usage["reserved_unknown_tokens"]
        )
        * config.get("price_upper_per_million", 3.96) / 1000000,
        "elapsed_seconds": time.time() - started,
        "official_comparable": False,
        "human_review": "pending",
        "scoring_version": SCORING_VERSION,
        "run_status": "stopped"
        if stopped
        else "running"
        if pending
        else (
            "completed"
            if len(valid) == len(config["ids"])
            else "completed_with_failures"
        ),
    }
    save_json(directory / "summary.json", result)
    for name, rows in (
        ("generations.jsonl", generations),
        ("scores.jsonl", scores),
        ("outcomes.jsonl", ordered),
    ):
        path = directory / name
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
        temporary.replace(path)
    lines = [
        "# ScholarQA 并行评测",
        "",
        f"计划 {result['planned']}；已记录 {result['recorded']}；"
        f"复用 {result['reused']}；生成完成 {result['generation_completed']}；"
        f"评分完成 {result['scored']}；待完成 {pending}。",
        f"独立进程并行上限 {config['workers']}；当前状态 {result['run_status']}。",
        "",
        "| 指标 | 逐题均值 | 有效题数 |",
        "| --- | ---: | ---: |",
    ]
    for name, values in metrics.items():
        mean = values["mean_per_question"]
        lines.append(
            f"| {name} | {'N/A' if mean is None else f'{mean:.4f}'} | {values['n']} |"
        )
    lines += [
        "",
        f"本批新增服务报告Token {usage['reported_tokens']}；"
        f"未知用量预留 {usage['reserved_unknown_tokens']}。",
        "复用来源的历史消耗没有冒充本次新增消耗；来源及原始账本保留。",
        "引用支撑只覆盖结构化事实/分析；message全文语义支撑未测。模型裁判不是人工验收。",
        "网络来源按提供方共享请求间隔和单连接限流；并行不代表固定倍数加速。",
    ]
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return result


async def run_batch(arguments: Any) -> dict[str, Any]:
    """按固定任务清单运行独立进程池，全局预留预算后才准入新题。"""
    if not arguments.allow_api or not 1 <= arguments.workers <= 4:
        raise ValueError("并行评测需要 --allow-api，workers 为1到4。")
    if getattr(arguments, "judge_model", None) is not None:
        require_flash_model(arguments.judge_model)
    if arguments.score_from:
        raise ValueError("并行批次用 --reuse-from 复用完整题目；重新评分使用串行入口。")
    dataset = Path(arguments.dataset or DEFAULT_SCHOLAR_DATASET).resolve()
    tasks, _, manifest = load_scholar_dataset(dataset)
    tasks = [
        t for t in tasks if arguments.split == "all" or t["split"] == arguments.split
    ]
    if arguments.case_id:
        selected = set(arguments.case_id)
        if not selected <= {t["id"] for t in tasks}:
            raise ValueError("指定题目不属于当前划分。")
        tasks = [t for t in tasks if t["id"] in selected]
    if arguments.limit < 0:
        raise ValueError("样本上限不能为负数。")
    if arguments.limit:
        tasks = tasks[: arguments.limit]
    if not tasks:
        raise ValueError("没有选中任务。")
    directory = Path(arguments.output).resolve()
    if not directory.is_relative_to(ROOT / "outputs") or directory.is_relative_to(
        dataset
    ):
        raise ValueError("批次必须位于 outputs 且与数据目录分离。")
    settings = Settings.from_env()
    require_flash_model(settings.deepseek_model)
    allow_web_search = getattr(arguments, "allow_web_search", False)
    if allow_web_search and (
        arguments.source_mode != "combined" or not settings.tavily_api_key
    ):
        raise ValueError("网页评测需要 combined 模式及本机 TAVILY_API_KEY 配置。")
    judge = arguments.judge_model or settings.deepseek_model
    require_flash_model(judge)
    parameters = {
        k: getattr(settings, k)
        for k in (
            "deepseek_thinking",
            "max_output_tokens",
            "max_model_rounds",
            "max_tool_calls",
            "max_retrieval_rounds",
            "max_context_tokens",
            "turn_token_budget",
            "session_token_budget",
            "request_timeout",
        )
    }
    reused, origins = reuse_completed(
        arguments.reuse_from,
        tasks,
        manifest,
        settings.deepseek_model,
        judge,
        parameters,
        allow_web_search=allow_web_search,
    )
    token_budget = (
        arguments.token_budget if arguments.token_budget is not None else 30000000
    )
    cost_budget = arguments.cost_budget if arguments.cost_budget is not None else 120.0
    if token_budget <= 0 or cost_budget <= 0:
        raise ValueError("累计预算必须为正。")
    config = {
        "dataset": manifest,
        "ids": [t["id"] for t in tasks],
        "workers": arguments.workers,
        "source_sha256": source_hashes(),
        "reuse_origins": origins,
        "model": settings.deepseek_model,
        "judge_model": judge,
        "price_upper_per_million": FLASH_PRICE_UPPER_PER_MILLION,
        "source_mode": arguments.source_mode,
        "corpus": arguments.corpus,
        "timeout": arguments.timeout or 900,
        "token_budget": token_budget,
        "cost_budget": cost_budget,
        "scoring_version": SCORING_VERSION,
        "shared_rate_directory": str(directory / "request-rate"),
        "agent_parameters": parameters,
        "allow_web_search": allow_web_search,
    }
    directory.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(directory / "batch-lock.sqlite3", timeout=0)) as lock:
        try:
            lock.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as error:
            raise ValueError("这个批次已有执行进程，不能重复启动收费任务。") from error
        path = directory / "config.json"
        if path.exists() and json.loads(path.read_text("utf-8")) != config:
            raise ValueError("批次配置或源码变化，请使用新输出目录。")
        save_json(path, config)
        outcomes = dict(reused)
        for old in complete_rows(directory / "outcomes.jsonl"):
            outcomes[old["id"]] = old
        pending = deque(t["id"] for t in tasks if t["id"] not in outcomes)
        environment = dict(os.environ)
        environment["PAPERTRAIL_SCHOLARLY_RATE_DIR"] = config["shared_rate_directory"]
        for name, value in {
            "DEEPSEEK_MODEL": settings.deepseek_model,
            **{k.upper(): getattr(settings, k) for k in config["agent_parameters"]},
        }.items():
            environment[name] = (
                str(value).lower() if isinstance(value, bool) else str(value)
            )
        active: dict[asyncio.Task[int], tuple[str, int]] = {}
        timing = directory / "execution.json"
        if not timing.exists():
            save_json(timing, {"started_at_epoch": time.time()})
        started = json.loads(timing.read_text("utf-8"))["started_at_epoch"]
        stopped = False
        try:
            while pending or active:
                if (directory / "STOP_AFTER_CURRENT").exists():
                    stopped = True
                while pending and not stopped and len(active) < arguments.workers:
                    usage = incremental_usage(directory)
                    # 同一次快照分类已结束/在途账本，避免跨快照结算产生负消耗。
                    active_ids = {identifier for identifier, _ in active.values()}
                    spent = sum(
                        n
                        for identifier, n in usage["case_charged_tokens"].items()
                        if identifier not in active_ids
                    )
                    free = (
                        min(
                            token_budget,
                            int(cost_budget / (FLASH_PRICE_UPPER_PER_MILLION / 1000000)),
                        )
                        - spent
                        - sum(a[1] for a in active.values())
                    )
                    allocation = min(4000000, free)
                    if allocation < settings.max_output_tokens + 8192:
                        if active:
                            break
                        stopped = True
                        break
                    identifier = pending.popleft()
                    case = directory / "cases" / identifier
                    command = [
                        str(PYTHON),
                        str(ROOT / "run.py"),
                        "evaluate",
                        "--suite",
                        "scholarqa",
                        "--allow-api",
                        "--dataset",
                        str(dataset),
                        "--split",
                        "all",
                        "--case-id",
                        identifier,
                        "--source-mode",
                        arguments.source_mode,
                        "--judge-model",
                        judge,
                        "--timeout",
                        str(config["timeout"]),
                        "--token-budget",
                        str(allocation),
                        "--cost-budget",
                        str(allocation * FLASH_PRICE_UPPER_PER_MILLION / 1000000),
                        "--output",
                        str(case),
                    ]
                    if arguments.corpus:
                        command += ["--corpus", arguments.corpus]
                    if allow_web_search:
                        command.append("--allow-web-search")
                    job = asyncio.create_task(
                        run_child(command, environment, case / "worker.log")
                    )
                    active[job] = (identifier, allocation)
                    print(f"ScholarQA batch started {identifier}", flush=True)
                batch_report(directory, config, outcomes, len(active), started, stopped)
                if not active:
                    break
                done, _ = await asyncio.wait(
                    active, timeout=2, return_when=asyncio.FIRST_COMPLETED
                )
                for job in done:
                    identifier, _ = active.pop(job)
                    code = job.result()
                    outcomes[identifier] = child_outcome(
                        identifier, directory / "cases" / identifier, code
                    )
                    print(
                        f"ScholarQA batch {len(outcomes)}/{len(tasks)} "
                        f"{identifier} exit={code}",
                        flush=True,
                    )
        finally:
            for job in active:
                job.cancel()
            if active:
                await asyncio.gather(*active, return_exceptions=True)
            batch_report(
                directory, config, outcomes, 0, started, stopped or bool(active)
            )
        return batch_report(directory, config, outcomes, 0, started, stopped)
