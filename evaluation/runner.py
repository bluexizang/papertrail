"""统一、可恢复的隔离评测入口；默认不调用外部 API。"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import subprocess
import time
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from evaluation.dataset import DEFAULT_DATASET, build_dataset, load_dataset
from evaluation.metrics import mean_known, normalized, percentile, retrieval_scores
from papertrail.config import ROOT, Settings
from papertrail.library import PaperLibrary, lexical_tokens
from papertrail.tokens import estimate_tokens
from scripts.evaluate_qasper import save_json

SUITES = [
    "retrieval",
    "rag_baselines",
    "rag_selection",
    "chunking",
    "scope_isolation",
    "document_parsing",
    "context",
    "citation",
    "tool_scaling",
    "fault_injection",
    "mcp",
    "performance",
    "trajectory",
    "live_pilot",
    "agent_strategies",
    "memory",
    "online",
    "scholarqa",
    "all",
]


@dataclass(frozen=True)
class Experiment:
    """固定实验配置；恢复必须使用相同配置和源码。"""

    suite: str = "retrieval"
    dataset: str = str(DEFAULT_DATASET)
    split: str = "dev"
    groups: tuple[str, ...] = ("keyword", "grep", "full_context")
    limit: int = 0
    repeats: int = 1
    seed: int = 42
    top_k: int = 5
    timeout: float = 120.0


def source_hashes() -> dict[str, str]:
    """记录实际源码内容，包含未提交改动而非只记录 Git HEAD。"""
    return {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for base in (ROOT / "papertrail", ROOT / "evaluation")
        for p in sorted(base.glob("*.py"))
    }


def append_row(path: Path, row: dict[str, Any]) -> None:
    """按行落盘，进程中断至多丢失当前未完成样本。"""
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_rows(path: Path) -> list[dict[str, Any]]:
    """读取已提交样本，保留但忽略末尾被中断的半行。"""
    if not path.exists():
        return []
    data = path.read_bytes()
    boundary = data.rfind(b"\n") + 1
    if boundary < len(data):
        suffix = path.with_name("interrupted-tail-" + str(time.time_ns()) + ".bin")
        suffix.write_bytes(data[boundary:])
        with path.open("r+b") as stream:
            stream.truncate(boundary)
    return [json.loads(line) for line in data[:boundary].split(b"\n")[:-1]]


def summarize(directory: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """生成 JSON、CSV、Markdown，按实验组报告分母和失败。"""
    configuration = json.loads((directory / "config.json").read_text("utf-8"))
    planned = configuration.get("planned_per_group")
    if planned is None and "ids" in configuration:
        planned = len(configuration["ids"])
    groups = configuration.get("groups") or configuration.get("experiment", {}).get(
        "groups", []
    )
    summaries = []
    for group in sorted(set(groups) | {row["group"] for row in rows}):
        group_rows = [r for r in rows if r["group"] == group]
        completed = [r for r in group_rows if r["status"] == "completed"]
        names = sorted({k for r in completed for k in r.get("metrics", {})})
        summary = {
            "group": group,
            "planned_rows": planned,
            "recorded_rows": len(group_rows),
            "pending": max(0, planned - len(group_rows))
            if planned is not None
            else None,
            "completed": len(completed),
            "failed": sum(r["status"] == "failed" for r in group_rows),
            "not_run": sum(r["status"] == "not_run" for r in group_rows),
        }
        for name in names:
            values = [r.get("metrics", {}).get(name) for r in completed]
            summary[name] = mean_known(values)
            summary[name + "_n"] = sum(v is not None for v in values)
        times = [r["duration_seconds"] for r in completed]
        summary.update(
            p50_seconds=percentile(times, 0.5), p95_seconds=percentile(times, 0.95)
        )
        summaries.append(summary)
    result = {
        "groups": summaries,
        "row_count": len(rows),
        "scope": "live model pilot; token F1 is not semantic accuracy"
        if any(r.get("evidence_kind") == "live_model_public_paper" for r in rows)
        else "offline component measurements; no live model accuracy",
        "answer_accuracy": None,
        "citation_entailment": None,
        "api_cost": None,
        "cache_hit_rate": None,
    }
    save_json(directory / "summary.json", result)
    keys = list(dict.fromkeys(k for s in summaries for k in s))
    with (directory / "summary.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(summaries)
    lines = [
        "# PaperTrail 工程评测结果",
        "",
        result["scope"],
        "",
        "| 组 | 完成/记录数 | Recall@K | 完整证据召回 | P95秒 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    def display(value: Any) -> str:
        return "N/A" if value is None else f"{value:.4f}"

    for s in summaries:
        lines.append(
            f"| {s['group']} | {s['completed']}/{s['planned_rows']} | "
            f"{display(s.get('recall'))} | {display(s.get('all_evidence'))} | "
            f"{display(s.get('p95_seconds'))} |"
        )
    lines += [
        "",
        "答案正确率、语义支撑率、真实缓存率与未测 API 成本保持 N/A。",
        "组件测试、模拟工具和文本锚点检索不能替代真实模型端到端评测。",
    ]
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return result


def run_experiment(config: Experiment, directory: Path) -> dict[str, Any]:
    """核对配置后运行，已完成和失败样本都不会被无痕重跑替换。"""
    if config.repeats < 1 or config.limit < 0 or not 1 <= config.top_k <= 8:
        raise ValueError("重复数、样本上限或 top_k 不合法。")
    directory = directory.resolve()
    if not directory.is_relative_to(ROOT / "outputs"):
        raise ValueError("实验输出必须位于项目 outputs 内，以隔离用户数据库。")
    directory.mkdir(parents=True, exist_ok=True)
    cases, dataset_manifest = load_dataset(Path(config.dataset))
    cases = [c for c in cases if config.split == "all" or c["split"] == config.split]
    if config.limit:
        cases = cases[: config.limit]
    if not cases:
        raise ValueError("所选划分没有任务。")
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, timeout=3
        ).strip()
    except (OSError, subprocess.SubprocessError):
        head = None
    manifest = {
        "experiment": asdict(config),
        "dataset": dataset_manifest,
        "source_sha256": source_hashes(),
        "git_head": head,
        "external_api": False,
        "planned_per_group": len(cases)
        if config.suite
        in {"retrieval", "rag_baselines", "scope_isolation", "performance", "chunking"}
        else 1,
        "pdf_fixture_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / "data/demo").glob("*.pdf"))
        }
        if config.suite == "document_parsing"
        else {},
        "cost_budget": 0,
        "token_budget": 0,
        "model": None,
        "prompt_version": None,
        "baseline_protocol": "fixed inputs; gold only in offline scorer",
    }
    manifest = json.loads(json.dumps(manifest))
    target = directory / "config.json"
    if target.exists() and json.loads(target.read_text("utf-8")) != manifest:
        raise ValueError("恢复配置/代码/数据不同，请使用新的输出目录。")
    save_json(target, manifest)
    path = directory / "results.jsonl"
    rows = read_rows(path)
    done = {row["key"] for row in rows}
    settings = Settings(data_dir=directory / "index")
    library = PaperLibrary(settings)
    paper_map = {}
    try:
        # corpus 只含正文；标签不会进入 FTS、向量库或模型提示。
        for paper in dataset_manifest["corpus_sha256"]:
            entry = library.ingest(
                Path(config.dataset) / "corpus" / (paper + ".txt"), keyword_only=True
            )
            paper_map[paper] = entry["paper_id"]
        with closing(library._connect()) as connection:
            chunks = [dict(row) for row in connection.execute("SELECT * FROM passages")]
        reverse = {v: k for k, v in paper_map.items()}
        for item in chunks:
            item["original_paper_id"] = reverse[item["paper_id"]]
        component_cases = (
            cases
            if config.suite
            in {
                "retrieval",
                "rag_baselines",
                "scope_isolation",
                "performance",
                "chunking",
            }
            else cases[:1]
        )
        work = [
            (group, case, repeat)
            for repeat in range(config.repeats)
            for case in component_cases
            for group in config.groups
        ]
        random.Random(config.seed).shuffle(work)
        for group, case, repeat in work:
            key = f"{config.suite}:{group}:{case['id']}:{repeat}"
            if key in done:
                continue
            started = time.perf_counter()
            row: dict[str, Any] = {
                "key": key,
                "id": case["id"],
                "group": group,
                "repeat": repeat,
                "task_type": case["task_type"],
                "status": "completed",
                "evidence_kind": "real_text_offline",
            }
            try:
                if config.suite in {
                    "retrieval",
                    "rag_baselines",
                    "scope_isolation",
                    "performance",
                }:
                    row.update(
                        retrieve_case(library, chunks, paper_map, case, group, config)
                    )
                else:
                    from evaluation.suites import component_case

                    row.update(
                        component_case(config.suite, group, case, chunks, config)
                    )
            except Exception as error:
                row.update(
                    status="failed", error_type=type(error).__name__, error=str(error)
                )
            row["duration_seconds"] = time.perf_counter() - started
            append_row(path, row)
            rows.append(row)
            if len(rows) % 20 == 0:
                summarize(directory, rows)
                print(f"completed records: {len(rows)}", flush=True)
    finally:
        library.close()
    result = summarize(directory, rows)
    if any(row["status"] == "failed" for row in rows):
        raise RuntimeError(f"评测存在失败；原始记录已保留：{directory}")
    return result


def retrieve_case(
    library: PaperLibrary,
    chunks: list[dict[str, Any]],
    mapping: dict[str, str],
    case: dict[str, Any],
    group: str,
    config: Experiment,
) -> dict[str, Any]:
    """在同一正文和 Top-K 下比较真实关键词检索及字面匹配。"""
    selected = [mapping[p] for p in case["paper_ids"]]
    scoped = [c for c in chunks if c["paper_id"] in selected]
    diagnostics = {}
    if group in {"dense", "hybrid", "weighted", "reranker"}:
        return {
            "status": "not_run",
            "reason": "requires explicitly budgeted embedding/reranker experiment",
        }
    if group in {"keyword", "pre_filter", "post_filter", "no_filter"}:
        response = library.search(
            case["question"],
            None if group in {"post_filter", "no_filter"} else selected,
            config.top_k,
            "keyword",
        )
        matches = response["matches"]
        diagnostics = response["diagnostics"]
        if group == "post_filter":
            matches = [m for m in matches if m["paper_id"] in selected]
    elif group == "grep":
        # 大小写不敏感字面词覆盖，不使用标签调词或打分。
        words = set(lexical_tokens(case["question"]))
        matches = sorted(
            scoped,
            key=lambda c: (-len(words & set(lexical_tokens(c["text"]))), c["chunk_id"]),
        )[: config.top_k]
        matches = [m for m in matches if words & set(lexical_tokens(m["text"]))]
    elif group == "full_context":
        # 全文组不伪装成 Top-K 检索。窗口超限明确标记不可执行。
        tokens = estimate_tokens(
            [
                (Path(config.dataset) / "corpus" / (p + ".txt")).read_text("utf-8")
                for p in case["paper_ids"]
            ]
        )
        return {
            "status": "completed" if tokens <= 262144 - 32768 - 4096 else "not_run",
            "metrics": {
                "estimated_context_tokens": tokens,
                "fits_working_window": float(tokens <= 225280),
            },
            "reason": "coverage/cost only; no generation was run",
        }
    else:
        raise ValueError("本套件不支持实验组：" + group)
    originals = [
        {
            **m,
            "paper_id": next(
                p for p, local in mapping.items() if local == m["paper_id"]
            ),
        }
        for m in matches
    ]
    relevant_count = sum(
        any(
            g["paper_id"] == c["original_paper_id"]
            and g["text"] in normalized(c["text"])
            for g in case["gold_evidence"]
        )
        for c in chunks
    )
    metrics = retrieval_scores(
        case["gold_evidence"], originals, config.top_k, relevant_count
    )
    metrics.update(
        scope_violation=float(any(m["paper_id"] not in selected for m in matches)),
        estimated_context_tokens=estimate_tokens([m["text"] for m in matches]),
    )
    return {
        "metrics": metrics,
        "diagnostics": diagnostics,
        "retrieved": [
            {k: m[k] for k in ("paper_id", "chunk_id", "page", "text")}
            for m in originals
        ],
        "failure_stage": "retrieval_or_chunking"
        if metrics["recall"] is not None and metrics["recall"] < 1
        else None,
    }


def cli_run(arguments: Any) -> dict[str, Any]:
    """从 CLI 执行准备或实验，不改变桌面旧检索评测接口。"""
    if arguments.suite == "rag_selection":
        import asyncio

        from evaluation.rag_selection import run_selection

        return asyncio.run(run_selection(arguments))
    if arguments.suite == "scholarqa":
        from evaluation.scholarqa_run import scholarqa_cli

        return scholarqa_cli(arguments)
    if arguments.token_budget is None:
        arguments.token_budget = 400000
    if arguments.cost_budget is None:
        arguments.cost_budget = 0.5
    if arguments.timeout is None:
        arguments.timeout = 120.0
    dataset = Path(arguments.dataset or DEFAULT_DATASET)
    if arguments.prepare:
        return build_dataset(dataset, arguments.count, arguments.seed)
    from evaluation.suites import DEFAULT_GROUPS

    if arguments.suite not in SUITES:
        raise ValueError("未知套件：" + str(arguments.suite))
    if arguments.suite == "live_pilot":
        import asyncio

        from evaluation.live import live_experiment

        return asyncio.run(live_experiment(arguments))
    if arguments.suite == "trajectory":
        from evaluation.trajectory import analyze_trace

        result = analyze_trace(Path(arguments.trace))
        output = Path(arguments.output).resolve()
        if not output.is_relative_to(ROOT / "outputs"):
            raise ValueError("分析输出必须位于 outputs。")
        output.mkdir(parents=True, exist_ok=True)
        save_json(output / "trajectory.json", result)
        return result
    config = Experiment(
        suite=arguments.suite,
        dataset=str(dataset.resolve()),
        split=arguments.split,
        groups=tuple(arguments.groups.split(","))
        if arguments.groups
        else DEFAULT_GROUPS.get(arguments.suite, ()),
        limit=arguments.limit,
        repeats=arguments.repeats,
        seed=arguments.seed,
        top_k=arguments.top_k,
        timeout=arguments.timeout,
    )
    if arguments.suite == "all":
        reports = {}
        for suite, groups in DEFAULT_GROUPS.items():
            try:
                reports[suite] = run_experiment(
                    replace(config, suite=suite, groups=groups),
                    Path(arguments.output) / suite,
                )
            except Exception as error:
                reports[suite] = {"status": "failed", "error": str(error)}
        save_json(Path(arguments.output) / "all_summary.json", reports)
        if any(r.get("status") == "failed" for r in reports.values()):
            raise RuntimeError(
                "存在失败套件；其他套件仍已执行，查看 all_summary.json。"
            )
        return reports
    return run_experiment(config, Path(arguments.output))
