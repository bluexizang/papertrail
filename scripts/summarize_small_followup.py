"""汇总小样本质量、累计用量和首次失败，不混淆未知与零。"""

from __future__ import annotations

import json
import random
import site
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
site.addsitedir(str(ROOT / ".runtime/site-packages"))
sys.path[:0] = [str(ROOT / ".runtime/site-packages"), str(ROOT)]

from evaluation.runner import read_rows
from scripts.evaluate_qasper import save_json

BASE = ROOT / "outputs/evaluations/rag-followup-20261206"


def collect(kind: str, filename: str = "generations.jsonl") -> list[dict[str, Any]]:
    """读取各独立工作目录的结果行。"""
    return [row for p in sorted((BASE / kind).glob(f"worker-*/{filename}")) for row in read_rows(p)]


def average(values: list[float]) -> float | None:
    """分母为零时返回未知。"""
    return statistics.mean(values) if values else None


def stats(items: list[dict[str, Any]], values: str = "coverage") -> dict[str, Any]:
    """只计算已知得分，保留逐题数据与未知数。"""
    known = [r[values] for r in items if isinstance(r.get(values), (int, float))]
    return {"records": len(items), "known_n": len(known), "mean": average(known),
            "unknown_n": len(items) - len(known), "by_id": {str(r["id"]): r.get(values) for r in items}}


def read_score(kind: str) -> dict[str, dict[str, Any]]:
    """以任务键关联盲化裁判输出。"""
    return {r["key"]: r for r in read_rows(BASE / kind / "grading/scores.jsonl") if r.get("status") == "scored"}


def bootstrap_delta(left: dict[int, float], right: dict[int, float]) -> dict[str, Any]:
    """成对均值差的简单 Bootstrap，无法弥补非随机和小样本。"""
    ids = sorted(set(left) & set(right))
    delta = [left[i] - right[i] for i in ids]
    if not delta:
        return {"n": 0, "mean": None, "interval_95": None}
    rng = random.Random(20261207)
    draws = sorted(statistics.mean(rng.choices(delta, k=len(delta))) for _ in range(10000))
    return {"n": len(delta), "mean": statistics.mean(delta), "interval_95": [draws[250], draws[9749]],
            "values_by_id": dict(zip(map(str, ids), delta))}


def usage(paths: list[Path]) -> dict[str, Any]:
    """报告服务返回总量与未确认请求的保守预留。"""
    requests = [item for path in paths if path.exists() for item in json.loads(path.read_text("utf-8"))["requests"]]
    known = [r for r in requests if r["usage_status"] == "reported"]
    unknown = [r for r in requests if r["usage_status"] != "reported"]
    return {"reported_requests": len(known), "input_tokens": sum(r["usage"].get("input_tokens", 0) for r in known),
            "output_tokens": sum(r["usage"].get("output_tokens", 0) for r in known),
            "total_tokens": sum(r["charged_tokens"] for r in known), "unknown_requests": len(unknown),
            "unknown_reserved_tokens": sum(r["charged_tokens"] for r in unknown), "actual_billed_money": None}


def main() -> None:
    """按冻结题目与预先设定尺度生成全部分母及成本。"""
    protocol = json.loads((BASE / "small-20261206/protocol.json").read_text("utf-8"))
    five = set(protocol["five_ids"])
    ten = set(protocol["paired_ids"])
    strategy_scores, full_scores = read_score("strategy"), read_score("full-context")
    rag_scores, agent_scores = read_score("small-scale-rag"), read_score("small-scale-agent")
    plan_scores, retry_scores = read_score("planning"), read_score("planning-retry")
    full100_scores = read_score("small-full100")
    paired = {}
    for group in ("B", "C"):
        paired[group] = stats([r for r in strategy_scores.values() if r["id"] in ten and r["key"].endswith(":" + group)])
    full_quality = {}
    for scale in ("base", 5, 10, 20, 50):
        selected = [r for r in full_scores.values() if r["id"] in five and
                    (r["key"].split(":")[-1] in ("2", "3") if scale == "base" else
                     r["key"].endswith(":" + str(scale)))]
        full_quality[str(scale)] = stats(selected)
    base = {int(i): v for i, v in full_quality["base"]["by_id"].items() if isinstance(v, (int, float))}
    for scale in (5, 10, 20, 50):
        other = {int(i): v for i, v in full_quality[str(scale)]["by_id"].items() if isinstance(v, (int, float))}
        full_quality[str(scale)]["delta_from_base"] = bootstrap_delta(other, base)
    methods = {}
    for n in (5, 20, 100):
        for mode in ("dense", "hybrid", "agent"):
            scores = agent_scores if mode == "agent" else rag_scores
            selected = [r for r in scores.values() if r["id"] in five and r["key"].endswith(f":{mode}:{n}")]
            methods[f"{n}:{mode}"] = stats(selected)
    combined_plan = {**plan_scores, **retry_scores}
    planning = {mode: stats([r for r in (strategy_scores if mode == "C" else combined_plan).values()
                             if r["id"] in five and r["key"].endswith(":" + mode)])
                for mode in ("C", "light", "plan")}
    generations = {kind: collect(kind) for kind in ("small-scale-rag", "small-scale-agent", "planning", "planning-retry", "small-full100")}
    prior_strategy = collect("strategy")
    costs = {}
    for mode in ("C", "light", "plan"):
        candidates = prior_strategy if mode == "C" else generations["planning"] + generations["planning-retry"]
        complete = [r for r in candidates if r.get("id") in five and r.get("group") == mode and r["status"] == "completed"]
        costs[mode] = {"n": len(complete), "tokens_mean": average([r["reported_tokens"] for r in complete]),
                       "model_calls_mean": average([r["model_calls"] for r in complete]),
                       "elapsed_seconds_mean": average([r["elapsed_seconds"] for r in complete]),
                       "per_case": {str(r["id"]): {"tokens": r["reported_tokens"], "calls": r["model_calls"],
                                     "seconds": r["elapsed_seconds"]} for r in complete}}
    scale_costs = {}
    for n in (5, 20, 100):
        for mode in ("dense", "hybrid", "agent"):
            candidates = generations["small-scale-agent" if mode == "agent" else "small-scale-rag"]
            complete = [r for r in candidates if r.get("id") in five and r.get("group") == mode and
                        r.get("n") == n and r["status"] == "completed"]
            scale_costs[f"{n}:{mode}"] = {"n": len(complete),
                "tokens_mean": average([r["reported_tokens"] for r in complete]),
                "elapsed_seconds_mean": average([r["elapsed_seconds"] for r in complete])}
    generation_paths = [p for kind in generations for p in (BASE / kind).glob("worker-*/generation_ledger.json")]
    generation_paths.append(BASE / "small-validation/generation_ledger.json")
    judge_paths = [BASE / kind / "grading/judge_ledger.json" for kind in
                   ("strategy", "full-context", "small-scale-rag", "small-scale-agent", "planning", "planning-retry", "small-full100")]
    judge_paths.append(BASE / "small-validation/judge_ledger.json")
    judge_paths.append(BASE / "small-20261206/claim-audit-118/judge_ledger.json")
    embeddings = {}
    for kind in ("planning", "planning-retry", "small-scale-agent", "small-scale-rag"):
        files = list((BASE / kind).glob("worker-*/runtime-data/embedding_usage.jsonl"))
        records = {}
        for path in files:
            for r in read_rows(path):
                records[(str(path), r["id"])] = r
        embeddings[kind] = {"reported_tokens": sum(r.get("usage", {}).get("total_tokens", 0)
                                                   for r in records.values() if r.get("status") == "reported"),
                            "unknown_requests": sum(r.get("status") != "reported" for r in records.values())}
    result = {"protocol": protocol, "strategy_quality": paired, "full_quality": full_quality,
              "rag_agent_quality": methods, "planning_quality": planning,
              "planning_costs": costs, "scale_costs": scale_costs,
              "full100_score": full100_scores.get("118:full:100"),
              "generation_status": {kind: dict(Counter(row["status"] for row in rows)) for kind, rows in generations.items()},
              "generation_records": generations, "generation_usage_new": usage(generation_paths),
              "judge_usage_new": usage(judge_paths), "embedding_usage_new": embeddings,
              "validation_audits": read_rows(BASE / "small-validation/audits.jsonl"),
              "validation_scores": read_rows(BASE / "small-validation/scores.jsonl"),
              "validation_generations": read_rows(BASE / "small-validation/generations.jsonl")}
    save_json(BASE / "small-20261206/summary.json", result)
    print("strategies", paired, "full", full_quality, flush=True)
    print("generation", result["generation_usage_new"], "judge", result["judge_usage_new"], flush=True)


if __name__ == "__main__":
    main()
