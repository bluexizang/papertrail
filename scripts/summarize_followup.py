"""汇总本轮已完成、失败、未评和未知用量，不补造缺失结果。"""

from __future__ import annotations

import collections
import json
import site
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
site.addsitedir(str(ROOT / ".runtime/site-packages"))
sys.path[:0] = [str(ROOT / ".runtime/site-packages"), str(ROOT)]

from evaluation.runner import read_rows
from scripts.evaluate_qasper import save_json

OUT = ROOT / "outputs/evaluations/rag-followup-20261206"


def mean(values: list[float]) -> float | None:
    """空样本返回未知。"""
    return statistics.mean(values) if values else None


def rows(kind: str) -> list[dict[str, Any]]:
    """读取每个隔离分片的实际结果。"""
    return [r for path in sorted((OUT / kind).glob("worker-*/generations.jsonl")) for r in read_rows(path)]


def ledger_stats(kind: str) -> dict[str, Any]:
    """按实际返回 usage 汇总；未知预留保持单列。"""
    paths = list((OUT / kind).glob("worker-*/generation_ledger.json"))
    paths += list((OUT / kind).glob("worker-*/segment-*/generation_ledger.json"))
    entries = [r for path in paths for r in json.loads(path.read_text("utf-8"))["requests"]]
    reported = [r for r in entries if r["usage_status"] == "reported"]
    unknown = [r for r in entries if r["usage_status"] != "reported"]
    usage = [r.get("usage", {}) for r in reported]
    reasoning = [x.get("output_token_details", {}).get("reasoning") for x in usage]
    hits, misses = [], []
    inferred_misses = 0
    for request in reported:
        meta = request.get("response_metadata", {}).get("token_usage", {})
        usage_row = request.get("usage", {})
        hit = meta.get("prompt_cache_hit_tokens")
        if not isinstance(hit, int):
            hit = usage_row.get("input_token_details", {}).get("cache_read")
        miss = meta.get("prompt_cache_miss_tokens")
        total = usage_row.get("input_tokens")
        if not isinstance(miss, int) and isinstance(hit, int) and isinstance(total, int) and 0 <= hit <= total:
            miss = total - hit
            inferred_misses += 1
        hits.append(hit)
        misses.append(miss)
    paired_cache = [(hit, miss) for hit, miss in zip(hits, misses)
                    if isinstance(hit, int) and isinstance(miss, int)]
    cache_hit_sum = sum(hit for hit, _ in paired_cache)
    cache_total = sum(hit + miss for hit, miss in paired_cache)
    return {"requests_reported": len(reported), "requests_unknown_or_pending": len(unknown),
            "input_tokens": sum(x.get("input_tokens", 0) for x in usage),
            "output_tokens": sum(x.get("output_tokens", 0) for x in usage),
            "reported_total_tokens": sum(r["charged_tokens"] for r in reported),
            "reasoning_tokens_known_sum": sum(value for value in reasoning if isinstance(value, int)),
            "reasoning_unknown_requests": sum(not isinstance(value, int) for value in reasoning),
            "cache_hit_tokens_known_sum": cache_hit_sum,
            "cache_miss_tokens_known_sum": sum(miss for _, miss in paired_cache),
            "cache_hit_fraction_known": cache_hit_sum / cache_total if cache_total else None,
            "cache_usage_unknown_requests": len(reported) - len(paired_cache),
            "cache_miss_inferred_from_total_requests": inferred_misses,
            "unknown_reserved_tokens_upper": sum(r["charged_tokens"] for r in unknown),
            "actual_billed_cost_usd": None}


def proposals(row: dict[str, Any]) -> dict[str, int]:
    """从真实轨迹统计越界提议及模型批量请求。"""
    count: collections.Counter[str] = collections.Counter()
    if not row.get("trace"):
        return dict(count)
    trace = json.loads(Path(row["trace"]).read_text("utf-8"))
    for event in trace["timeline"]:
        if event["kind"] != "model.finished":
            continue
        calls = event.get("response", {}).get("tool_calls", [])
        count["model_responses"] += 1
        count["multi_tool_responses"] += len(calls) > 1
        count["proposed_tool_calls"] += len(calls)
        for call in calls:
            argument = {"search_passages": "top_k", "find_in_paper": "limit", "read_paper": "limit"}.get(call.get("name"))
            value = call.get("args", {}).get(argument) if argument else None
            if isinstance(value, int) and (value < 1 or value > 8):
                count["out_of_range_proposals"] += 1
    return dict(count)


def main() -> None:
    """保存可重算的中期汇总；仅配对完整的 B/C 首次结果。"""
    strategy = rows("strategy")
    by_id: dict[int, dict[str, Any]] = collections.defaultdict(dict)
    for row in strategy:
        if row.get("status") == "completed":
            by_id[row["id"]][row["group"]] = row
    pairs = []
    for case_id, group in sorted(by_id.items()):
        if not {"B", "C"} <= group.keys():
            continue
        b, c = group["B"], group["C"]
        pairs.append({"id": case_id, "B_tokens": b["reported_tokens"], "C_tokens": c["reported_tokens"],
                      "delta_tokens_C_minus_B": c["reported_tokens"] - b["reported_tokens"],
                      "B_model_calls": b["model_calls"], "C_model_calls": c["model_calls"],
                      "B_seconds": b["elapsed_seconds"], "C_seconds": c["elapsed_seconds"],
                      "B_proposals": proposals(b), "C_proposals": proposals(c)})
    full = rows("full-context")
    by_scale = {}
    for n in (2, 3, 5, 10, 20, 50, 100):
        selected = [r for r in full if r.get("n") == n]
        by_scale[str(n)] = {"statuses": dict(collections.Counter(r["status"] for r in selected)),
                            "estimated_input_min": min((r["estimated_input_tokens"] for r in selected if "estimated_input_tokens" in r), default=None),
                            "estimated_input_max": max((r["estimated_input_tokens"] for r in selected if "estimated_input_tokens" in r), default=None)}
    replay = json.loads((OUT / "readonly-replay/results.json").read_text("utf-8"))
    diagnosis = json.loads((OUT / "readonly-replay/diagnosis.json").read_text("utf-8"))
    retrieval = read_rows(OUT / "scale-retrieval/retrieval.jsonl")
    retrieval_summary: dict[str, Any] = {}
    for n in (5, 20, 100):
        for mode in ("dense", "hybrid"):
            selected = [r for r in retrieval if r["n"] == n and r["mode"] == mode and r["status"] == "completed"]
            retrieval_summary[f"{n}:{mode}"] = {"n": len(selected),
                "paper_recall_at_5_chunks": mean([r["paper_recall_at_5_chunks"] for r in selected]),
                "paper_recall_at_8_chunks": mean([r["paper_recall_at_8_chunks"] for r in selected]),
                "all_gold_at_5_chunks": mean([float(r["all_gold_at_5_chunks"]) for r in selected]),
                "first_relevant_paper_mrr": mean([r["first_relevant_paper_mrr"] for r in selected])}
    embedding = {}
    for directory in (OUT / "scale-rag").glob("worker-*"):
        latest = {r["id"]: r for r in read_rows(directory / "runtime-data/embedding_usage.jsonl")}
        embedding[directory.name] = {"requests": len(latest),
            "reported_tokens": sum(r.get("usage", {}).get("total_tokens", 0) for r in latest.values()
                                   if r.get("status") == "reported"),
            "unknown_requests": sum(r.get("status") != "reported" for r in latest.values()),
            "actual_billed_cost_usd": None}
    report = {"status": "partial_api_402", "strategy": {"statuses": dict(collections.Counter(r["status"] for r in strategy)),
              "groups": {g: dict(collections.Counter(r["status"] for r in strategy if r.get("group") == g)) for g in ("B", "C")},
              "complete_pairs": pairs, "pair_count": len(pairs),
              "mean_delta_tokens_C_minus_B": mean([p["delta_tokens_C_minus_B"] for p in pairs]),
              "mean_B_model_calls": mean([p["B_model_calls"] for p in pairs]),
              "mean_C_model_calls": mean([p["C_model_calls"] for p in pairs]),
              "quality_judging": "not_run_insufficient_balance", "ledger": ledger_stats("strategy")},
              "full_context": {"statuses": dict(collections.Counter(r["status"] for r in full)),
              "by_scale": by_scale, "quality_judging": "not_run_insufficient_balance",
              "preflight_100": json.loads((OUT / "full-context/preflight-100.json").read_text("utf-8")),
              "ledger": ledger_stats("full-context")},
              "readonly_replay": {"batches": len(replay), "distinct_cases": len({r['case_id'] for r in replay}),
                  "exact_equal": sum(r["exact_result_equal"] for r in replay),
                  "initial_serial_seconds": sum(r["serial_seconds"] for r in replay),
                  "initial_parallel_seconds": sum(r["parallel_seconds"] for r in replay),
                  "diagnosed_mismatches": len(diagnosis),
                  "diagnosis_equal_excluding_timing": sum(r["non_timing_equal"] for r in diagnosis)},
              "scale_retrieval": {"statuses": dict(collections.Counter(r["status"] for r in retrieval)),
                  "by_scale_and_mode": retrieval_summary, "embedding_ledger": embedding},
              "actual_billed_cost_usd": None,
              "caveats": ["10 B/C pairs selected by completion timing, not random representative sample",
                          "historical A lacks source hashes and has different embedding budget",
                          "preflight is estimated and does not establish provider rejection",
                          "replay excludes write tools and is not end-to-end Agent concurrency"]}
    save_json(OUT / "partial_summary.json", report)
    print("paired", len(pairs), "mean C-B tokens", report["strategy"]["mean_delta_tokens_C_minus_B"])
    print("strategy", report["strategy"]["statuses"], "full", report["full_context"]["statuses"])


if __name__ == "__main__":
    main()
