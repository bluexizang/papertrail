"""汇总MDA-QA首次、原轮恢复和段落锚定复评；不发送外部请求。"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

GROUPS = ("full", "grep", "keyword", "dense", "hybrid", "agent")


def rows(path: Path) -> list[dict[str, Any]]:
    """读取完整JSONL并保持原文件不变。"""
    if not path.exists():
        return []
    data = path.read_bytes()
    return [json.loads(x) for x in data[:data.rfind(b"\n") + 1].split(b"\n") if x]


def average(values: list[float]) -> float | None:
    """缺失值不计入分母。"""
    return statistics.mean(values) if values else None


def main(out: Path) -> None:
    """按同题同组汇总首次与续跑，覆盖复评仅代替原本未知的结果。"""
    original = rows(out / "generations.jsonl")
    original_scores = {r["key"]: r for r in rows(out / "scores.jsonl")}
    rescored = {r["key"]: r for r in rows(out / "audit-repair/scores.jsonl")}
    resumed = {r["original_key"]: r for r in rows(out / "resumptions.jsonl")}
    resumed_scores = {r["original_key"]: r for r in rows(out / "resumption_scores.jsonl")}
    audits = rows(out / "reference_audits.jsonl")
    paragraph_audits = rows(out / "audit-repair/paragraph_audits.jsonl")
    groups = {}
    effective_scores: dict[str, dict[int, float]] = {}
    for group in GROUPS:
        selected = [r for r in original if r["group"] == group]
        coverage, supports, tokens, seconds, first, resumed_ready = [], [], [], [], Counter(), 0
        effective_scores[group] = {}
        for row in selected:
            first[row["status"]] += 1
            resume = resumed.get(row["key"], {})
            resumed_ready += int(resume.get("status") == "ready")
            tokens.append(row["reported_tokens"] + resume.get("additional_reported_tokens", 0))
            seconds.append(row["elapsed_seconds"])
            score = rescored.get(row["key"]) or original_scores.get(row["key"]) or resumed_scores.get(row["key"])
            if score is None:
                continue
            if score.get("coverage") is not None:
                coverage.append(score["coverage"])
                effective_scores[group][row["id"]] = score["coverage"]
            if score.get("support") is not None:
                supports.append(score["support"])
        groups[group] = {"planned":30,"first_status":dict(first),"original_scored":sum(
            r["key"] in original_scores for r in selected),"resumed_ready":resumed_ready,
            "coverage_mean":average(coverage),"coverage_n":len(coverage),
            "support_mean":average(supports),"support_n":len(supports),
            "mean_model_tokens_including_resume":average(tokens),
            "median_first_attempt_seconds":statistics.median(seconds) if seconds else None}
    pairs = {}
    for group in GROUPS:
        left, right = effective_scores[group], effective_scores["full"]
        ids = left.keys() & right.keys()
        pairs[group] = {"n":len(ids), "mean_difference_vs_full":average([left[i]-right[i] for i in ids])}
    result = {"groups":groups,"paired_vs_full":pairs,"first_generated_records":len(original),
        "first_scores":len(original_scores),"resumptions":len(resumed),
        "resumption_scores":len(resumed_scores),"corrected_scores":len(rescored),
        "reference_audits":dict(Counter(r["reference_support"] for r in audits)),
        "paragraph_rechecks":dict(Counter(r["reference_support"] for r in paragraph_audits)),
        "evaluation_limit":"model-judged, paragraph IDs anchor text but do not prove semantic entailment",
        "support_limit":"judge saw labeled support documents; candidate distractors not fully checked",
        "actual_billed_cost":None}
    (out / "combined_summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(Path(sys.argv[1]))
