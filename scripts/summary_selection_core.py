"""从已保存的真实记录计算QASPER六组配对汇总，不调用任何服务。"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

GROUPS = ("full", "grep", "keyword", "dense", "hybrid", "agent")


def read(path: Path) -> list[dict[str, Any]]:
    """只读换行完整的JSONL。"""
    if not path.exists():
        return []
    data = path.read_bytes()
    return [json.loads(line) for line in data[:data.rfind(b"\n") + 1].split(b"\n") if line]


def mean(values: list[float]) -> float | None:
    """分母为零时保留未知。"""
    return statistics.mean(values) if values else None


def main(directory: Path) -> None:
    """每组只纳入同一43题，记录有效评分分母及无答案表现。"""
    plan = json.loads((directory / "generation_plan.json").read_text("utf-8"))
    sample = {r["id"] for r in plan if r["scope"] == "known" and r["group"] == "grep"}
    rows = [r for r in read(directory / "generations.jsonl")
            if r["scope"] == "known" and r["scale"] == 1 and r["id"] in sample]
    scores = {r["key"]: r for r in read(directory / "scores.jsonl")}
    labels = {r["id"]: r for r in read(Path("outputs/evaluations/engineering/benchmark-v1/labels.jsonl"))}
    groups = {}
    for group in GROUPS:
        group_rows = [r for r in rows if r["group"] == group]
        graded = [scores[r["key"]] for r in group_rows if r["key"] in scores]
        values = [s["judge"]["correctness"] for s in graded if s["judge"]["correctness"] is not None]
        answerable = [s["judge"]["correctness"] for s in graded if labels[s["id"]]["answerable"]
                      and s["judge"]["correctness"] is not None]
        abstentions = [bool(s["judge"]["abstains"]) for s in graded if not labels[s["id"]]["answerable"]]
        elapsed = [r["end_to_end_seconds"] for r in group_rows if r["status"] == "completed"]
        groups[group] = {"planned":len(sample),"generated":len(group_rows),
            "status":dict(Counter(r["status"] for r in group_rows)),"scored":len(graded),
            "mean_correctness":mean(values),"correctness_n":len(values),
            "answerable_mean_correctness":mean(answerable),"answerable_n":len(answerable),
            "original_unanswerable_abstention_rate":mean(abstentions),"unanswerable_n":len(abstentions),
            "mean_tokens":mean([r["reported_total_tokens"] for r in group_rows]),
            "median_seconds":statistics.median(elapsed) if elapsed else None}
    pairs = {}
    for left in GROUPS:
        l = {s["id"]:s["judge"]["correctness"] for s in scores.values() if s["group"] == left
             and s["scope"] == "known" and s["scale"] == 1 and s["id"] in sample
             and s["judge"]["correctness"] is not None}
        r = {s["id"]:s["judge"]["correctness"] for s in scores.values() if s["group"] == "full"
             and s["scope"] == "known" and s["scale"] == 1 and s["id"] in sample
             and s["judge"]["correctness"] is not None}
        keys = l.keys() & r.keys()
        pairs[left] = {"n":len(keys),"mean_difference_vs_full":mean([l[k] - r[k] for k in keys])}
    result = {"sample_size":len(sample),"groups":groups,"paired_vs_full":pairs,
              "metric":"DeepSeek V4 Pro semantic judge 0/0.5/1; not human accuracy",
              "abstention_note":"original QASPER single-paper unanswerable labels; separate corpus review retained"}
    (directory / "core_summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(Path(sys.argv[1]))
