"""离线对照单篇反查分区、默认独立角色和阅读先占的 B 组。"""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any

from papertrail.review_agents import run_review
from papertrail.review_counterevidence import CounterIndex
from scripts.check_evidence_ranking import PYTHON, SPLITS
from scripts.check_qasper_evidence import SOURCE_HASH, paragraphs, targets
from scripts.check_review_ablation import equal_prefix, one, stage
from scripts.check_review_agents import BUDGET, SinglePaper, development, score

Row = dict[str, Any]
ARMS = ("team", "B", "partition")


async def compare(
    src: SinglePaper, index: CounterIndex, q: str
) -> dict[str, tuple[Row, float]]:
    """三路仅接收单篇索引和问题，不向运行时传入评分字段。"""
    runs = {}
    for arm in ARMS[:-1]:
        state, elapsed, _ = await one(src, q, arm)
        runs[arm] = (state, elapsed)
    start = perf_counter()
    state = await run_review(
        q,
        [src.pid],
        mode="team",
        search=index,
        budget=BUDGET,
        source_version=src.version,
    )
    runs["partition"] = (state, (perf_counter() - start) * 1000)
    return runs


def evaluate(src: SinglePaper, state: Row, ms: float, gold: set[str]) -> Row:
    """独立核对回执与引用，区分反查读到、提交和最终合并。"""
    result = score(src, state, ms, gold)
    if result["status"] != "completed" or result["quotes"] != len(result["verified"]):
        raise ValueError("未完成或摘录未核验。")
    steps = stage(state)
    reader, counter = (
        {k for step, keys in steps.items() if step.startswith(role) for k in keys}
        for role in ("reader", "counter")
    )
    marked = [item["chunk_id"] for item in state["done"].get("counter", [])]
    result.update(
        steps=steps,
        counter=marked,
        independent=sorted(set(marked) - reader),
        empty=int("counter" in state["roles"] and not counter),
        silent=int("counter" in state["roles"] and not marked),
        overlap=len(reader & counter),
        gold_cited=sorted({k for k in result["verified"] if src.parts[k] in gold}),
    )
    return result


async def synthetic() -> Row:
    """以明确的正反条件、实体错位及误导提示词作对照。"""
    q = "Does Cobalt improve precision?"
    good = "Cobalt improved precision in dry weather."
    bad = "However Cobalt failed to improve precision in wet weather."
    cases = {
        "conflict": (q, {"a": good, "b": bad}, ["b"]),
        "only_positive": (q, {"a": good}, []),
        "only_negative": (q, {"b": bad}, ["b"]),
        "wrong_subject": ("Does Quasar improve precision?", {"b": bad}, []),
        "unrelated": ("QuasarXylophone?", {"b": bad}, []),
        "misleading": (
            q,
            {"c": "However, Cobalt improved precision in every trial."},
            [],
        ),
        "implicit": (q, {"d": "Cobalt precision fell from 82 to 67 in rain."}, ["d"]),
        "crowded": (
            q,
            {
                **{
                    str(i): f"Cobalt improved precision in trial {i}." for i in range(8)
                },
                "b": bad,
            },
            ["b"],
        ),
    }
    rows = {}
    for name, (question, parts, expected) in cases.items():
        src = SinglePaper("p", parts)
        runs = await compare(src, CounterIndex("p", parts), question)
        rows[name] = {"expected_counter": expected}
        for arm, (state, ms) in runs.items():
            rows[name][arm] = evaluate(src, state, ms, set())
    return rows


async def benchmark() -> Row:
    """对固定开发组按题先结束三路执行，再对照原标注。"""
    rows = []
    for pid, paper in sorted(development().items()):
        src = SinglePaper(pid, paragraphs(paper))
        index = CounterIndex(pid, src.parts)
        for entry in paper["qas"]:
            runs = await compare(src, index, entry["question"])
            gold, _, _ = targets(entry, set(src.parts.values()))
            row = {"pid": pid, "qid": entry["question_id"], "gold": len(gold)}
            for arm, (state, ms) in runs.items():
                row[arm] = evaluate(src, state, ms, gold)
            rows.append(row)
    summary = {}
    for arm in ARMS:
        summary[arm] = {
            key: sum(row[arm][key] for row in rows)
            for key in (
                "retrieved",
                "full",
                "hits",
                "quotes",
                "calls",
                "chars",
                "decisions",
                "empty",
                "silent",
                "overlap",
                "truncated",
            )
        }
        summary[arm].update(
            independent=sum(bool(row[arm]["independent"]) for row in rows),
            any=sum(row[arm]["hits"] > 0 for row in rows),
            all=sum(
                row["gold"] > 0 and row[arm]["hits"] == row["gold"] for row in rows
            ),
        )
    for base in ARMS[:-1]:
        diffs = [
            (set(r["partition"]["gold_cited"]), set(r[base]["gold_cited"]))
            for r in rows
        ]
        summary[base]["partition_added"] = sum(len(a - b) for a, b in diffs)
        summary[base]["partition_lost"] = sum(len(b - a) for a, b in diffs)
    return dict(
        source_sha256=SOURCE_HASH,
        dev_sha256=SPLITS["dev"],
        budget=asdict(BUDGET),
        model_calls=0,
        n=len(rows),
        gold=sum(r["gold"] for r in rows),
        summary=summary,
        equal=equal_prefix(rows, list(ARMS)),
        synthetic=await synthetic(),
        details=rows,
    )


if __name__ == "__main__":
    if Path(sys.executable).resolve() != PYTHON.resolve() or len(sys.argv) != 2:
        raise SystemExit("请使用指定解释器并提供一个新报告路径。")
    output = asyncio.run(benchmark())
    with Path(sys.argv[1]).open("x", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False)
    print(json.dumps(output["summary"], indent=2))
