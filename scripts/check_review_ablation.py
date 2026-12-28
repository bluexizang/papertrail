"""开发组消融。A 排除已分配片段，B 再加问题词项门槛，C 再保留中性补读。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from copy import copy
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

from langchain_core.runnables import RunnableLambda

from papertrail import evidence_ranking, review_agents, review_policy
from papertrail.evidence_ranking import _terms
from papertrail.review_agents import run_review
from papertrail.review_policy import local_decision
from scripts import check_review_agents
from scripts.check_evidence_ranking import PYTHON, SPLITS
from scripts.check_qasper_evidence import SOURCE_HASH, compact, paragraphs, targets
from scripts.check_review_agents import BUDGET, SinglePaper, development, score

BASE = Path(__file__).resolve().parents[1] / "docs/工程质量/角色协作对照_20261227.json"
MODES = ["single", "team", "A", "B", "C"]
Row = dict[str, Any]


async def one(src: SinglePaper, q: str, arm: str) -> tuple[Row, float, set[str]]:
    """在共享排序分值不变的情况下按片段编号预留，分支不交换原文。"""
    if arm in ("single", "team"):
        state, ms = await src.run(q, arm)
        return state, ms, set()
    if arm not in ("A", "B", "C"):
        raise ValueError("未定义的消融方案。")
    start = perf_counter()
    index = src.ranker
    allocated = set()
    anchors = {
        i for word in _terms(q, "B")[:40] for i, _ in index.postings.get(word, ())
    }
    neutral = set()

    async def search(query: str, ids: list[str], k: int) -> list[Row]:
        if ids != [src.pid] or k != BUDGET.top_k:
            raise ValueError("论文范围或检索预算被改变。")
        # 单事件循环内无挂起点，reader 先预留，保留完整索引权重。
        clone = copy(index)
        clone.postings = {
            word: [
                (i, w)
                for i, w in index.postings.get(word, ())
                if index.ids[i] not in allocated and (arm == "A" or i in anchors)
            ]
            for word in set(_terms(query, "B")[:40])
        }
        keys = clone.rank(query, k)
        allocated.update(keys)
        return [
            {"paper_id": src.pid, "chunk_id": key, "text": src.parts[key]}
            for key in keys
        ]

    def decide(view: Row) -> Row:
        decision = local_decision(view)
        if arm == "C" and view["role"] == "counter" and decision["action"] == "stop":
            citations = decision["citations"]
            marked = {c["chunk_id"] for c in citations}
            for receipt in view["receipts"]:
                for item in receipt["items"]:
                    key = item["chunk_id"]
                    text = compact(item["text"])
                    if len(citations) < 3 and key not in marked and len(text) >= 8:
                        citations.append({"chunk_id": key, "quote": text[:280]})
                        neutral.add(key)
        return decision

    state = await run_review(
        q,
        [src.pid],
        mode="team",
        search=search,
        budget=BUDGET,
        source_version=src.version,
        policy=RunnableLambda(decide),
        policy_version="dev-mask-" + arm,
    )
    return state, (perf_counter() - start) * 1000, neutral


def stage(state: Row) -> Row:
    """按分支和步数记录回执，剔除文本。"""
    return {
        r["role"] + str(r["step"]): [i["chunk_id"] for i in r["items"]]
        for r in state["receipts"]
    }


def summarize(rows: list[Row], arm: str) -> Row:
    """统计完整回执、角色间重复、角色内重复和逐题配对得失。"""
    vals = [r[arm] for r in rows]
    overall = {
        k: sum(v[k] for v in vals)
        for k in (
            "calls",
            "decisions",
            "chars",
            "repeat",
            "retrieved",
            "full",
            "quotes",
            "hits",
            "truncated",
            "reader_counter_overlap",
            "within",
            "neutral_hits",
        )
    }
    overall.update(
        n=len(rows),
        completed=sum(v["status"] == "completed" for v in vals),
        reads=sum(len(v["reads"]) for v in vals),
        verified=sum(len(v["verified"]) for v in vals),
        neutral=sum(len(v["neutral"]) for v in vals),
        any=sum(v["hits"] > 0 for v in vals),
        all=sum(r["gold"] > 0 and r["gold"] == r[arm]["hits"] for r in rows),
        median_ms=round(median(v["ms"] for v in vals), 3),
        median_reads=median(len(v["reads"]) for v in vals),
        unique_cites=sum(len(set(v["verified"])) for v in vals),
        counter_empty=sum(
            r["group"] == "complex"
            and not any(
                ids for k, ids in r[arm]["steps"].items() if k.startswith("counter")
            )
            for r in rows
        ),
        counter_without_markers=sum(
            r["group"] == "complex" and not r[arm]["counter_marked"] for r in rows
        ),
        recovered_from_ten=sum(
            len(
                (set(r["single"]["gold_cited"]) - set(r["team"]["gold_cited"]))
                & set(r[arm]["gold_cited"])
            )
            for r in rows
        ),
    )
    for base in ("single", "team"):
        diff = [r[arm]["hits"] - r[base]["hits"] for r in rows]
        any_diff = [bool(r[arm]["hits"]) - bool(r[base]["hits"]) for r in rows]
        overall["vs_" + base] = dict(
            better=sum(d > 0 for d in diff),
            same=diff.count(0),
            worse=sum(d < 0 for d in diff),
            added=sum(
                len(set(r[arm]["gold_cited"]) - set(r[base]["gold_cited"]))
                for r in rows
            ),
            dropped=sum(
                len(set(r[base]["gold_cited"]) - set(r[arm]["gold_cited"]))
                for r in rows
            ),
            new_any=sum(d > 0 for d in any_diff),
            lost_any=sum(d < 0 for d in any_diff),
        )
    return overall


def equal_prefix(rows: list[Row], arms: list[str]) -> Row:
    r"""按每题参与方案最短的摘录数量截取前缀，保持原有展示顺序。

    Notes
    -----
    对题目 \(q\) 和方案集合 \(M\)，保留各自前
    \(k_q=\min_{m\in M}|C_{q,m}|\) 条，再按来源去重。
    """
    if "team" not in arms:
        raise ValueError("配对需要 team 基线。")
    counts = [min(len(r[m]["verified"]) for m in arms) for r in rows]
    pairs = {
        m: [
            set(r[m]["verified"][:k]) & set(r[m]["gold_cited"])
            for r, k in zip(rows, counts, strict=True)
        ]
        for m in arms
    }
    result: Row = {"count": sum(counts), "zero_questions": counts.count(0)}
    for arm, values in pairs.items():
        baseline = pairs["team"]
        comparisons = list(zip(values, baseline, strict=True))
        changes = [len(a) - len(b) for a, b in comparisons]
        result[arm] = {
            "hits": sum(map(len, values)),
            "any": sum(bool(v) for v in values),
            "all": sum(
                0 < len(v) == r["gold"] for r, v in zip(rows, values, strict=True)
            ),
            "better": sum(d > 0 for d in changes),
            "same": changes.count(0),
            "worse": sum(d < 0 for d in changes),
            "added": sum(len(a - b) for a, b in comparisons),
            "dropped": sum(len(b - a) for a, b in comparisons),
        }
    return result


def _counter_query(state: Row) -> str:
    """提取首次反查词，报告只保存两路差异。"""
    return next(r["query"] for r in state["receipts"] if r["role"] == "counter")


async def benchmark() -> Row:
    """逐题复现已封存两路，五个方案全部退出后才载入该题评分标签。"""
    frozen_raw = BASE.read_bytes()
    frozen = json.loads(frozen_raw)["details"]
    if len(frozen) != 459:
        raise ValueError("配对基准题数不符。")
    rows = []
    lost = []
    for pid, p in sorted(development().items()):
        src = SinglePaper(pid, paragraphs(p))
        for entry in p["qas"]:
            q = entry["question"]
            offset = len(rows) % len(MODES)
            runs = {m: await one(src, q, m) for m in MODES[offset:] + MODES[:offset]}
            gold, _, _ = targets(entry, set(src.parts.values()))
            old = frozen[len(rows)]
            if (old["question_id"], old["paper_id"], old["gold"]) != (
                entry["question_id"],
                pid,
                len(gold),
            ):
                raise ValueError("题号、论文或标注数与封存基准不同。")
            row = {
                "qid": entry["question_id"],
                "pid": pid,
                "gold": len(gold),
                "group": old["group"],
            }
            for m, (state, ms, neutral) in runs.items():
                scored = score(src, state, ms, gold)
                if state["status"] != "completed" or scored["quotes"] != len(
                    scored["verified"]
                ):
                    raise ValueError("存在未完成或未通过引用核验的样本。")
                if m in ("single", "team") and any(
                    scored[k] != v for k, v in old[m].items() if k != "ms"
                ):
                    raise ValueError("非计时结果与封存基准不同。")
                steps = stage(state)
                reader = {
                    k
                    for key, items in steps.items()
                    if key.startswith("reader")
                    for k in items
                }
                counter = {
                    k
                    for key, items in steps.items()
                    if key.startswith("counter")
                    for k in items
                }
                overlap = len(reader & counter)
                selected = {k for k in scored["verified"] if src.parts[k] in gold}
                scored.update(
                    steps=steps,
                    gold_cited=sorted(selected),
                    counter_marked=[
                        c["chunk_id"]
                        for c in state["done"].get("counter", [])
                        if c["chunk_id"] not in neutral
                    ],
                    reader_counter_overlap=overlap,
                    within=scored["repeat"] - overlap,
                    neutral=sorted(neutral),
                    neutral_hits=len(neutral & selected),
                )
                row[m] = scored
            for key in sorted(
                set(row["single"]["gold_cited"]) - set(row["team"]["gold_cited"])
            ):
                first = _counter_query(runs["single"][0])
                second = _counter_query(runs["team"][0])
                lost.append(
                    dict(
                        qid=row["qid"],
                        pid=pid,
                        key=key,
                        extra=sorted(set(first.split()) - set(second.split())),
                        from_step=[
                            k for k, v in row["single"]["steps"].items() if key in v
                        ],
                        team_read=key in row["team"]["reads"],
                        team_truncated=row["team"]["truncated"],
                        recovered=[m for m in "ABC" if key in row[m]["gold_cited"]],
                    )
                )
            rows.append(row)
            if len(rows) % 50 == 0:
                print(len(rows), flush=True)
    files = [
        Path(__file__),
        *(
            Path(m.__file__)
            for m in (
                review_agents,
                review_policy,
                evidence_ranking,
                check_review_agents,
            )
        ),
    ]
    return dict(
        source_sha256=SOURCE_HASH,
        dev_sha256=SPLITS["dev"],
        baseline_sha256=hashlib.sha256(frozen_raw).hexdigest(),
        code={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        papers=len({r["pid"] for r in rows}),
        budget=asdict(BUDGET),
        model_calls=0,
        summary={m: summarize(rows, m) for m in MODES},
        lost=lost,
        synthetic=await synthetic(),
        simple={
            m: summarize([r for r in rows if r["group"] == "simple"], m) for m in MODES
        },
        complex={
            m: summarize([r for r in rows if r["group"] == "complex"], m) for m in MODES
        },
        equal_five=equal_prefix(rows, MODES),
        equal_pair={m: equal_prefix(rows, ["team", m]) for m in MODES if m != "team"},
        team_cap={
            m: sum(
                len(
                    set(r[m]["verified"][: r["team"]["quotes"]])
                    & set(r[m]["gold_cited"])
                )
                for r in rows
            )
            for m in MODES
        },
        details=rows,
    )


async def synthetic() -> Row:
    """分别检查无关词、共享通用词以及条件冲突中的反证支路。"""
    cases = {}
    for name, q, parts in [
        (
            "unrelated",
            "QuasarXylophone?",
            {"a": "However, Cobalt failed to improve precision."},
        ),
        (
            "conflict",
            "Does Cobalt improve precision?",
            {
                "a": "Cobalt improved precision in dry weather.",
                "b": "However Cobalt failed to improve precision in wet weather.",
            },
        ),
        (
            "generic",
            "Does Quasar improve precision?",
            {"a": "However, Cobalt failed to improve precision."},
        ),
    ]:
        cases[name] = {}
        for m in MODES:
            state, _, neutral = await one(SinglePaper("p", parts), q, m)
            cases[name][m] = {
                "ids": [c["chunk_id"] for c in state["result"]["citations"]],
                "counter": [c["chunk_id"] for c in state["done"]["counter"]],
                "neutral": sorted(neutral),
            }
    return cases


def main() -> None:
    """复跑时仅写指定的新文件，拒绝覆盖已有报告。"""
    if Path(sys.executable).resolve() != PYTHON.resolve() or len(sys.argv) > 2:
        raise SystemExit(
            f"请使用 {PYTHON} -m scripts.check_review_ablation [新文件.json]"
        )
    output = Path(sys.argv[1]) if len(sys.argv) == 2 else None
    if output and output.exists():
        raise FileExistsError(output)
    report = asyncio.run(benchmark())
    if output:
        with output.open("x", encoding="utf8") as file:
            json.dump(report, file, separators=(",", ":"))
            file.write("\n")
    print(
        json.dumps(
            {k: report[k] for k in ("summary", "equal_five", "equal_pair", "team_cap")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
