"""开发组内配对复核。只执行本地规则和只读单篇排序。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from typing import Any

from papertrail import evidence_ranking, review_agents, review_policy
from papertrail.evidence_ranking import EvidenceRanker
from papertrail.review_agents import ReviewBudget, run_review
from scripts.check_evidence_ranking import PYTHON, SPLITS, split
from scripts.check_qasper_evidence import (
    SOURCE,
    SOURCE_HASH,
    compact,
    paragraphs,
    targets,
)

Row = dict[str, Any]
BUDGET = ReviewBudget(max_calls=4, top_k=3, max_chars=12000, max_decisions=6)
MODES = ("single", "team")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def development() -> dict[str, Row]:
    """依据固定版文件的顶层缩进只解码开发组论文内容。"""
    raw = SOURCE.read_bytes()
    if _sha(raw) != SOURCE_HASH:
        raise ValueError("QASPER 输入指纹不符。")
    records = {}
    decoder = json.JSONDecoder()
    starts = list(re.finditer(rb'^  "([^"]+)": (?=\{\r?$)', raw, re.M))
    for i, key in enumerate(starts):
        pid = key[1].decode()
        if split(pid) != "dev":
            continue
        end = starts[i + 1].start() if i + 1 < len(starts) else len(raw)
        records[pid], _ = decoder.raw_decode(raw[key.end() : end].decode())
    checksum = _sha(("\n".join(sorted(records)) + "\n").encode())
    if (
        checksum != SPLITS["dev"]
        or len(records) != 131
        or sum(len(p["qas"]) for p in records.values()) != 459
    ):
        raise ValueError("开发组论文指纹或题数不符。")
    return records


class SinglePaper:
    """仅持有一篇论文的正文索引，不能扩大授权。"""

    def __init__(self, pid: str, parts: dict[str, str]) -> None:
        self.pid = pid
        self.parts = parts
        self.version = _sha(json.dumps(parts, ensure_ascii=False).encode())
        self.ranker = EvidenceRanker(parts, variant="B")

    async def search(self, query: str, ids: list[str], k: int) -> list[Row]:
        """按本篇索引回读原文，超范围立即失败。"""
        if ids != [self.pid] or k != BUDGET.top_k:
            raise ValueError("授权或检索配置改变。")
        return [
            {"paper_id": self.pid, "chunk_id": key, "text": self.parts[key]}
            for key in self.ranker.rank(query, k)
        ]

    async def run(self, question: str, mode: str) -> tuple[Row, float]:
        """仅计单次复核图的端到端墙钟时间。"""
        start = perf_counter_ns()
        state = await run_review(
            question,
            [self.pid],
            mode=mode,
            search=self.search,
            budget=BUDGET,
            source_version=self.version,
        )
        return state, (perf_counter_ns() - start) / 1e6


def score(source: SinglePaper, state: Row, ms: float, gold: set[str]) -> Row:
    """以原文逐项核对引用，再按完整来源与官方证据段并集相交。"""
    parts = source.parts
    reads = [(r["role"], i) for r in state["receipts"] for i in r["items"]]
    keys = [i["chunk_id"] for _, i in reads]
    full = set()
    for _, item in reads:
        text = parts[item["chunk_id"]]
        if item["paper_id"] != source.pid or not text.startswith(item["text"]):
            raise ValueError("回执与授权原文不一致。")
        if item["text"] == text:
            full.add(text)
    cited = []
    citations = state["result"].get("citations", [])
    for c in citations:
        quote = compact(c["quote"])
        key = c["chunk_id"]
        if (
            c["paper_id"] == source.pid
            and len(quote) >= 8
            and quote in compact(parts[key])
            and any(
                r == c["role"] and i["chunk_id"] == key and quote in compact(i["text"])
                for r, i in reads
            )
        ):
            cited.append(key)
    usage = state["usage"]
    if (
        state["budget"] != asdict(BUDGET)
        or any(v > getattr(BUDGET, "max_" + key) for key, v in usage.items())
        or usage["chars"] != sum(len(i["text"]) for _, i in reads)
        or any(len(r["items"]) > BUDGET.top_k for r in state["receipts"])
    ):
        raise ValueError("消耗不符合冻结预算。")
    return {
        "status": state["status"],
        **usage,
        "ms": round(ms, 4),
        "reads": keys,
        "repeat": len(keys) - len(set(keys)),
        "retrieved": len({parts[k] for k in keys} & gold),
        "full": len(full & gold),
        "truncated": int(any(r["truncated"] for r in state["receipts"])),
        "quotes": len(citations),
        "verified": cited,
        "hits": len({parts[k] for k in cited} & gold),
    }


def summarize(rows: list[Row]) -> Row:
    """仅以有标注证据题计算题级覆盖，所有题均计消耗和时延。"""
    totals: Row = {
        "questions": len(rows),
        "gold_questions": sum(bool(r["gold"]) for r in rows),
        "gold": sum(r["gold"] for r in rows),
    }
    for mode in MODES:
        values = [r[mode] for r in rows]
        totals[mode] = {
            **{
                key: sum(v[key] for v in values)
                for key in (
                    "calls",
                    "decisions",
                    "chars",
                    "repeat",
                    "quotes",
                    "retrieved",
                    "full",
                    "hits",
                    "truncated",
                )
            },
            **{
                status: sum(v["status"] == status for v in values)
                for status in ("completed", "paused", "failed")
            },
            "reads": sum(len(v["reads"]) for v in values),
            "verified": sum(len(v["verified"]) for v in values),
            "any": sum(v["hits"] > 0 for v in values),
            "all": sum(0 < r["gold"] == r[mode]["hits"] for r in rows),
            "median_ms": round(median(v["ms"] for v in values), 4),
        }
    deltas = [r["team"]["hits"] - r["single"]["hits"] for r in rows]
    totals["paired"] = {
        "more": sum(d > 0 for d in deltas),
        "same": deltas.count(0),
        "less": sum(d < 0 for d in deltas),
        "gain": sum(r["gain"] for r in rows),
        "loss": sum(r["loss"] for r in rows),
        "median_delta_ms": round(
            median(r["team"]["ms"] - r["single"]["ms"] for r in rows), 4
        ),
    }
    return totals


async def compare(data: dict[str, Row]) -> Row:
    """先跑同一问题两种策略，再读取这道题的官方证据。"""
    details = []
    for pid, paper in sorted(data.items()):
        source = SinglePaper(pid, paragraphs(paper))
        texts = set(source.parts.values())
        for q in paper["qas"]:
            question = q["question"]
            group = (
                "simple"
                if len(review_policy.roles_for(question, 1)) == 1
                else "complex"
            )
            order = MODES if len(details) % 2 == 0 else MODES[::-1]
            runs = {m: await source.run(question, m) for m in order}
            gold, _, _ = targets(q, texts)
            scores = {m: score(source, *runs[m], gold) for m in MODES}
            a, b = (
                {source.parts[k] for k in scores[m]["verified"]} & gold for m in MODES
            )
            details.append(
                {
                    "paper_id": pid,
                    "question_id": q["question_id"],
                    "group": group,
                    "gold": len(gold),
                    "gain": len(b - a),
                    "loss": len(a - b),
                    **scores,
                }
            )
            if len(details) % 100 == 0:
                print(f"{len(details)} paired", flush=True)
    groups = {"all": summarize(details)}
    for name in ("simple", "complex"):
        subset = [r for r in details if r["group"] == name]
        if subset:
            groups[name] = summarize(subset)
    return {"groups": groups, "details": details}


async def diagnostics() -> Row:
    """独立检查合成冲突、零命中和瞬时单支失败后的恢复。"""
    question = "Does Cobalt improve precision?"
    source = SinglePaper(
        "synthetic",
        {
            "plus": "Cobalt improved precision on the dry subset.",
            "minus": "However, Cobalt failed to improve precision on the wet subset.",
        },
    )
    empty = SinglePaper("synthetic", {"plain": "Cobalt improved precision."})
    report = {}
    for mode in MODES:
        conflict, _ = await source.run(question, mode)
        missing, _ = await source.run("QuasarXylophone?", mode)
        zero, _ = await empty.run("QuasarXylophone?", mode)
        calls = []

        async def flaky(q: str, ids: list[str], k: int) -> list[Row]:
            calls.append(q)
            if q != question and calls.count(q) == 1:
                raise TimeoutError
            return await source.search(q, ids, k)

        args = dict(
            mode=mode, search=flaky, budget=BUDGET, source_version=source.version
        )
        first = await run_review(question, [source.pid], **args)
        last = await run_review(question, [source.pid], resume=first, **args)
        report[mode] = {
            "conflict_ids": sorted(
                {c["chunk_id"] for c in conflict["result"]["citations"]}
            ),
            "counter_ids": sorted({c["chunk_id"] for c in conflict["done"]["counter"]}),
            "unrelated_quotes": len(missing["result"]["citations"]),
            "unrelated_ids": [c["chunk_id"] for c in missing["result"]["citations"]],
            "zero_hit_status": zero["status"],
            "zero_hit_quotes": len(zero["result"]["citations"]),
            "before": first["status"],
            "after": last["status"],
            "reader_calls": calls.count(question),
            "attempts": last["usage"]["calls"],
            "same_result": last["result"] == conflict["result"],
        }
    return report


async def benchmark() -> Row:
    """对固定开发组执行对照，报告绑定脚本和生产模块版本。"""
    data = development()
    files = [
        Path(__file__),
        *(Path(m.__file__) for m in (review_agents, review_policy, evidence_ranking)),
    ]
    return {
        "papers": len(data),
        "source_sha256": SOURCE_HASH,
        "dev_sha256": SPLITS["dev"],
        "code": {p.name: _sha(p.read_bytes()) for p in files},
        "budget": asdict(BUDGET),
        "model_calls": 0,
        "diagnostics": await diagnostics(),
        **await compare(data),
    }


async def main() -> None:
    """仅向标准输出或显式指定的新文件写入本轮数据。"""
    if Path(sys.executable).resolve() != PYTHON.resolve() or len(sys.argv) > 2:
        raise SystemExit(
            f"请使用 {PYTHON} -m scripts.check_review_agents [新文件.json]"
        )
    output = Path(sys.argv[1]) if len(sys.argv) == 2 else None
    if output and output.exists():
        raise FileExistsError(output)
    report = await benchmark()
    print(json.dumps({k: v for k, v in report.items() if k != "details"}, indent=2))
    if output:
        with output.open("x", encoding="utf8") as file:
            json.dump(report, file, indent=2)
            file.write("\n")


if __name__ == "__main__":
    asyncio.run(main())
