"""固定论文级切分，对照单篇证据检索。默认只运行开发组。"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
SPLITS = {
    "dev": "7e7786fb286ae2bc18f0cc63c767ccc63dc4cb259bbd1b0c58d998d330b6a1b9",
    "holdout": "0cb1f0b277837adfc7c0273ffe699fdf04e898553d3fdc1c4f6d7eb265fa72ad",
}
LOCK = "5371ba5c96a3e8ee042c7db55c877d476a83edb326a7bfed433c76aee68f6935"
Row = dict[str, Any]


def split(pid: str) -> str:
    """将同篇论文所有问题分到一个组。"""
    return "dev" if hashlib.sha256(pid.encode()).digest()[0] < 128 else "holdout"


def select(summary: dict[str, Row]) -> str:
    """两项题级指标不低于原始基线，优先保留更多官方证据段。"""
    base = summary["base"]
    return max(
        (
            name
            for name, m in summary.items()
            if m["any"] >= base["any"] and m["all"] >= base["all"]
        ),
        key=lambda key: tuple(summary[key][s] for s in ("hits", "all", "any")),
    )


def timing(samples: list[int]) -> Row:
    """报告平均值、中位附近及最近秩第 95 百分位毫秒。"""
    ordered = sorted(samples)
    return {
        "mean_ms": round(sum(samples) / len(samples) / 1e6, 5),
        "p50_ms": round(ordered[(len(samples) - 1) // 2] / 1e6, 5),
        "p95_ms": round(ordered[(95 * len(samples) - 1) // 100] / 1e6, 5),
    }


def baseline(
    db: sqlite3.Connection, pid: str, parts: dict[str, str]
) -> Callable[[str], list[str]]:
    """与冻结脚本相同的 FTS5 建库和查询，拆开测量用时。"""
    from papertrail.indexing import SCHEMA, lexical_tokens, reciprocal_rank_fusion
    from papertrail.library_vectors import build_keyword_query

    db.executescript(SCHEMA)
    db.execute("INSERT INTO papers VALUES (?,?,?,?,?)", (pid, "", "", "0", "qasper"))
    db.executemany(
        "INSERT INTO passages VALUES (?,?,?,?)",
        ((k, pid, i, t) for i, (k, t) in enumerate(parts.items())),
    )
    db.executemany(
        "INSERT INTO passages_fts VALUES (?,?)",
        ((k, " ".join(lexical_tokens(t))) for k, t in parts.items()),
    )

    def search(question: str) -> list[str]:
        tokens = list(dict.fromkeys(lexical_tokens(question)))[:40]
        query = build_keyword_query(tokens, [pid], 5)
        ids = [r[0] for r in db.execute(*query)] if query else []
        return reciprocal_rank_fusion([ids], 5)

    return search


def compare(data: dict[str, Row], variants: list[str]) -> Row:
    """按篇索引，先执行所有无标签排序再对照官方证据。"""
    from papertrail.evidence_ranking import EvidenceRanker
    from scripts.check_qasper_evidence import paragraphs, targets

    names = ["base", *variants]
    builds = {k: [] for k in names}
    details = []
    for pid, paper in sorted(data.items()):
        parts = paragraphs(paper)
        texts = set(parts.values())
        with closing(sqlite3.connect(":memory:")) as db:
            functions = {}
            for key in names:
                start = perf_counter_ns()
                functions[key] = (
                    baseline(db, pid, parts)
                    if key == "base"
                    else EvidenceRanker(parts, variant=key).rank
                )
                builds[key].append(perf_counter_ns() - start)
            for q in paper["qas"]:
                rows = {}
                offset = len(details) % len(names)
                for key in names[offset:] + names[:offset]:
                    start = perf_counter_ns()
                    ids = functions[key](q["question"])
                    elapsed = perf_counter_ns() - start
                    if (
                        len(ids) > 5
                        or len(set(ids)) != len(ids)
                        or not all(k in parts for k in ids)
                    ):
                        raise ValueError("片段个数或回读定位错误。")
                    rows[key] = {"ids": ids, "ns": elapsed}
                gold, _, _ = targets(q, texts)
                found = {k: {parts[i] for i in rows[k]["ids"]} & gold for k in names}
                for key, r in rows.items():
                    r.update(
                        hits=len(found[key]),
                        positions=[
                            i + 1 for i, k in enumerate(r["ids"]) if parts[k] in gold
                        ],
                        gain=len(found[key] - found["base"]),
                        loss=len(found["base"] - found[key]),
                    )
                details.append(
                    {
                        "paper_id": pid,
                        "question_id": q["question_id"],
                        "gold": len(gold),
                        "rows": rows,
                    }
                )
    summary = {}
    for key in names:
        rows = [item["rows"][key] for item in details]
        summary[key] = {
            "any": sum(bool(r["hits"]) for r in rows),
            "all": sum(
                bool(d["gold"] and d["gold"] == d["rows"][key]["hits"]) for d in details
            ),
            "hits": sum(r["hits"] for r in rows),
            "new_any": sum(
                bool(d["rows"][key]["hits"] and not d["rows"]["base"]["hits"])
                for d in details
            ),
            "lost_any": sum(
                bool(d["rows"]["base"]["hits"] and not d["rows"][key]["hits"])
                for d in details
            ),
            "added": sum(r["gain"] for r in rows),
            "dropped": sum(r["loss"] for r in rows),
            "with_gain": sum(r["gain"] > 0 for r in rows),
            "with_loss": sum(r["loss"] > 0 for r in rows),
            "top1": sum(1 in r["positions"] for r in rows),
            "first_hit": [
                sum(bool(r["positions"] and r["positions"][0] == i) for r in rows)
                for i in range(1, 6)
            ],
            "returned": sum(len(r["ids"]) for r in rows),
            "build": timing(builds[key]),
            "query": timing([r["ns"] for r in rows]),
        }
    return {
        "papers": len(data),
        "questions": len(details),
        "gold_questions": sum(bool(d["gold"]) for d in details),
        "gold": sum(d["gold"] for d in details),
        "summary": summary,
        "details": details,
    }


def main() -> None:
    """默认开发集，保留集只接受已封存候选。"""
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit(f"请使用 {PYTHON}")
    sys.path.insert(0, str(ROOT))
    from papertrail import evidence_ranking, library_vectors
    from scripts.check_qasper_evidence import FIXTURE, FIXTURE_HASH, SOURCE, SOURCE_HASH

    group = sys.argv[1] if len(sys.argv) == 2 else "dev"
    if group not in SPLITS or len(sys.argv) > 2:
        raise SystemExit("请指定 dev 或 holdout。")
    module_hash = hashlib.sha256(
        Path(evidence_ranking.__file__).read_bytes()
    ).hexdigest()
    if group == "holdout" and module_hash != LOCK:
        raise SystemExit("候选未锁定或已发生改动。")
    raw = SOURCE.read_bytes()
    fixture = FIXTURE.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest() != SOURCE_HASH
        or hashlib.sha256(fixture).hexdigest() != FIXTURE_HASH
    ):
        raise SystemExit("输入指纹变化。")
    ids = json.loads(fixture)["questions_by_paper"]
    data = {k: v for k, v in json.loads(raw).items() if split(k) == group}
    checksum = hashlib.sha256(("\n".join(sorted(data)) + "\n").encode()).hexdigest()
    if checksum != SPLITS[group] or any(
        [q["question_id"] for q in p["qas"]] != ids[k] for k, p in data.items()
    ):
        raise SystemExit("论文组或题号不符。")
    variants = list("ABCD") if group == "dev" else [evidence_ranking.SELECTED]
    report = compare(data, variants)
    report.update(
        group=group,
        split_sha256=checksum,
        source=SOURCE_HASH,
        fixture=FIXTURE_HASH,
        module=module_hash,
        script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        library_vectors=hashlib.sha256(
            Path(library_vectors.__file__).read_bytes()
        ).hexdigest(),
        sqlite=sqlite3.sqlite_version,
        python=sys.version.split()[0],
        selected=select(report["summary"])
        if group == "dev"
        else evidence_ranking.SELECTED,
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = ROOT / ".runtime" / f"evidence_ranking_{group}_{stamp}.json"
    with path.open("x", encoding="utf8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(path)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "details"}, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
