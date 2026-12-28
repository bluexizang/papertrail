"""本地重放检索、上下文和并发实验，全程使用临时业务库。"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import statistics
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import patch

from langchain_core.messages import ToolMessage, messages_from_dict

from evaluation.dataset import DEFAULT_DATASET, load_dataset
from evaluation.metrics import normalized, retrieval_scores
from papertrail.config import ROOT, Settings
from papertrail.context import build_context
from papertrail.context_control import ContextAction, apply_context_action
from papertrail.indexing import lexical_tokens
from papertrail.jobs import JobStore
from papertrail.library import PaperLibrary
from papertrail.sessions import SessionStore
from papertrail.tokens import estimate_tokens

HISTORY = ROOT / "outputs/evaluations/rag-followup-20261206/small-scale-agent"


def cold_start(root: Path, rounds: int = 30) -> dict[str, int]:
    """用两个线程在不同轮次同时首次打开空任务库，记录实际失败轮数。"""
    failed = 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i in range(rounds):
            start = threading.Barrier(2, timeout=10)

            def open_store(path: Path) -> bool:
                start.wait()
                try:
                    JobStore(path)
                except sqlite3.OperationalError as error:
                    if "locked" not in str(error).lower():
                        raise
                    return False
                return True

            success = list(pool.map(open_store, [root / str(i)] * 2))
            failed += int(not all(success))
    return {"rounds": rounds, "locked_rounds": failed}


def search_latency(root: Path) -> dict[str, Any]:
    """固定一百篇合成资料，对照逐篇扫描目录和批量范围检查。"""
    library = PaperLibrary(Settings(data_dir=root))
    keys = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(100)]
    passages = [
        (f"{key}:p{i:04d}:c0000", key, i, f"domain generalization via test {i}")
        for key in keys
        for i in range(1, 21)
    ]
    with closing(library._connect()) as db, db:
        db.executemany(
            "INSERT INTO papers VALUES (?,?,?,?,?)",
            [(k, "test " + k[:3], k + ".pdf", 20, "synthetic") for k in keys],
        )
        db.executemany("INSERT INTO passages VALUES (?,?,?,?)", passages)
        db.executemany(
            "INSERT INTO passages_fts VALUES (?,?)",
            [(row[0], " ".join(lexical_tokens(row[3]))) for row in passages],
        )

    def scan(ids: list[str]) -> None:
        for key in ids:
            if not any(r["paper_id"] == key for r in library.list_papers()):
                raise ValueError("未找到该 paper_id。")

    report = {}
    for n in (20, 100):
        samples: dict[str, list[float]] = {"scan": [], "batch": []}
        previous = None
        for i in range(7):
            for mode in ["scan", "batch"] if i % 2 == 0 else ["batch", "scan"]:
                with patch.object(
                    library,
                    "_validate_scope",
                    scan if mode == "scan" else library._validate_scope,
                ):
                    result = library.search(
                        "domain generalization", keys[:n], mode="keyword"
                    )
                samples[mode].append(
                    round(result["diagnostics"]["total_seconds"] * 1000, 3)
                )
                if previous is not None and previous != result["matches"]:
                    raise AssertionError("两种范围检查对应的命中结果不一致")
                previous = result["matches"]
        report[str(n)] = {
            "samples_ms": samples,
            "median_ms": {k: statistics.median(v) for k, v in samples.items()},
            "identical_top5": True,
        }
    library.close()
    return report


def retrieval(root: Path) -> dict[str, Any]:
    """同一指定论文内对比三种阅读方式，金标只参与离线计分。"""
    cases, manifest = load_dataset(DEFAULT_DATASET)
    lib = PaperLibrary(Settings(data_dir=root))
    mapping = {
        original: lib.ingest(
            DEFAULT_DATASET / "corpus" / f"{original}.txt", keyword_only=True
        )["paper_id"]
        for original in manifest["corpus_sha256"]
    }
    rows = []
    for case in cases:
        ids = [mapping[key] for key in case["paper_ids"]]
        found = lib.search(case["question"], ids, top_k=5, mode="keyword")["matches"]
        expanded = {r["chunk_id"]: r for r in found}
        for item in found:
            for near in lib.read_neighbors(item["chunk_id"])["matches"]:
                expanded[near["chunk_id"]] = near
        full = lib.read_full_papers(ids)["matches"]
        gold = [
            {**item, "paper_id": mapping[item["paper_id"]]}
            for item in case["gold_evidence"]
        ]
        for method, matches in [
            ("keyword5", found),
            ("neighbors", list(expanded.values())),
            ("full", full),
        ]:
            score = retrieval_scores(gold, matches, max(1, len(matches)))
            rows.append(
                {
                    "method": method,
                    "split": case["split"],
                    "recall": score["recall"],
                    "complete": score["all_evidence"],
                    "chunks": len(matches),
                    "characters": sum(len(item["text"]) for item in matches),
                }
            )
    lib.close()
    result = {}
    for split in ("all", "dev", "test"):
        result[split] = {}
        for method in ("keyword5", "neighbors", "full"):
            group = [
                row
                for row in rows
                if row["method"] == method and (split == "all" or row["split"] == split)
            ]
            rated = [r for r in group if r["recall"] is not None]
            result[split][method] = {
                "n": len(group),
                "rated": len(rated),
                "mean_recall": round(statistics.mean(r["recall"] for r in rated), 5),
                "all_anchors": sum(r["complete"] for r in rated),
                "mean_characters": round(
                    statistics.mean(r["characters"] for r in group)
                ),
            }
    return {"labels_sha256": manifest["labels_sha256"], "groups": result}


def _observations(messages: list[Any]) -> list[str]:
    """排除模型回答及校验信息，避免把答案本身当作证据。"""
    return [
        str(m.content)
        for m in messages
        if isinstance(m, ToolMessage) and m.name not in {"respond", "manage_context"}
    ]


def _visible(observations: list[str], refs: list[dict[str, Any]]) -> int:
    """按同一个片段的 ID 与规范化摘录共同命中计数。"""
    bodies: dict[str, list[str]] = {}
    for value in observations:
        try:
            row = json.loads(value)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        pieces = [*row.get("matches", []), row.get("passage"), row.get("evidence")]
        for piece in pieces:
            if isinstance(piece, dict) and piece.get("chunk_id"):
                bodies.setdefault(piece["chunk_id"], []).append(
                    normalized(piece.get("text", ""))
                )
    return sum(
        any(
            normalized(ref["quote"]) in text for text in bodies.get(ref["chunk_id"], [])
        )
        for ref in refs
    )


def replay(root: Path) -> dict[str, Any]:
    """回放历史真实工具观察，比较原始、自动压缩、外部化与原文回读。"""
    settings = Settings(data_dir=root)
    store = SessionStore(root)
    rows = []
    scores = {
        r["key"]: r
        for r in map(
            json.loads,
            (HISTORY / "grading/scores.jsonl").read_text("utf8").splitlines(),
        )
    }
    for file in sorted(HISTORY.glob("worker-*/generations.jsonl")):
        for row in map(json.loads, file.read_text("utf8").splitlines()):
            item = {
                "task": row["key"],
                "status": row["status"],
                "n": row["n"],
                "elapsed_seconds": row.get("elapsed_seconds"),
                "reported_tokens": row.get("reported_tokens"),
            }
            rows.append(item)
            if row["status"] != "completed":
                continue
            trace = Path(row["trace"]).resolve()
            if not trace.is_relative_to((ROOT / "outputs").resolve()):
                raise ValueError("轨迹不在当前项目的实验输出目录。")
            record = json.loads(trace.read_text("utf8"))
            refs = [r for r in record["result"]["references"] if r.get("quote")]
            state = record["last_state"]
            session = row["key"]
            store.acquire(session, "evaluation")
            store.save(session, "evaluation", state)
            before = _observations(messages_from_dict(state["messages"]))
            packed, _ = build_context(state, settings, record["corpus"]["papers"])
            automatic = _observations(packed)
            candidates = [
                m
                for m in messages_from_dict(state["messages"])
                if isinstance(m, ToolMessage)
                and m.name
                in {"read_paper", "read_passage", "find_in_paper", "search_passages"}
            ]
            selected = sorted(
                candidates, key=lambda m: len(str(m.content)), reverse=True
            )[:3]
            saved = [m.id for m in selected]
            if saved:
                apply_context_action(
                    state,
                    ContextAction(action="externalize", target_ids=saved),
                    store,
                    session,
                )
            store.save(session, "evaluation", state, release=True)
            hidden = _observations(
                build_context(state, settings, record["corpus"]["papers"])[0]
            )
            recovered = []
            for msg in selected:
                offset = 0
                parts = []
                while offset is not None:
                    page = apply_context_action(
                        state,
                        ContextAction(
                            action="recall",
                            target_ids=[msg.id],
                            start=offset,
                            length=6000,
                        ),
                        store,
                        session,
                    )
                    parts.append(page["text"])
                    offset = page["next_start"]
                recovered.append("".join(parts))
                if recovered[-1] != str(msg.content):
                    raise AssertionError("回读内容与原始工具消息不一致")
            score = scores.get(row["key"], {})
            item.update(
                quoted=len(refs),
                restored=len(recovered),
                historical_coverage=score.get("coverage")
                if score.get("status") == "scored"
                else None,
                historical_support=score.get("support")
                if score.get("status") == "scored"
                else None,
                views={
                    k: {
                        "quote_hits": _visible(v, refs),
                        "observation_tokens": estimate_tokens(v),
                    }
                    for k, v in {
                        "original": before,
                        "automatic": automatic,
                        "externalized": hidden,
                        "reread": hidden + recovered,
                    }.items()
                },
            )
    valid = [r for r in rows if "views" in r]
    return {
        "attempts": len(rows),
        "completed": len(valid),
        "with_quotes": sum(bool(r["quoted"]) for r in valid),
        "quotes": sum(r["quoted"] for r in valid),
        "restored": sum(r["restored"] for r in valid),
        "summary": {
            k: {
                "quote_hits": sum(r["views"][k]["quote_hits"] for r in valid),
                "mean_observation_tokens": round(
                    statistics.mean(r["views"][k]["observation_tokens"] for r in valid)
                ),
            }
            for k in ("original", "automatic", "externalized", "reread")
        },
        "rows": rows,
    }


def run_benchmark() -> int:
    """运行离线验收，将汇总写入独立目录，不覆盖既有实验。"""
    output = ROOT / "outputs/evaluations/runtime" / str(time.time_ns())
    output.mkdir(parents=True)
    result: dict[str, Any] = {"live_model": False}
    with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as temp:
        for name, experiment in (
            ("cold_start", cold_start),
            ("latency", search_latency),
            ("retrieval", retrieval),
            ("replay", replay),
        ):
            if name == "retrieval" and not (DEFAULT_DATASET / "manifest.json").exists():
                result[name] = {"skipped": "缺少冻结的 QASPER 语料"}
            elif name == "replay" and not (HISTORY / "grading/scores.jsonl").exists():
                result[name] = {"skipped": "缺少历史生成及评分记录"}
            else:
                result[name] = experiment(Path(temp) / name)
            (output / "report.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8"
            )
            print(
                name, {k: v for k, v in result[name].items() if k != "rows"}, flush=True
            )
    print(output / "report.json")
    return int(result["cold_start"]["locked_rounds"] > 0)
