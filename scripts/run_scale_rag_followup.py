"""在冻结的嵌套文献池上比较真实 Dense 和 Hybrid RAG。"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import site
import sqlite3
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
site.addsitedir(str(ROOT / ".runtime/site-packages"))
sys.path[:0] = [str(ROOT / ".runtime/site-packages"), str(ROOT)]

from langchain_core.messages import HumanMessage, SystemMessage

from evaluation.rag_selection import SYSTEM, TAG, budgeted_evidence
from evaluation.runner import append_row, read_rows
from papertrail.config import Settings
from papertrail.library import PaperLibrary
from scripts.evaluate_qasper import save_json
from scripts.evaluate_supplement import create_metered
from scripts.run_full_context_followup import durable_json, frozen

DEST = ROOT / "outputs/evaluations/rag-followup-20261206/small-scale-rag"


async def main(worker: int, workers: int, ids: set[int]) -> None:
    """分片建真实索引，按题和规模记录检索、回答与实际用量。"""
    corpus, jobs = frozen()
    out = DEST / f"worker-{worker}"
    data = out / "runtime-data"
    data.mkdir(parents=True, exist_ok=True)
    original = ROOT / "outputs/evaluations/rag-followup-20261206/scale-rag/worker-1/runtime-data"
    database = data / "library.sqlite3"
    if not database.exists():
        with sqlite3.connect(original / "library.sqlite3") as source, sqlite3.connect(database) as target:
            source.backup(target)
    if not (data / "papers").exists():
        shutil.copytree(original / "papers", data / "papers")
    settings = replace(Settings.from_env(), data_dir=data, tavily_api_key="", embedding_token_budget=4000000,
                       deepseek_thinking=True, max_output_tokens=8192, request_timeout=180)
    library = PaperLibrary(settings)
    with sqlite3.connect(database) as db:
        titles = dict(db.execute("SELECT title,paper_id FROM papers"))
    started = time.perf_counter()
    mapping = {key: titles[path.stem] for key, path in corpus.items()}
    library.embed_pending()
    library._vectors()
    save_json(out / "index_measurement.json", {"n": len(mapping),
              "elapsed_seconds": time.perf_counter() - started,
              "note": "MDA document embeddings copied from frozen baseline cache; new corpus and query usage recorded separately",
              "embedding_cost_usd": None})
    ledger = out / "generation_ledger.json"
    if not ledger.exists():
        save_json(ledger, {"path": str(ledger), "token_budget": 1500000, "cost_budget": 1.8,
            "price_upper_per_million": 1.2, "request_token_ceiling": 1000000,
            "allow_pending": True, "requests": []})
    import evaluation.live
    import evaluation.rag_selection
    evaluation.live.save_json = durable_json
    evaluation.rag_selection.save_json = durable_json
    model = create_metered(settings, out, "generation")
    path = out / "generations.jsonl"
    done = {r["key"] for r in read_rows(path)}
    assigned = set(sorted(ids)[worker::workers])
    for job in jobs:
        if job["id"] not in assigned or job["n"] not in (5, 20, 100):
            continue
        for mode in ("dense", "hybrid"):
            key = f"{job['id']}:{mode}:{job['n']}"
            if key in done:
                continue
            token = TAG.set(key)
            started = time.perf_counter()
            result: dict[str, Any] = {"key": key, "id": job["id"], "n": job["n"],
                                      "group": mode, "pool": job["pool"]}
            try:
                before = time.perf_counter()
                found = library.search(job["question"], [mapping[p] for p in job["pool"]], 8, mode)
                evidence = budgeted_evidence(found["matches"])
                result.update(retrieval_seconds=time.perf_counter() - before,
                              retrieval_diagnostics=found["diagnostics"], evidence=evidence)
                messages = [SystemMessage(content=SYSTEM), HumanMessage(content="Documents:\n" +
                    json.dumps(evidence, ensure_ascii=False) + "\nQuestion: " + job["question"])]
                reply = await model.ainvoke(messages)
                result.update(answer=reply.content, response_metadata=reply.response_metadata,
                              status="incomplete" if reply.response_metadata.get("finish_reason") == "length" else "completed")
            except Exception as error:
                result.update(status="failed", error_type=type(error).__name__, error_summary=str(error)[:240])
            finally:
                reqs = [r for r in model.ledger["requests"] if r.get("task") == key]
                result.update(elapsed_seconds=time.perf_counter() - started,
                    reported_tokens=sum(r["charged_tokens"] for r in reqs if r["usage_status"] == "reported"),
                    unknown_reserved_tokens=sum(r["charged_tokens"] for r in reqs if r["usage_status"] != "reported"))
                append_row(path, result)
                TAG.reset(token)
                print(f"scale worker={worker} {key} {result['status']}", flush=True)
            if any(r["usage_status"] != "reported" for r in model.ledger["requests"]):
                raise RuntimeError("存在用量未知请求，停止后续收费调用。")
    library.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--ids", required=True)
    args = parser.parse_args()
    asyncio.run(main(args.worker, args.workers, {int(value) for value in args.ids.split(",") if value}))
