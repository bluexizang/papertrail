"""在五题嵌套文献范围内测量真实 PaperTrail Agent。"""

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
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
site.addsitedir(str(ROOT / ".runtime/site-packages"))
sys.path[:0] = [str(ROOT / ".runtime/site-packages"), str(ROOT)]

from evaluation.rag_selection import SYSTEM, TAG
from evaluation.runner import append_row, read_rows
from papertrail.config import Settings
from papertrail.context import INSTRUCTIONS
from papertrail.runtime import run_question
from scripts.evaluate_qasper import save_json
from scripts.evaluate_supplement import create_metered
from scripts.run_agent_followup import PROMPT
from scripts.run_full_context_followup import durable_json, frozen

OUT = ROOT / "outputs/evaluations/rag-followup-20261206/small-scale-agent"
SOURCE = ROOT / "outputs/evaluations/rag-followup-20261206/scale-rag/worker-1/runtime-data"


async def main(worker: int, workers: int, ids: set[int]) -> None:
    """复用向量缓存和用户可用的完整工具、核验及上下文流程。"""
    corpus, jobs = frozen()
    out = OUT / f"worker-{worker}"
    data = out / "runtime-data"
    data.mkdir(parents=True, exist_ok=True)
    if not (data / "library.sqlite3").exists():
        with sqlite3.connect(SOURCE / "library.sqlite3") as src, sqlite3.connect(data / "library.sqlite3") as dst:
            src.backup(dst)
    if not (data / "papers").exists():
        shutil.copytree(SOURCE / "papers", data / "papers")
    with sqlite3.connect(data / "library.sqlite3") as db:
        titles = dict(db.execute("SELECT title,paper_id FROM papers"))
    mapping = {key: titles[path.stem] for key, path in corpus.items()}
    settings = replace(Settings.from_env(), data_dir=data, tavily_api_key="", embedding_token_budget=3000000,
                       max_output_tokens=8192, deepseek_thinking=True, request_timeout=180)
    ledger = out / "generation_ledger.json"
    if not ledger.exists():
        save_json(ledger, {"path": str(ledger), "token_budget": 2500000, "cost_budget": 3.0,
            "price_upper_per_million": 1.2, "request_token_ceiling": 1000000,
            "allow_pending": True, "requests": []})
    import evaluation.live
    import evaluation.rag_selection
    evaluation.live.save_json = durable_json
    evaluation.rag_selection.save_json = durable_json
    model = create_metered(settings, out, "generation")
    path = out / "generations.jsonl"
    done = {row["key"] for row in read_rows(path)}
    assigned = set(sorted(ids)[worker::workers])
    for job in jobs:
        if job["id"] not in assigned or job["n"] not in (5, 20, 100):
            continue
        key = f"{job['id']}:agent:{job['n']}"
        if key in done:
            continue
        token = TAG.set(key)
        started = time.perf_counter()
        row: dict[str, Any] = {"key": key, "id": job["id"], "group": "agent", "n": job["n"], "pool": job["pool"]}
        try:
            with patch("papertrail.context.INSTRUCTIONS", INSTRUCTIONS + "\n\n" + PROMPT), \
                    patch("papertrail.runtime.create_chat_model", return_value=model):
                actual = await run_question(settings, SYSTEM + "\nQuestion: " + job["question"],
                    paper_ids=[mapping[paper] for paper in job["pool"]], source_mode="local")
            row.update(status="completed" if actual["session_status"] == "ready" else "incomplete",
                       session_status=actual["session_status"], answer=actual["result"].get("markdown", ""),
                       trace=actual["trace"], tool_calls=actual["tool_calls"], model_rounds=actual["model_rounds"])
        except Exception as error:
            row.update(status="failed", error_type=type(error).__name__, error_summary=str(error)[:240])
        finally:
            requests = [r for r in model.ledger["requests"] if r.get("task") == key]
            row.update(elapsed_seconds=time.perf_counter() - started, model_calls=len(requests),
                       reported_tokens=sum(r["charged_tokens"] for r in requests if r["usage_status"] == "reported"),
                       unknown_reserved_tokens=sum(r["charged_tokens"] for r in requests if r["usage_status"] != "reported"))
            append_row(path, row)
            TAG.reset(token)
            print(f"scale agent worker={worker} {key} {row['status']}", flush=True)
        if any(r["usage_status"] != "reported" for r in model.ledger["requests"]):
            raise RuntimeError("存在用量未知请求，停止后续收费调用。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--ids", required=True)
    args = parser.parse_args()
    asyncio.run(main(args.worker, args.workers, {int(value) for value in args.ids.split(",") if value}))
