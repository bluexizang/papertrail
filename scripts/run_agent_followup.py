"""在独立运行目录配对比较工具边界修复与批量调用提示。"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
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
from evaluation.runner import append_row, read_rows, source_hashes
from papertrail.config import Settings
from papertrail.context import INSTRUCTIONS
from papertrail.runtime import run_question
from scripts.evaluate_supplement import BASE, create_metered
from scripts.evaluate_qasper import save_json

OUTPUT = ROOT / "outputs/evaluations/rag-followup-20261206/strategy"
SOURCE = BASE / "mdaqa/runtime-data"
PROMPT = ("对于彼此独立的只读工具查询，可以在同一次模型回复中提出多个工具调用，"
          "以便一起观察结果；依赖前一步观察结果的调用必须等待结果后再提出。")


def prepare(worker: int, workers: int) -> tuple[Path, dict[str, str], list[dict[str, Any]]]:
    """建立隔离数据库，冻结与旧实验相同的题目和候选池。"""
    out = OUTPUT / f"worker-{worker}"
    data = out / "runtime-data"
    data.mkdir(parents=True, exist_ok=True)
    database = data / "library.sqlite3"
    if not database.exists():
        with sqlite3.connect(SOURCE / "library.sqlite3") as source, sqlite3.connect(database) as dest:
            source.backup(dest)
    if not (data / "papers").exists():
        shutil.copytree(SOURCE / "papers", data / "papers")
    with sqlite3.connect(database) as db:
        mapping = dict(db.execute("SELECT title, paper_id FROM papers"))
    original = json.loads((BASE / "mdaqa/generation_plan.json").read_text("utf-8"))
    agent = sorted((j for j in original if j["group"] == "agent"), key=lambda j: j["id"])
    cases = {x["id"]: x for x in json.loads((BASE / "frozen_sample.json").read_text("utf-8"))["mdaqa"]}
    jobs = []
    for index, job in enumerate(agent):
        if index % workers != worker:
            continue
        groups = ("B", "C") if int(hashlib.sha256(str(job["id"]).encode()).hexdigest(), 16) % 2 else ("C", "B")
        for group in groups:
            jobs.append({"id": job["id"], "group": group, "pool": job["pool"],
                         "question": cases[job["id"]]["question"], "key": f"{job['id']}:{group}"})
    config = {"protocol": "schema-fixed-v1", "worker": worker, "workers": workers,
              "generation_model": "deepseek-flash", "thinking": True,
              "batch_prompt": PROMPT, "max_output_tokens": 8192,
              "per_worker_token_limit": 15000000, "per_worker_cost_upper_usd": 18,
              "estimated_price_upper_usd_per_million": 1.2,
              "source_sha256": source_hashes(), "jobs": jobs,
              "original_sample_sha256": hashlib.sha256((BASE / "frozen_sample.json").read_bytes()).hexdigest(),
              "actual_billed_cost": None, "purpose": "first-attempt paired comparison"}
    config_path = out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text("utf-8")) != config:
        raise ValueError("冻结配置发生变化，拒绝继续。")
    save_json(config_path, config)
    ledger_path = out / "generation_ledger.json"
    if not ledger_path.exists():
        save_json(ledger_path, {"path": str(ledger_path), "token_budget": 15000000,
                  "cost_budget": 18, "price_upper_per_million": 1.2,
                  "request_token_ceiling": 1000000, "allow_pending": True, "requests": []})
    return out, mapping, jobs


async def main(worker: int, workers: int) -> None:
    """顺序执行一个独立分片，记录每题首次结束状态。"""
    out, mapping, jobs = prepare(worker, workers)
    settings = replace(Settings.from_env(), data_dir=out / "runtime-data", tavily_api_key="",
                       embedding_token_budget=3000000, max_output_tokens=8192,
                       deepseek_thinking=True, request_timeout=180)
    model = create_metered(settings, out, "generation")
    rows_path = out / "generations.jsonl"
    completed = {row["key"] for row in read_rows(rows_path)}
    for job in jobs:
        if job["key"] in completed:
            continue
        tag = TAG.set(job["key"])
        start = time.perf_counter()
        row = {key: value for key, value in job.items() if key != "question"}
        try:
            instructions = INSTRUCTIONS + ("\n\n" + PROMPT if job["group"] == "C" else "")
            with patch("papertrail.context.INSTRUCTIONS", instructions), \
                    patch("papertrail.runtime.create_chat_model", return_value=model):
                actual = await run_question(settings, SYSTEM + "\nQuestion: " + job["question"],
                    paper_ids=[mapping[p] for p in job["pool"]], source_mode="local")
            row.update(answer=actual["result"].get("markdown", ""),
                       structured_result=actual["result"], trace=actual["trace"],
                       session_status=actual["session_status"], tool_calls=actual["tool_calls"],
                       status="completed" if actual["session_status"] == "ready" else "incomplete")
        except Exception as error:
            row.update(status="failed", error_type=type(error).__name__, error_summary=str(error)[:240])
        finally:
            requests = [r for r in model.ledger["requests"] if r.get("task") == job["key"]]
            row.update(elapsed_seconds=time.perf_counter() - start, model_calls=len(requests),
                       reported_tokens=sum(r["charged_tokens"] for r in requests if r["usage_status"] == "reported"),
                       unknown_reserved_tokens=sum(r["charged_tokens"] for r in requests if r["usage_status"] != "reported"))
            append_row(rows_path, row)
            TAG.reset(tag)
            print(f"worker={worker} task={job['key']} status={row['status']} calls={row['model_calls']}", flush=True)
        if any(r["usage_status"] == "unknown" for r in model.ledger["requests"]):
            raise RuntimeError("存在用量未知请求，停止后续收费调用。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    asyncio.run(main(args.worker, args.workers))
