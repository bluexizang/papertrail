"""单题受控探测完整 100 篇请求，绕开实验预检而不改变生产配置。"""

from __future__ import annotations

import asyncio
import json
import site
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
site.addsitedir(str(ROOT / ".runtime/site-packages"))
sys.path[:0] = [str(ROOT / ".runtime/site-packages"), str(ROOT)]

from langchain_core.messages import HumanMessage, SystemMessage

from evaluation.rag_selection import SYSTEM, TAG
from evaluation.runner import append_row, read_rows
from papertrail.config import Settings
from papertrail.tokens import estimate_tokens
from scripts.evaluate_qasper import save_json
from scripts.evaluate_supplement import create_metered
from scripts.run_full_context_followup import durable_json, frozen

OUT = ROOT / "outputs/evaluations/rag-followup-20261206/small-full100/worker-0"


async def main() -> None:
    """原样发送冻结语料；提供商拒绝或未知用量都原样保留。"""
    corpus, jobs = frozen()
    job = next(item for item in jobs if item["id"] == 118 and item["n"] == 100)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "generations.jsonl"
    if read_rows(path):
        print("probe already recorded; no repeated request", flush=True)
        return
    ledger = OUT / "generation_ledger.json"
    if not ledger.exists():
        save_json(ledger, {"path": str(ledger), "token_budget": 1000000, "cost_budget": 1.2,
            "price_upper_per_million": 1.2, "request_token_ceiling": 1000000,
            "allow_pending": True, "requests": []})
    settings = replace(Settings.from_env(), data_dir=OUT / "runtime-data", tavily_api_key="",
                       max_output_tokens=8192, deepseek_thinking=True, request_timeout=180)
    import evaluation.live
    import evaluation.rag_selection
    evaluation.live.save_json = durable_json
    evaluation.rag_selection.save_json = durable_json
    model = create_metered(settings, OUT, "generation")
    key = "118:full:100"
    token = TAG.set(key)
    started = time.perf_counter()
    result: dict[str, Any] = {"key": key, "id": 118, "n": 100, "group": "full",
        "pool": job["pool"], "experimental_override": "send complete request despite conservative local preflight"}
    try:
        evidence = [{"paper_id": paper, "text": corpus[paper].read_text("utf-8")} for paper in job["pool"]]
        messages = [SystemMessage(content=SYSTEM), HumanMessage(content="Documents:\n" +
                    json.dumps(evidence, ensure_ascii=False) + "\nQuestion: " + job["question"])]
        result["estimated_input_tokens"] = estimate_tokens([m.content for m in messages])
        reply = await model.ainvoke(messages)
        result.update(status="incomplete" if reply.response_metadata.get("finish_reason") == "length" else "completed",
                      answer=reply.content, response_metadata=reply.response_metadata)
    except Exception as error:
        result.update(status="failed", error_type=type(error).__name__, error_summary=str(error)[:500])
    finally:
        reqs = [r for r in model.ledger["requests"] if r.get("task") == key]
        result.update(elapsed_seconds=time.perf_counter() - started,
                      reported_tokens=sum(r["charged_tokens"] for r in reqs if r["usage_status"] == "reported"),
                      unknown_reserved_tokens=sum(r["charged_tokens"] for r in reqs if r["usage_status"] != "reported"))
        append_row(path, result)
        TAG.reset(token)
        print(f"full100 probe {result['status']}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
