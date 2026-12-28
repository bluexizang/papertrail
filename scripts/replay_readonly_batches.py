"""复放真实 Agent 提议的只读工具批次，比较串行和受控并发。"""

from __future__ import annotations

import asyncio
import argparse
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

ROOT = Path(__file__).resolve().parents[1]
site.addsitedir(str(ROOT / ".runtime/site-packages"))
sys.path[:0] = [str(ROOT / ".runtime/site-packages"), str(ROOT)]

from papertrail.config import Settings
from papertrail.mcp_client import connect_library
from scripts.evaluate_qasper import save_json
from scripts.evaluate_supplement import BASE, load_rows

OUT = ROOT / "outputs/evaluations/rag-followup-20261206/readonly-replay"
ALLOWED = {"get_paper", "read_paper", "read_passage", "read_neighbors", "find_in_paper"}


def select() -> list[dict[str, Any]]:
    """只选模型同一次回复、且原始执行全部成功的独立只读调用。"""
    candidates = []
    for path in sorted((OUT.parent / "strategy").glob("worker-*/generations.jsonl")):
        for row in load_rows(path):
            if row.get("group") != "C" or not row.get("trace"):
                continue
            trace = json.loads(Path(row["trace"]).read_text("utf-8"))
            events = trace["timeline"]
            starts = {e["event_id"]: e for e in events if e["kind"] == "tool.started"}
            done = {starts[e["span_id"]]["tool_call_id"]: e for e in events
                    if e["kind"] == "tool.finished" and e.get("status") == "ok" and e.get("span_id") in starts}
            for event in events:
                if event["kind"] != "model.finished":
                    continue
                calls = [c for c in event.get("response", {}).get("tool_calls", [])
                         if c["name"] in ALLOWED and c["id"] in done]
                if len(calls) >= 2:
                    candidates.append({"id": row["id"], "trace": row["trace"],
                        "model_event": event["event_id"], "calls": [
                            {"id": c["id"], "name": c["name"], "arguments": done[c["id"]]["arguments"]}
                            for c in calls]})
    # 每题优先一个批次；不足十题再使用其他批次，显式保留题目 ID。
    selected, seen = [], set()
    for item in candidates:
        if item["id"] not in seen:
            selected.append(item)
            seen.add(item["id"])
    selected += [x for x in candidates if x not in selected]
    return selected[:10]


def without_timing(value: Any, in_diagnostics: bool = False) -> Any:
    """仅忽略检索诊断中的耗时，保留分数、排序及证据正文。"""
    if isinstance(value, dict):
        return {key: without_timing(item, in_diagnostics or key == "diagnostics")
                for key, item in value.items() if not (in_diagnostics and key.endswith("seconds"))}
    if isinstance(value, list):
        return [without_timing(item, in_diagnostics) for item in value]
    return value


async def main(diagnose: bool) -> None:
    """在一个 MCP 服务内依次测量，保持调用 ID 与结果一一对应。"""
    batches = select()
    OUT.mkdir(parents=True, exist_ok=True)
    if diagnose:
        batches = json.loads((OUT / "frozen_batches.json").read_text("utf-8"))
        previous = json.loads((OUT / "results.json").read_text("utf-8"))
        batches = [b for b, result in zip(batches, previous) if not result["exact_result_equal"]]
    else:
        save_json(OUT / "frozen_batches.json", batches)
    data = OUT / "runtime-data"
    data.mkdir(exist_ok=True)
    original = BASE / "mdaqa/runtime-data"
    if not (data / "library.sqlite3").exists():
        with sqlite3.connect(original / "library.sqlite3") as src, sqlite3.connect(data / "library.sqlite3") as dst:
            src.backup(dst)
    if not (data / "papers").exists():
        shutil.copytree(original / "papers", data / "papers")
    settings = replace(Settings.from_env(), data_dir=data, embedding_api_key="", embedding_base_url="",
                       tavily_api_key="", request_timeout=180)
    records = []
    async with connect_library(settings) as client:
        for index, batch in enumerate(batches):
            async def once(parallel: bool) -> tuple[float, list[dict[str, Any]]]:
                async def call(item: dict[str, Any]) -> dict[str, Any]:
                    try:
                        result = await client.call(item["name"], item["arguments"])
                        encoded = json.dumps(result, sort_keys=True, ensure_ascii=False).encode("utf-8")
                        normalized = json.dumps(without_timing(result), sort_keys=True, ensure_ascii=False).encode("utf-8")
                        return {"id": item["id"], "status": "ok", "sha256": hashlib.sha256(encoded).hexdigest(),
                                "non_timing_sha256": hashlib.sha256(normalized).hexdigest()}
                    except Exception as error:
                        return {"id": item["id"], "status": "error", "error_type": type(error).__name__,
                                "error": str(error)[:240]}
                started = time.perf_counter()
                if parallel:
                    results = await asyncio.gather(*(call(item) for item in batch["calls"]))
                else:
                    results = [await call(item) for item in batch["calls"]]
                return time.perf_counter() - started, results

            first, second = ((False, True) if index % 2 == 0 else (True, False))
            t1, r1 = await once(first)
            t2, r2 = await once(second)
            serial_time, parallel_time = (t1, t2) if not first else (t2, t1)
            serial, parallel = (r1, r2) if not first else (r2, r1)
            record = {"case_id": batch["id"], "model_event": batch["model_event"],
                "calls": len(batch["calls"]), "first": "parallel" if first else "serial",
                "serial_seconds": serial_time, "parallel_seconds": parallel_time,
                "serial": serial, "parallel": parallel, "exact_result_equal": serial == parallel,
                "non_timing_equal": all(a.get("status") == b.get("status") == "ok" and
                    a.get("non_timing_sha256") == b.get("non_timing_sha256") for a, b in zip(serial, parallel))}
            records.append(record)
            save_json(OUT / ("diagnosis.json" if diagnose else "results.json"), records)
            print(f"replay {index + 1}/{len(batches)} exact={record['exact_result_equal']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnose", action="store_true")
    asyncio.run(main(parser.parse_args().diagnose))
