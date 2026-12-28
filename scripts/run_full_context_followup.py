"""按嵌套多论文语料实测全文输入质量和容量边界。"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import site
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
site.addsitedir(str(ROOT / ".runtime/site-packages"))
sys.path[:0] = [str(ROOT / ".runtime/site-packages"), str(ROOT)]

from langchain_core.messages import HumanMessage, SystemMessage

from evaluation.rag_selection import SYSTEM, TAG
from evaluation.runner import append_row, read_rows, source_hashes
from papertrail.config import Settings
from papertrail.tokens import estimate_tokens
from scripts.evaluate_qasper import save_json
from scripts.evaluate_supplement import BASE, LIT_SOURCE, MDA_SOURCE, create_metered

OUTPUT = ROOT / "outputs/evaluations/rag-followup-20261206/full-context"
SCALES = (5, 10, 20, 50, 100)


def durable_json(path: Path, value: Any) -> None:
    """兼容 Windows 短时共享冲突，保留失败时的预留文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        temporary = Path(stream.name)
    for attempt in range(10):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.05 * (attempt + 1))


def frozen() -> tuple[dict[str, Path], list[dict[str, Any]]]:
    """冻结100篇原文和每题嵌套池；金标仅用于池构造和评分。"""
    mda = {"mda:" + p.stem: p for p in MDA_SOURCE.glob("*.txt")}
    lit = sorted(LIT_SOURCE.glob("*.txt"))
    random.Random(20261206).shuffle(lit)
    if len(mda) != 63 or len(lit) < 37:
        raise ValueError("源文献数量与预期不符。")
    corpus = {**mda, **{"lit:" + p.stem: p for p in lit[:37]}}
    sample = json.loads((BASE / "frozen_sample.json").read_text("utf-8"))["mdaqa"]
    jobs = []
    for case in sorted(sample, key=lambda c: c["id"]):
        targets = ["mda:" + p for p in case["support"]]
        rest = sorted(set(corpus) - set(targets))
        random.Random(20261206 + case["id"]).shuffle(rest)
        for n in (len(targets), *SCALES):
            selected = targets + rest[:n - len(targets)]
            selected.sort(key=lambda p: hashlib.sha256(f"{case['id']}:{p}".encode()).hexdigest())
            jobs.append({"key": f"{case['id']}:full:{n}", "id": case["id"], "n": n,
                         "pool": selected, "question": case["question"]})
    manifest = {"seed": 20261206, "source_sha256": source_hashes(),
                "corpus": {key: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                           for key, path in sorted(corpus.items())},
                "jobs": jobs, "model": "deepseek-flash", "thinking": True,
                "generator_token_limit": 90000000, "generator_usd_upper": 108,
                "price_upper_usd_per_million": 1.2, "output_reserve": 8192,
                "preflight_margin": 4096, "actual_billed_cost_usd": None,
                "caveat": "support-informed candidate pools; cross-source document identity not independently deduplicated"}
    path = OUTPUT / "config.json"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if path.exists() and json.loads(path.read_text("utf-8")) != manifest:
        raise ValueError("冻结全文语料、计划或代码发生变化。")
    if not path.exists():
        save_json(path, manifest)
    return corpus, jobs


async def main(worker: int, workers: int, segment: int) -> None:
    """实际发送完整文档；本地估计过长和服务拒绝分别记录。"""
    corpus, jobs = frozen()
    out = OUTPUT / f"worker-{worker}"
    out.mkdir(parents=True, exist_ok=True)
    ledger_out = out if segment == 0 else out / f"segment-{segment}"
    ledger_out.mkdir(parents=True, exist_ok=True)
    ledger = ledger_out / "generation_ledger.json"
    previous_ledgers = [out / "generation_ledger.json"] + [out / f"segment-{n}/generation_ledger.json"
                                                          for n in range(1, segment)]
    prior_requests = []
    for path in previous_ledgers if segment else []:
        if not path.exists():
            raise ValueError("上一段账本缺失。")
        prior_requests.extend(json.loads(path.read_text("utf-8"))["requests"])
    prior_charge = sum(r["charged_tokens"] for r in prior_requests)
    if not ledger.exists():
        save_json(ledger, {"path": str(ledger), "token_budget": 45000000 - prior_charge,
                 "cost_budget": (45000000 - prior_charge) * 1.2 / 1000000, "price_upper_per_million": 1.2,
                 "request_token_ceiling": 1000000, "allow_pending": True, "requests": []})
    settings = replace(Settings.from_env(), data_dir=out / "runtime-data", tavily_api_key="",
                       max_output_tokens=8192, deepseek_thinking=True, request_timeout=180)
    import evaluation.live
    import evaluation.rag_selection
    evaluation.live.save_json = durable_json
    evaluation.rag_selection.save_json = durable_json
    model = create_metered(settings, ledger_out, "generation")
    result_path = out / "generations.jsonl"
    done = {row["key"] for row in read_rows(result_path)}
    for prior in prior_requests:
        key = prior.get("task")
        if prior.get("usage_status") != "reported" and key and key not in done:
            append_row(result_path, {"key": key, "status": "interrupted", "reason": "prior_request_usage_unknown",
                                     "unknown_reserved_tokens": prior["charged_tokens"]})
            done.add(key)
    ids = sorted({job["id"] for job in jobs})
    assigned = set(ids[worker::workers])
    for job in jobs:
        if job["id"] not in assigned or job["key"] in done:
            continue
        tag = TAG.set(job["key"])
        started = time.perf_counter()
        row = {key: value for key, value in job.items() if key != "question"}
        try:
            evidence = [{"paper_id": key, "text": corpus[key].read_text("utf-8")} for key in job["pool"]]
            messages = [SystemMessage(content=SYSTEM), HumanMessage(content="Documents:\n" +
                json.dumps(evidence, ensure_ascii=False) + "\nQuestion: " + job["question"])]
            estimated = estimate_tokens([m.content for m in messages])
            row["estimated_input_tokens"] = estimated
            row["configured_model_context_tokens"] = settings.model_context_tokens
            if estimated + 8192 + 4096 > settings.model_context_tokens:
                row.update(status="not_executable", reason="estimated_over_configured_limit")
            else:
                reply = await model.ainvoke(messages)
                row.update(status="completed", answer=reply.content, response_metadata=reply.response_metadata)
                if reply.response_metadata.get("finish_reason") == "length":
                    row.update(status="incomplete", reason="output_length")
        except Exception as error:
            row.update(status="failed", error_type=type(error).__name__, error_summary=str(error)[:240])
        finally:
            reqs = [r for r in model.ledger["requests"] if r.get("task") == job["key"]]
            row.update(elapsed_seconds=time.perf_counter() - started, model_calls=len(reqs),
                       reported_tokens=sum(r["charged_tokens"] for r in reqs if r["usage_status"] == "reported"),
                       unknown_reserved_tokens=sum(r["charged_tokens"] for r in reqs if r["usage_status"] != "reported"))
            append_row(result_path, row)
            TAG.reset(tag)
            print(f"full worker={worker} {job['key']} {row['status']}", flush=True)
        if any(r["usage_status"] != "reported" for r in model.ledger["requests"]):
            raise RuntimeError("存在用量未知请求，停止后续收费调用。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--segment", type=int, default=0)
    args = parser.parse_args()
    asyncio.run(main(args.worker, args.workers, args.segment))
