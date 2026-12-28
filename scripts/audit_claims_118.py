"""针对评分异常，核对题118的参考要点是否真的出现在回答中。"""

from __future__ import annotations

import asyncio
import json
import site
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
site.addsitedir(str(ROOT / ".runtime/site-packages"))
sys.path[:0] = [str(ROOT / ".runtime/site-packages"), str(ROOT)]

from langchain_core.messages import HumanMessage, SystemMessage

from evaluation.rag_selection import TAG
from evaluation.runner import read_rows
from papertrail.config import FLASH_MODEL, Settings
from scripts.evaluate_qasper import save_json
from scripts.evaluate_supplement import create_metered
from scripts.run_full_context_followup import durable_json

BASE = ROOT / "outputs/evaluations/rag-followup-20261206"
OUT = BASE / "small-20261206/claim-audit-118-flash"


async def main() -> None:
    """只检查回答自身表达的参考要点，不以外部原文代替回答。"""
    OUT.mkdir(parents=True, exist_ok=True)
    destination = OUT / "audit.json"
    if destination.exists():
        return
    answers = {r["n"]: r["answer"] for p in (BASE / "full-context").glob("worker-*/generations.jsonl")
               for r in read_rows(p) if r.get("id") == 118 and r.get("status") == "completed"
               and r.get("n") in (3, 10, 20, 50)}
    last = read_rows(BASE / "small-full100/worker-0/generations.jsonl")
    answers[100] = last[0]["answer"]
    payload = {"question": "What are the different approaches to handling the combinatorial action space in reinforcement learning for ads allocation?",
        "reference_claims": {"A": "SHTAA combines instance transfer and strategy transfer between data-rich and data-poor scenarios.",
            "B": "CrossDQN uses state-action crossing and multi-channel attention units.",
            "C": "RAM decomposes into sequential recommendation and advertising decisions."}, "answers": answers}
    ledger = OUT / "judge_ledger.json"
    if not ledger.exists():
        save_json(ledger, {"path": str(ledger), "token_budget": 200000, "cost_budget": .24,
                           "price_upper_per_million": 1.2, "request_token_ceiling": 1000000,
                           "allow_pending": True, "requests": []})
    import evaluation.live
    import evaluation.rag_selection
    evaluation.live.save_json = durable_json
    evaluation.rag_selection.save_json = durable_json
    model = create_metered(replace(Settings.from_env(), request_timeout=180), OUT, "judge")
    tag = TAG.set("claim-audit:118")
    try:
        response = await model.ainvoke([SystemMessage(content=
            'Compare each answer ONLY with each reference claim. Do not use source documents or outside knowledge '
            'to fill missing details. For each answer and claim return covered, partial, absent, or contradicted, '
            'and explain exactly which stated details are missing. An unstated named mechanism is not covered. '
            'Separately note that whether a reference claim answers the question is a different issue. '
            'Return JSON {"results":[{"scale":int,"claims":{"A":{"status":str,"reason":str},'
            '"B":{"status":str,"reason":str},"C":{"status":str,"reason":str}}}]}.'),
            HumanMessage(content=json.dumps(payload, ensure_ascii=False))])
        if response.response_metadata.get("finish_reason") == "length":
            raise ValueError("要点评分截断")
        result = json.loads(response.content)
        save_json(destination, {"input": payload, "result": result, "judge_model": FLASH_MODEL,
                                "review": "same provider claim-focused audit"})
        print("claim audit completed", flush=True)
    finally:
        TAG.reset(tag)


if __name__ == "__main__":
    asyncio.run(main())
