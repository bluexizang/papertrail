"""在隔离环境比较轻量规划与显式 LangGraph 计划执行。"""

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
from typing import Any, TypedDict
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
site.addsitedir(str(ROOT / ".runtime/site-packages"))
sys.path[:0] = [str(ROOT / ".runtime/site-packages"), str(ROOT)]

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from evaluation.rag_selection import SYSTEM, TAG
from evaluation.runner import append_row, read_rows
from papertrail.config import Settings
from papertrail.context import INSTRUCTIONS
from papertrail.runtime import run_question
from scripts.evaluate_qasper import save_json
from scripts.evaluate_supplement import BASE, create_metered
from scripts.run_agent_followup import PROMPT
from scripts.run_full_context_followup import durable_json

OUT = ROOT / "outputs/evaluations/rag-followup-20261206/planning"


class PlanState(TypedDict, total=False):
    """显式计划图的可追溯状态。"""

    phases: list[list[str]]
    phase: int
    run_records: list[dict[str, Any]]
    replans: int
    plan_records: list[dict[str, Any]]
    failure: str
    status: str
    answer: str


async def main(worker: int, workers: int, ids: set[int], groups: set[str], retry: bool) -> None:
    """独立分片执行轻量规划与计划执行，各方案计入全部调用。"""
    out = (OUT.parent / "planning-retry" if retry else OUT) / f"worker-{worker}"
    data = out / "runtime-data"
    data.mkdir(parents=True, exist_ok=True)
    original = BASE / "mdaqa/runtime-data"
    database = data / "library.sqlite3"
    if not database.exists():
        with sqlite3.connect(original / "library.sqlite3") as src, sqlite3.connect(database) as dst:
            src.backup(dst)
    if not (data / "papers").exists():
        shutil.copytree(original / "papers", data / "papers")
    with sqlite3.connect(database) as db:
        mapping = dict(db.execute("SELECT title,paper_id FROM papers"))
    settings = replace(Settings.from_env(), data_dir=data, tavily_api_key="", embedding_token_budget=3000000,
                       max_output_tokens=8192, deepseek_thinking=True, request_timeout=180)
    ledger = out / "generation_ledger.json"
    if not ledger.exists():
        save_json(ledger, {"path": str(ledger), "token_budget": 2000000, "cost_budget": 2.4,
            "price_upper_per_million": 1.2, "request_token_ceiling": 1000000,
            "allow_pending": True, "requests": []})
    import evaluation.live
    import evaluation.rag_selection
    evaluation.live.save_json = durable_json
    evaluation.rag_selection.save_json = durable_json
    model = create_metered(settings, out, "generation")
    cases = {c["id"]: c for c in json.loads((BASE / "frozen_sample.json").read_text("utf-8"))["mdaqa"]}
    jobs = sorted((j for j in json.loads((BASE / "mdaqa/generation_plan.json").read_text("utf-8"))
                   if j["group"] == "agent" and (not ids or j["id"] in ids)), key=lambda j: j["id"])
    assigned = jobs[worker::workers]
    config = {"worker": worker, "workers": workers, "jobs": assigned, "model": "deepseek-flash",
              "token_budget": 2000000, "cost_upper_usd": 2.4, "planner_max_phases": 2,
              "max_replans": 1, "batch_prompt": PROMPT,
              "agent_baseline": "strategy C", "judge_ground_truth_exposed_to_model": False}
    config_path = out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text("utf-8")) != config:
        raise ValueError("规划实验配置发生变化。")
    if not config_path.exists():
        save_json(config_path, config)
    path = out / "generations.jsonl"
    done = {r["key"] for r in read_rows(path)}

    for job in assigned:
        case = cases[job["id"]]
        paper_ids = [mapping[p] for p in job["pool"]]
        for group in (("light", "plan") if job["id"] % 2 else ("plan", "light")):
            if group not in groups:
                continue
            key = f"{job['id']}:{group}"
            if key in done:
                continue
            tag = TAG.set(key)
            start = time.perf_counter()
            row: dict[str, Any] = {"id": job["id"], "group": group, "key": key, "pool": job["pool"]}
            instructions = INSTRUCTIONS + "\n\n" + PROMPT
            if group == "light":
                instructions += "\n先给出简短且可修改的研究计划，再根据工具观察动态执行。"
            try:
                with patch("papertrail.context.INSTRUCTIONS", instructions), \
                        patch("papertrail.runtime.create_chat_model", return_value=model):
                    if group == "light":
                        actual = await run_question(settings, SYSTEM + "\nQuestion: " + case["question"],
                                                    paper_ids=paper_ids, source_mode="local")
                        row.update(answer=actual["result"].get("markdown", ""), trace=actual["trace"],
                                   structured_result=actual["result"], session_status=actual["session_status"],
                                   tool_calls=actual["tool_calls"],
                                   status="completed" if actual["session_status"] == "ready" else "incomplete")
                    else:
                        async def plan(state: PlanState) -> dict[str, Any]:
                            reason = state.get("failure", "")
                            prompt = ('Plan research using only local paper search/read tools. Return JSON only: '
                                '{"phases":[["independent step", ...], ...]}. '
                                'Use one or two ordered phases, with one to eight steps per phase; '
                                'steps inside a phase must be independent. '
                                'Do not assume which papers contain the answer. '
                                'Plan for evidence and citation, and revise if a prior phase failed. '
                                'Question: ' + case["question"] + '\nPrior failure: ' + reason[:1000])
                            messages = [SystemMessage(content="Return a compact valid JSON research plan."),
                                        HumanMessage(content=prompt)]
                            reqs = [r for r in model.ledger["requests"] if r.get("task") == key]
                            reserve = len(json.dumps([message.model_dump(mode="json") for message in messages],
                                                     ensure_ascii=False).encode()) + 8192 + 1024
                            if len(reqs) >= 60 or sum(r["charged_tokens"] for r in reqs) + reserve > 2000000:
                                return {"status": "incomplete", "failure": "aggregate_budget_exhausted"}
                            response = await model.ainvoke(messages)
                            raw = str(response.content).strip()
                            if raw.startswith("```"):
                                raw = raw.split("\n", 1)[1].rsplit("```", 1)[0]
                            parsed = json.loads(raw)
                            phases = parsed.get("phases")
                            if not isinstance(phases, list) or not 1 <= len(phases) <= 2 or any(
                                not isinstance(p, list) or not 1 <= len(p) <= 8 or
                                any(not isinstance(x, str) or not 1 <= len(x) <= 500 for x in p) for p in phases):
                                raise ValueError("计划结构不符合冻结协议")
                            return {"phases": phases, "phase": 0, "failure": "",
                                    "plan_records": state.get("plan_records", []) + [{"plan": parsed, "prior_failure": reason}]}

                        async def execute(state: PlanState) -> dict[str, Any]:
                            records = state.get("run_records", [])
                            reqs = [r for r in model.ledger["requests"] if r.get("task") == key]
                            remain_rounds = 60 - len(reqs)
                            remain_tools = 200 - sum(r.get("tool_calls", 0) for r in records)
                            remain_search = 60 - sum(r.get("search_calls", 0) for r in records)
                            remain_tokens = 2000000 - sum(r["charged_tokens"] for r in reqs)
                            if min(remain_rounds, remain_tools, remain_search, remain_tokens) <= 0:
                                return {"status": "incomplete", "failure": "aggregate_budget_exhausted"}
                            limits = replace(settings, max_model_rounds=remain_rounds, max_tool_calls=remain_tools,
                                             max_retrieval_rounds=remain_search, turn_token_budget=remain_tokens)
                            phase = state["phase"]
                            prompt = (SYSTEM + "\nOriginal question: " + case["question"] +
                                "\nExecute this research phase and report evidence and gaps; "
                                "propose independent read-only tool calls together when possible. " +
                                json.dumps(state["phases"][phase], ensure_ascii=False))
                            thread = f"plan-{job['id']}-{worker}"
                            actual = await run_question(limits, prompt, thread_id=thread, paper_ids=paper_ids, source_mode="local")
                            record = {name: actual.get(name) for name in ("trace", "session_status", "model_rounds",
                                      "search_calls", "tool_calls", "result")}
                            records = records + [record]
                            if actual["session_status"] != "ready":
                                return {"run_records": records, "failure": str(actual["result"])[:1000],
                                        "status": "replan" if state.get("replans", 0) < 1 else "incomplete"}
                            return {"run_records": records, "phase": phase + 1, "status": "executing"}

                        async def synthesize(state: PlanState) -> dict[str, Any]:
                            records = state.get("run_records", [])
                            reqs = [r for r in model.ledger["requests"] if r.get("task") == key]
                            remaining = (60 - len(reqs), 200 - sum(r.get("tool_calls", 0) for r in records),
                                         60 - sum(r.get("search_calls", 0) for r in records),
                                         2000000 - sum(r["charged_tokens"] for r in reqs))
                            if min(remaining) <= 0:
                                return {"status": "incomplete", "failure": "aggregate_budget_exhausted"}
                            limits = replace(settings, max_model_rounds=remaining[0], max_tool_calls=remaining[1],
                                             max_retrieval_rounds=remaining[2], turn_token_budget=remaining[3])
                            actual = await run_question(limits, SYSTEM + "\nNow synthesize the final answer to: " +
                                case["question"] + "\nUse the evidence collected, check citations, and use tools if needed.",
                                thread_id=f"plan-{job['id']}-{worker}", paper_ids=paper_ids, source_mode="local")
                            record = {name: actual.get(name) for name in ("trace", "session_status", "model_rounds",
                                      "search_calls", "tool_calls", "result")}
                            return {"run_records": records + [record], "answer": actual["result"].get("markdown", ""),
                                    "status": "completed" if actual["session_status"] == "ready" else "incomplete"}

                        def route(state: PlanState) -> str:
                            if state.get("status") == "incomplete":
                                return "end"
                            if state.get("status") == "replan":
                                return "replan" if state.get("replans", 0) < 1 else "end"
                            return "execute" if state["phase"] < len(state["phases"]) else "synthesize"

                        async def replan(state: PlanState) -> dict[str, Any]:
                            result = await plan(state)
                            result["replans"] = state.get("replans", 0) + 1
                            if result.get("status") != "incomplete":
                                result["status"] = "executing"
                            return result

                        graph = StateGraph(PlanState)
                        graph.add_node("plan", plan)
                        graph.add_node("execute", execute)
                        graph.add_node("replan", replan)
                        graph.add_node("synthesize", synthesize)
                        graph.add_edge(START, "plan")
                        graph.add_conditional_edges("plan", route, {"execute": "execute", "end": END})
                        graph.add_conditional_edges("execute", route, {"execute": "execute", "replan": "replan",
                                                                       "synthesize": "synthesize", "end": END})
                        graph.add_conditional_edges("replan", route, {"execute": "execute", "end": END})
                        graph.add_edge("synthesize", END)
                        actual = await graph.compile().ainvoke({"phase": 0, "replans": 0, "run_records": [],
                                                                "plan_records": [], "status": "executing"})
                        row.update(status=actual.get("status", "incomplete"), answer=actual.get("answer", ""),
                                   plan_records=actual.get("plan_records", []), run_records=actual.get("run_records", []),
                                   failure=actual.get("failure"), replans=actual.get("replans", 0))
            except Exception as error:
                row.update(status="failed", error_type=type(error).__name__, error_summary=str(error)[:240])
            finally:
                requests = [r for r in model.ledger["requests"] if r.get("task") == key]
                row.update(elapsed_seconds=time.perf_counter() - start, model_calls=len(requests),
                    reported_tokens=sum(r["charged_tokens"] for r in requests if r["usage_status"] == "reported"),
                    unknown_reserved_tokens=sum(r["charged_tokens"] for r in requests if r["usage_status"] != "reported"))
                append_row(path, row)
                TAG.reset(tag)
                print(f"planning worker={worker} {key} {row['status']}", flush=True)
            if any(r["usage_status"] != "reported" for r in model.ledger["requests"]):
                raise RuntimeError("存在用量未知请求，停止后续收费调用。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--ids", required=True)
    parser.add_argument("--groups", default="light,plan")
    parser.add_argument("--retry", action="store_true")
    args = parser.parse_args()
    asyncio.run(main(args.worker, args.workers, {int(value) for value in args.ids.split(",") if value},
                     {value for value in args.groups.split(",") if value}, args.retry))
