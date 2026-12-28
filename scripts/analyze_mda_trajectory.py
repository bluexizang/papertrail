"""离线分解既有MDA-QA轨迹，不发起模型或Embedding请求。"""

from __future__ import annotations

import json
import site
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
site.addsitedir(str(ROOT / ".runtime/site-packages"))
sys.path[:0] = [str(ROOT / ".runtime/site-packages"), str(ROOT)]

from papertrail.tokens import local_encoding


def read_rows(path: Path) -> list[dict[str, Any]]:
    """读取完成行，保留源文件。"""
    data = path.read_bytes()
    return [json.loads(line) for line in data[:data.rfind(b"\n") + 1].split(b"\n") if line]


def main() -> None:
    """按请求记录服务usage与可见上下文的独立近似估算。"""
    base = ROOT / "outputs/evaluations/rag-selection/supplement-20261205/mdaqa"
    output = ROOT / "outputs/evaluations/rag-followup-20261206/trajectory"
    output.mkdir(parents=True, exist_ok=True)
    inputs = read_rows(base / "generation_ledger.inputs.jsonl")
    by_task: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    for row in inputs:
        by_task[row["task"]].append(row["messages"])
    ledger = json.loads((base / "generation_ledger.json").read_text("utf-8"))["requests"]
    encoding = local_encoding()

    def count(value: Any) -> int:
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        return len(encoding.encode(text, disallowed_special=())) if encoding else len(text.encode("utf-8"))

    kinds = Counter()
    records = []
    per_round: dict[int, list[int]] = defaultdict(list)
    case_rows = []
    for case in read_rows(base / "generations.jsonl"):
        if case["group"] != "agent":
            continue
        trace = json.loads(Path(case["trace"]).read_text("utf-8"))
        requests = [r for r in ledger if r.get("task") == case["key"]]
        model_events = [e for e in trace["timeline"] if e["kind"] == "model.finished" and e.get("response")]
        schemas = trace.get("tool_schemas", [])
        estimates = by_task.get(case["key"], [])
        started = {e["event_id"]: e for e in trace["timeline"] if e["kind"] == "tool.started"}
        errors, tool_names = Counter(), Counter()
        for event in trace["timeline"]:
            if event["kind"] == "tool.finished":
                name = started.get(event.get("span_id"), {}).get("name", "unknown")
                tool_names[name] += 1
                if event["status"] != "ok":
                    errors[f"{name}:{event['status']}"] += 1
            elif event["kind"] == "tool.skipped":
                errors["skipped:" + event.get("reason", "unknown")] += 1
        verifies = [e for e in trace["timeline"] if e["kind"] == "answer.verified"]
        for i, event in enumerate(model_events):
            response = event["response"]
            usage = response.get("usage_metadata") or {}
            if usage.get("input_tokens") is not None:
                per_round[i + 1].append(usage["input_tokens"])
            categories = Counter()
            if i < len(estimates):
                for message in estimates[i]:
                    typ = message.get("type", "unknown")
                    content = str(message.get("content", ""))
                    if typ == "system":
                        category = "system"
                    elif typ == "human" and content.startswith("固定工作区数据"):
                        category = "stable_workspace"
                    elif typ == "human" and content.startswith("本轮动态状态"):
                        category = "dynamic_workspace"
                    elif typ == "human":
                        category = "user"
                    elif typ == "tool" and message.get("name") == "respond":
                        category = "respond_feedback"
                    elif typ == "tool":
                        category = "tool_observations"
                    elif typ in {"ai", "AIMessage", "AIMessageChunk"}:
                        category = "assistant_history"
                    else:
                        category = "other"
                    categories[category] += count(message)
                categories["tool_schemas"] = count(schemas)
            kinds[len(response.get("tool_calls", []))] += 1
            records.append({"case_id": case["id"], "round": i + 1,
                "span_id": event.get("span_id"), "usage": usage,
                "proposed_tools": len(response.get("tool_calls", [])),
                "estimated_categories": dict(categories),
                "estimate_note": "independent cl100k/UTF8 counts; not additive provider token accounting"})
        case_rows.append({"case_id": case["id"], "first_status": case["session_status"],
            "trace": case["trace"], "model_requests": len(model_events),
            "tool_executions": sum(tool_names.values()), "tools": dict(tool_names),
            "errors_and_skips": dict(errors), "verify_counts": dict(Counter(e["status"] for e in verifies)),
            "reported_first_tokens": case["reported_tokens"],
            "ledger_reported_tokens": sum(r["charged_tokens"] for r in requests if r["usage_status"] == "reported"),
            "ledger_unknown_reservation": sum(r["charged_tokens"] for r in requests if r["usage_status"] != "reported")})
    result = {"cases": case_rows, "requests": records,
        "round_means": [{"round": i, "n": len(v), "mean_input_tokens": statistics.mean(v)}
                        for i, v in sorted(per_round.items())],
        "proposed_batch_sizes": dict(kinds), "initial_cases": len(case_rows),
        "category_estimator": "cl100k_base without chat wire overhead" if encoding else "UTF8 bytes",
        "input_message_log_limitation": "streaming agent calls may be absent in ledger.inputs; trace model.started has actual messages"}
    # 流式调用由trace而不是BudgetedModel.ainvoke记录；用其model.started补齐缺项。
    trace_lookup = {x["case_id"]: json.loads(Path(x["trace"]).read_text("utf-8")) for x in case_rows}
    for row in records:
        if row["estimated_categories"]:
            continue
        trace = trace_lookup[row["case_id"]]
        starts = [e for e in trace["timeline"] if e["kind"] == "model.started"]
        if row["round"] > len(starts):
            continue
        categories = Counter()
        for msg in starts[row["round"] - 1].get("messages", []):
            typ, content = msg.get("type", "unknown"), str(msg.get("content", ""))
            if typ == "system": category = "system"
            elif typ == "human" and content.startswith("固定工作区数据"): category = "stable_workspace"
            elif typ == "human" and content.startswith("本轮动态状态"): category = "dynamic_workspace"
            elif typ == "human": category = "user"
            elif typ == "tool" and msg.get("name") == "respond": category = "respond_feedback"
            elif typ == "tool": category = "tool_observations"
            elif typ in {"ai", "AIMessage", "AIMessageChunk"}: category = "assistant_history"
            else: category = "other"
            categories[category] += count(msg)
        categories["tool_schemas"] = count(trace.get("tool_schemas", []))
        row["estimated_categories"] = dict(categories)
    (output / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"cases":len(case_rows),"requests":len(records),
        "ledger_mismatch_cases":sum(c["reported_first_tokens"] != c["ledger_reported_tokens"] for c in case_rows),
        "missing_category_requests":sum(not x["estimated_categories"] for x in records),
        "batch_sizes":dict(kinds)}, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
