"""分析已经保存的真实轨迹，不从日志推测模型未暴露的内部状态。"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from papertrail.tracing import summarize_prompt_cache


def analyze_trace(path: Path) -> dict[str, Any]:
    """关联调用 ID，报告耗时、重复调用、引用修订与可观察的故障。

    Returns
    -------
    dict[str, Any]
        确定性轨迹统计；无法从日志证明的质量与丢失原因保持未知。
    """
    trace = json.loads(path.read_text("utf-8"))
    events = trace.get("timeline", [])
    started = {e["event_id"]: e for e in events if e["kind"].endswith(".started")}
    durations: dict[str, float] = defaultdict(float)
    tools: Counter[str] = Counter()
    failures: Counter[str] = Counter()
    fingerprints: Counter[str] = Counter()
    calls = {}
    responses = []
    for event in events:
        kind = event["kind"]
        before = started.get(event.get("span_id"), {})
        if kind == "node.finished":
            durations[event.get("node", before.get("node", "unknown"))] += event.get(
                "duration_ms", 0
            )
        if kind == "model.finished" and event.get("status") == "ok":
            responses.append(event)
        if kind == "tool.started":
            name = event.get("name", "unknown")
            tools[name] += 1
            arguments = event.get("proposed_arguments", {})
            fingerprint = hashlib.sha256(
                json.dumps([name, arguments], sort_keys=True).encode()
            ).hexdigest()
            fingerprints[fingerprint] += 1
            calls[event.get("tool_call_id")] = {
                "name": name,
                "arguments": arguments,
                "start_event": event["event_id"],
            }
        if kind == "tool.finished" and event.get("status") != "ok":
            failures[before.get("name", "unknown")] += 1
    verified = [e for e in events if e["kind"] == "answer.verified"]
    metrics = [e for e in events if e["kind"] == "context.built"]
    output = trace.get("result") or {}
    return {
        "trace": str(path),
        "run_id": trace.get("run_id"),
        "session_id": trace.get("thread_id"),
        "status": trace.get("status"),
        "node_duration_ms": dict(durations),
        "slowest_node": max(durations, key=durations.get) if durations else None,
        "model_calls": len(responses),
        "tools": dict(tools),
        "tool_failures": dict(failures),
        "duplicate_proposals": sum(max(0, n - 1) for n in fingerprints.values()),
        "tool_call_links": calls,
        "prompt_cache": summarize_prompt_cache(responses),
        "verification_rejections": sum(
            e.get("status") == "needs_revision" for e in verified
        ),
        "verified_deliveries": sum(e.get("status") == "delivered" for e in verified),
        "context_calls": len(metrics),
        "context_estimated_tokens_saved": sum(
            e.get("estimated_tokens_saved", 0) for e in metrics
        ),
        "termination": [
            e for e in events if e["kind"] in {"control.decision", "budget.paused"}
        ],
        "reported_usage": trace.get("token_usage"),
        "citation_count": len(output.get("references", [])),
        "semantic_correctness": None,
        "context_information_loss": None,
        "limits": [
            "duplicate proposals can be legitimate retries",
            "semantic support requires labeled evidence",
            "node totals include nested model/tool work; do not add to those spans",
        ],
    }
