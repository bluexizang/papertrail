"""研究额度与暂停结果；额度追加不重置用户轮次或既有观察。"""

from __future__ import annotations

from typing import Any

from papertrail.config import Settings


def default_limits(settings: Settings) -> dict[str, int]:
    """返回新用户轮次的独立额度。"""
    return {
        "tokens": settings.turn_token_budget,
        "models": settings.max_model_rounds,
        "searches": settings.max_retrieval_rounds,
        "tools": settings.max_tool_calls,
    }


def pause_for_budget(
    state: dict[str, Any], resource: str, detail: dict[str, Any] | None = None
) -> None:
    """保存预算暂停，明确给出原轮次追加与继续命令。"""
    labels = {
        "turn_tokens": "本轮累计 Token 额度不足以发起下一次请求",
        "session_tokens": "会话累计 Token 额度不足以发起下一次请求",
        "models": "本轮模型调用次数已用尽",
        "searches": "本轮搜索次数已用尽",
        "tools": "本轮工具调用次数已用尽",
        "context": "当前轮次超过上下文工作窗口",
    }
    command = {
        "turn_tokens": "/budget add tokens 1000000",
        "session_tokens": "/budget add session 5000000",
        "models": "/budget add models 20",
        "searches": "/budget add searches 20",
        "tools": "/budget add tools 50",
        "context": "/budget set context 524288",
    }[resource]
    message = labels[resource] + "，已暂停并保存进度。"
    state["status"] = "paused"
    state["result"] = {
        "kind": "paused",
        "status": "discussion",
        "reason_code": resource,
        "message": message,
        "claims": [],
        "references": [],
        "limitations": [message],
        "budget_detail": detail or {},
        "markdown": message
        + "\n\n使用 `"
        + command
        + "` 追加或调整后继续原轮次；也可调整后运行 `/resume`。",
    }
