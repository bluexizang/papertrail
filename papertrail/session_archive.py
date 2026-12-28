"""会话 SQLite 表结构与消息归档、摘要索引、时间线提取等纯逻辑。"""

from __future__ import annotations

import json
from typing import Any

SESSION_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, state TEXT NOT NULL,
    owner TEXT, lease_until REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS turns (
    id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
    scope TEXT NOT NULL, question TEXT NOT NULL,
    answer TEXT NOT NULL, messages TEXT NOT NULL, created REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS turns_by_session
ON turns(session_id, created);
CREATE TABLE IF NOT EXISTS evidence (
    session_id TEXT, scope TEXT, id TEXT, payload TEXT NOT NULL,
    PRIMARY KEY(session_id, scope, id)
);
CREATE TABLE IF NOT EXISTS context_originals (
    session_id TEXT, scope TEXT, id TEXT, content TEXT NOT NULL,
    PRIMARY KEY(session_id, scope, id)
);
CREATE TABLE IF NOT EXISTS context_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
    scope TEXT NOT NULL, target_id TEXT NOT NULL, action TEXT NOT NULL,
    payload TEXT NOT NULL, created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS context_messages (
    sequence INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
    scope TEXT NOT NULL, message_id TEXT NOT NULL, digest TEXT NOT NULL,
    payload TEXT NOT NULL, created REAL NOT NULL,
    UNIQUE(session_id, scope, message_id, digest)
);
CREATE TABLE IF NOT EXISTS session_meta (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, created REAL NOT NULL,
    updated REAL NOT NULL, token_limit INTEGER NOT NULL,
    preferences TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS model_requests (
    id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
    turn_id TEXT NOT NULL, reserved INTEGER NOT NULL,
    status TEXT NOT NULL, input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS requests_by_session
ON model_requests(session_id, turn_id);
"""


def verified_response_index(
    messages: str | list[dict[str, Any]], status: str = "ready"
) -> list[dict[str, Any]]:
    """从已交付的响应工具调用中提取可回读的结论索引。

    Parameters
    ----------
    messages : str | list[dict[str, Any]]
        LangChain 序列化后的单轮消息。
    status : str
        轮次状态；只有已完成轮次允许进入历史索引。

    Returns
    -------
    list[dict[str, Any]]
        含原文摘要与 chunk_id 的索引，不代替原始回答或证据。
    """
    if status != "ready":
        return []
    try:
        items = json.loads(messages) if isinstance(messages, str) else messages
    except (TypeError, json.JSONDecodeError):
        return []
    if not isinstance(items, list):
        return []

    feedback_by_call: dict[str, dict[str, Any]] = {}
    for item in items:
        if item.get("type") != "tool":
            continue
        data = item.get("data", {})
        if data.get("name") != "respond":
            continue
        try:
            feedback = json.loads(data.get("content", ""))
        except (TypeError, json.JSONDecodeError):
            continue
        if feedback.get("status") == "delivered":
            feedback_by_call[str(data.get("tool_call_id", ""))] = feedback

    for item in reversed(items):
        if item.get("type") != "ai":
            continue
        data = item.get("data", {})
        for call in reversed(data.get("tool_calls", [])):
            if call.get("name") != "respond":
                continue
            call_id = str(call.get("id", ""))
            if call_id not in feedback_by_call:
                continue
            arguments = call.get("args", {})
            result: list[dict[str, Any]] = []
            for fact in arguments.get("facts", []):
                evidence_ids = list(
                    dict.fromkeys(
                        citation.get("chunk_id", "")
                        for citation in fact.get("citations", [])
                        if citation.get("chunk_id")
                    )
                )
                if evidence_ids:
                    result.append(
                        {
                            "kind": "fact",
                            "text": str(fact.get("text", ""))[:500],
                            "evidence_ids": evidence_ids[:8],
                        }
                    )
            for analysis in arguments.get("analyses", []):
                evidence_ids = list(
                    dict.fromkeys(
                        str(identifier)
                        for identifier in analysis.get("basis", [])
                        if identifier
                    )
                )
                if evidence_ids:
                    result.append(
                        {
                            "kind": "analysis",
                            "text": str(analysis.get("text", ""))[:500],
                            "evidence_ids": evidence_ids[:8],
                        }
                    )
            return result[:6]
    return []


def compact_messages_to_capacity(
    messages: list[dict[str, Any]],
    pinned: set[str],
    capacity: int,
) -> list[dict[str, Any]]:
    """按轮次淘汰未置顶的早期消息，直到序列化长度不超过容量上限。"""
    groups: list[list[dict[str, Any]]] = []
    for message in messages:
        if message["type"] == "human" or not groups:
            groups.append([])
        groups[-1].append(message)
    current = [message for group in groups for message in group]
    while len(json.dumps(current, ensure_ascii=False)) > capacity:
        removable = next(
            (
                index
                for index, group in enumerate(groups[:-1])
                if not any(item.get("data", {}).get("id") in pinned for item in group)
            ),
            None,
        )
        if removable is None:
            break
        groups.pop(removable)
        current = [message for group in groups for message in group]
    return current


def extract_timeline_events(messages_json: str) -> list[dict[str, Any]]:
    """将单轮序列化消息转换为推理与工具时间线事件。"""
    events: list[dict[str, Any]] = []
    for message in json.loads(messages_json):
        data = message.get("data", {})
        if message.get("type") == "ai":
            reasoning = data.get("additional_kwargs", {}).get("reasoning_content")
            if reasoning:
                events.append({"kind": "reasoning", "text": reasoning})
            for call in data.get("tool_calls", []):
                events.append(
                    {
                        "kind": "tool_call",
                        "name": call.get("name"),
                        "arguments": call.get("args", {}),
                    }
                )
        elif message.get("type") == "tool":
            events.append(
                {
                    "kind": "tool_result",
                    "name": data.get("name"),
                    "text": str(data.get("content", ""))[:2000],
                }
            )
    return events
