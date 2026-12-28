"""模型可操作的工作上下文视图与原始记录。"""

from __future__ import annotations

import json
import uuid
from typing import Any, Literal

from langchain_core.messages import (
    AIMessage,
    ToolMessage,
    messages_from_dict,
    messages_to_dict,
)
from pydantic import BaseModel, ConfigDict, Field

from papertrail.project_visibility import note_dependencies, visible_messages
from papertrail.sessions import SessionStore
from papertrail.tokens import estimate_tokens


class ContextAction(BaseModel):
    """一个上下文工具的检查、选择、编辑和回读动作。"""

    model_config = ConfigDict(extra="forbid")
    action: Literal[
        "inspect",
        "select",
        "compact",
        "externalize",
        "discard",
        "rewrite",
        "recall",
        "restore",
        "history",
        "rollback",
    ]
    target_ids: list[str] = Field(default_factory=list, max_length=20)
    text: str = Field(
        default="", max_length=24000, description="compact/rewrite 的新内容。"
    )
    selected: bool = Field(default=True, description="select 时是否保留所选内容。")
    start: int = Field(
        default=0, ge=0, description="inspect 的条目偏移，或 recall 的字符偏移。"
    )
    length: int = Field(default=6000, ge=100, le=24000)
    event_id: int | None = Field(
        default=None, ge=1, description="rollback 回到该操作之前的版本。"
    )


def manageable(message: Any) -> bool:
    """只修改工具观察或无工具调用的模型文字，保留消息协议。"""
    if isinstance(message, ToolMessage):
        return message.name not in {
            "respond",
            "manage_context",
            "read_evidence",
            "view_pdf_page",
            "read_figure",
        }
    return (
        isinstance(message, AIMessage)
        and not message.tool_calls
        and isinstance(message.content, str)
    )


def _encode_view(text: str, sources: list[str]) -> str:
    """沿用检查点的字符串字段，原子保存改写正文和来源版本。"""
    return json.dumps({"text": text, "sources": sources}, ensure_ascii=False)


def _covered(sources: object, allowed: set[str]) -> bool:
    """来源必须显式记录，空列表表示当时没有使用项目手记或个人资料。"""
    return isinstance(sources, list) and all(
        isinstance(source, str) and source in allowed for source in sources
    )


def _decode_view(raw: str, allowed: set[str]) -> str | None:
    """仅复用当前已授权消息覆盖的来源，旧版无来源文本回退到原文。"""
    try:
        entry = json.loads(raw)
    except (TypeError, ValueError, RecursionError):
        return None
    if not isinstance(entry, dict) or not isinstance(entry.get("text"), str):
        return None
    if not _covered(entry.get("sources"), allowed):
        return None
    return entry["text"]


def visible_views(
    views: dict[str, str], messages: list[dict[str, Any]]
) -> dict[str, str]:
    """从经过用户范围和版本过滤的消息中取得可见改写，不额外引入来源。"""
    if not views:
        return {}
    allowed = set(note_dependencies(messages, [], []))
    return {
        key: text
        for message in messages
        if (key := message["data"].get("id")) in views
        and (text := _decode_view(views[key], allowed)) is not None
    }


def apply_context_action(
    state: dict[str, Any], action: ContextAction, store: SessionStore, session_id: str
) -> dict[str, Any]:
    """修改工作视图并按会话与资料范围保存原始内容和操作事件。"""
    messages = messages_from_dict(state["messages"])
    for message in messages:
        if manageable(message) and not message.id:
            message.id = uuid.uuid4().hex
    state["messages"] = messages_to_dict(messages)
    allowed = visible_messages(
        store.path.with_name("projects.sqlite3"), session_id, state["messages"]
    )
    if allowed is not state["messages"]:
        messages = messages_from_dict(allowed)
    items = {
        message.id: message
        for message in messages
        if manageable(message) and message.id
    }
    stored = state.setdefault("context_views", {})
    views = visible_views(stored, allowed)
    pins = set(state.setdefault("context_pins", []))
    if action.action == "inspect":
        visible = [
            (
                message.model_copy(update={"content": views[message.id]})
                if message.id in views
                else message
            )
            for message in messages
        ]
        entries = list(items.items())
        page = entries[action.start : action.start + 50]
        return {
            "items": [
                {
                    "id": key,
                    "type": item.type,
                    "tool": getattr(item, "name", None),
                    "characters": len(str(item.content)),
                    "preview": views.get(key, str(item.content))[:180],
                    "view_characters": len(views.get(key, str(item.content))),
                    "selected": key in pins,
                    "edited": key in views,
                }
                for key, item in page
            ],
            "total": len(items),
            "next_start": action.start + 50 if action.start + 50 < len(items) else None,
            "estimated_message_tokens": estimate_tokens(messages_to_dict(visible)),
            "last_request_metrics": {
                key: state.get("context_metrics", {}).get(key)
                for key in (
                    "estimated_input_tokens",
                    "input_token_limit",
                    "compacted_observations",
                    "omitted_turns",
                )
            },
        }
    if not action.target_ids:
        raise ValueError("请先 inspect，再提供需要操作的 target_ids。")
    if len(set(action.target_ids)) != len(action.target_ids):
        raise ValueError("target_ids 不能重复。")
    if action.action in {"history", "recall"}:
        if len(action.target_ids) != 1:
            raise ValueError("每次只能查看一个上下文条目的历史或原文。")
        target = action.target_ids[0]
        selected = items.get(target)
        if selected is None:
            if any(m["data"].get("id") == target for m in state["messages"]):
                raise ValueError("指定上下文不可回读。")
            archived = store.check_archived_context(
                session_id, state["scope_id"], target
            )
            if archived is None:
                raise ValueError("当前资料范围没有可核验的原始上下文。")
            selected = messages_from_dict([archived])[0]
            if not manageable(selected):
                raise ValueError("指定上下文不可回读。")
        if action.action == "recall":
            # 视图改写独立于原始消息。不能用相同 ID 的早期快照替换已核验正文。
            original = str(selected.content)
            end = action.start + action.length
            return {
                "id": target,
                "text": original[action.start : end],
                "total": len(original),
                "next_start": end if end < len(original) else None,
            }
        events = store.context_action_history(session_id, state["scope_id"], target)
        # 旧版事件没有来源，允许选择回滚点，但不展示未经核验的正文。
        permitted = set(note_dependencies(allowed, [], []))
        for event in events:
            if not _covered(event.pop("sources", None), permitted):
                event.pop("replacement_preview", None)
        return {"id": target, "events": events}
    missing = [key for key in action.target_ids if key not in items]
    if missing:
        raise ValueError("指定条目不在当前可编辑视图：" + ", ".join(missing))
    if action.action in {"compact", "rewrite"} and not action.text.strip():
        raise ValueError("compact/rewrite 需要提供替换内容。")
    if action.action in {"compact", "rewrite"} and len(action.target_ids) != 1:
        raise ValueError("compact/rewrite 每次处理一个条目。")
    previous_actions = (
        {
            key: store.latest_context_action(
                session_id, state["scope_id"], key, event_id=action.event_id
            )
            for key in action.target_ids
        }
        if action.action == "rollback"
        else {}
    )
    if action.action == "rollback" and any(
        previous_actions[key] is None for key in action.target_ids
    ):
        raise ValueError("没有可回滚的上下文修改。")
    sources = note_dependencies(allowed, [], [])
    for key in action.target_ids:
        original = str(items[key].content)
        previous = previous_actions.get(key)
        before = {
            "view": stored[key] if key in views else None,
            "selected": key in pins,
        }
        state.setdefault("context_events_pending", []).append(
            {
                "target_id": key,
                "action": action.action,
                "original": original,
                "payload": {
                    "text": action.text
                    if action.action in {"compact", "rewrite"}
                    else "",
                    "sources": sources,
                    "selected": action.selected,
                    "before": before,
                },
            }
        )
        if action.action == "select":
            pins.add(key) if action.selected else pins.discard(key)
        elif action.action == "restore":
            stored.pop(key, None)
        elif action.action == "rollback":
            snapshot = previous["before"]
            if (
                snapshot["view"] is None
                or _decode_view(snapshot["view"], set(sources)) is None
            ):
                stored.pop(key, None)
            else:
                stored[key] = snapshot["view"]
            pins.add(key) if snapshot["selected"] else pins.discard(key)
        elif action.action in {"compact", "rewrite"}:
            stored[key] = _encode_view(
                action.text + f"\n[原始内容可用 manage_context recall 回读：{key}]",
                sources,
            )
        else:
            stored[key] = _encode_view(
                f"[内容已移出工作视图；manage_context recall 可回读原文：{key}]",
                [],
            )
    state["context_pins"] = sorted(pins)
    return {"action": action.action, "updated": action.target_ids}
