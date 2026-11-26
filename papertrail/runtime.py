"""组装持续会话、工具能力、持久状态与运行记录。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import uuid
from dataclasses import replace
from typing import Any, Awaitable, Callable

from langchain_core.messages import (
    HumanMessage,
    ToolMessage,
    messages_from_dict,
    messages_to_dict,
)

from papertrail.budgets import default_limits
from papertrail.config import ROOT, Settings
from papertrail.folders import FolderLibrary
from papertrail.graph import pending_calls, run_graph
from papertrail.mcp_client import connect_research_tools
from papertrail.model import create_chat_model
from papertrail.sessions import SessionStore
from papertrail.tools import LOCAL_WRITE_TOOLS, ONLINE_TOOLS, internal_tools
from papertrail.tracing import RunTrace, corpus_snapshot


async def run_question(
    settings: Settings,
    question: str | None,
    thread_id: str | None = None,
    paper_ids: list[str] | None = None,
    source_mode: str = "local",
    task_type: str = "answer",
    folder_id: str | None = None,
    on_event: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    job_id: str | None = None,
    knowledge_base_id: str | None = None,
) -> dict[str, Any]:
    """提交消息或恢复中断步骤；同会话继续使用证据和研究笔记。

    Parameters
    ----------
    question : str | None
        新用户消息；None 恢复失败或取消的当前轮。
    thread_id : str | None
        持久会话 ID，未提供则新建。

    Returns
    -------
    dict
        会话状态、本轮回答、运行记录和计数。
    """
    thread_id = thread_id or uuid.uuid4().hex
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", thread_id):
        raise ValueError("会话 ID 只允许 1–64 位字母、数字、下划线和连字符。")
    if question is not None and not 1 <= len(question.strip()) <= 8000:
        raise ValueError("用户消息长度需为 1–8000 字符。")
    if source_mode not in {"local", "combined", "online"}:
        raise ValueError("资料模式必须为 local、combined 或 online。")
    store = SessionStore(
        settings.data_dir,
        settings.max_context_characters,
        settings.session_token_budget,
    )
    preferences = store.preferences(thread_id)
    settings = replace(
        settings,
        **{
            key: value
            for key, value in preferences.items()
            if key
            in {
                "max_output_tokens",
                "max_context_tokens",
                "turn_token_budget",
                "max_model_rounds",
                "max_retrieval_rounds",
                "max_tool_calls",
                "deepseek_thinking",
            }
        },
    )
    trace = RunTrace(
        ROOT,
        settings,
        thread_id,
        {
            "question": question,
            "paper_ids": paper_ids,
            "folder_id": folder_id,
            "source_mode": source_mode,
            "task_type": task_type,
            "resume": question is None,
            "job_id": job_id,
        },
    )
    owner = trace.data["run_id"]
    acquired = False
    execution_started = False
    state: dict[str, Any] = {}
    try:
        previous = store.acquire(thread_id, owner)
        acquired = True
        if question is None:
            if not previous or previous.get("status") not in {
                "failed",
                "paused",
                "running",
            }:
                raise ValueError("该会话没有可恢复的中断步骤。")
            state = previous
            knowledge_base_id = state.get("scope", {}).get("knowledge_base_id")
            state.setdefault("limits", default_limits(settings))
            state.setdefault(
                "budget_baseline", state.get("token_usage", {}).get("total_tokens", 0)
            )
            state["status"] = {
                "answer": "ready",
                "question": "awaiting_user",
            }.get(state.get("result", {}).get("kind"), "running")
            source_mode = state["scope"]["source_mode"]
            trace.record(
                "session.resumed",
                turn_id=state["turn_id"],
                model_rounds=state["model_rounds"],
                tool_calls=state["tool_calls"],
            )
        else:
            online_only = source_mode == "online"
            if online_only:
                paper_ids, folder_id = [], None
            if knowledge_base_id and not online_only:
                from papertrail.knowledge_bases import KnowledgeBaseRegistry
                from papertrail.library import PaperLibrary

                paper_store = PaperLibrary(settings)
                try:
                    existing = [item["paper_id"] for item in paper_store.list_papers()]
                finally:
                    paper_store.close()
                registry = KnowledgeBaseRegistry(settings.data_dir)
                registry.list(existing)
                available_knowledge = set(registry.paper_ids(knowledge_base_id))
                if paper_ids is not None and not set(paper_ids).issubset(
                    available_knowledge
                ):
                    raise ValueError("所选论文不属于当前知识库。")
                paper_ids = (
                    sorted(available_knowledge)
                    if paper_ids is None
                    else sorted(set(paper_ids))
                )
            if folder_id:
                available = FolderLibrary(settings).current_ids(folder_id)
                if (
                    paper_ids is not None
                    and not knowledge_base_id
                    and not set(paper_ids).issubset(available)
                ):
                    raise ValueError("所选论文不属于当前引用库。")
                paper_ids = (
                    sorted(set(paper_ids) & set(available))
                    if paper_ids is not None and knowledge_base_id
                    else paper_ids
                    if paper_ids is not None
                    else available
                )
            if paper_ids is not None:
                paper_ids = sorted(set(paper_ids))
                if len(paper_ids) > 500:
                    raise ValueError("单次引用范围最多 500 份资料。")
            scope = {
                "paper_ids": paper_ids,
                "folder_id": folder_id,
                "source_mode": source_mode,
            }
            if knowledge_base_id:
                scope["knowledge_base_id"] = knowledge_base_id
            scope_id = hashlib.sha256(
                json.dumps(scope, sort_keys=True).encode()
            ).hexdigest()
            same_scope = previous and previous.get("scope_id") == scope_id
            state = {
                "scope": scope,
                "scope_id": scope_id,
                "messages": previous["messages"] if same_scope else [],
                "evidence": previous["evidence"] if same_scope else {},
                "notes": previous["notes"] if same_scope else {},
                "question": question.strip(),
                "turn_id": uuid.uuid4().hex,
                "model_rounds": 0,
                "search_calls": 0,
                "tool_calls": 0,
                "token_usage": {},
                "status": "running",
                "result": {},
                "answer_draft": None,
                "verification": None,
                "limits": default_limits(settings),
                "budget_baseline": 0,
            }
            state["response_preference"] = task_type
            messages = messages_from_dict(state["messages"])
            for call in pending_calls(state):
                messages.append(
                    ToolMessage(
                        name=call["name"],
                        tool_call_id=call["id"],
                        content='{"error":"用户新消息已取代此前待执行请求。"}',
                    )
                )
            messages.append(HumanMessage(content=question.strip()))
            state["messages"] = messages_to_dict(messages)
            trace.record(
                "session.turn_started",
                scope_id=scope_id,
                reused_context=bool(same_scope),
                notes=state["notes"],
            )
        store.save(thread_id, owner, state)
        execution_started = True
        trace.data["effective_request"] = {
            "question": state["question"],
            **state["scope"],
        }
        trace.data["corpus"] = corpus_snapshot(settings, state["scope"]["paper_ids"])
        async with connect_research_tools(
            settings, online=source_mode != "local"
        ) as client:
            tools = await client.tools()
            if source_mode == "online":
                tools = [
                    tool
                    for tool in tools
                    if tool.name in ONLINE_TOOLS | LOCAL_WRITE_TOOLS
                ]
            tools += internal_tools()
            trace.data["tool_schemas"] = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "schema": tool.args_schema
                    if isinstance(tool.args_schema, dict)
                    else tool.args_schema.model_json_schema(),
                }
                for tool in tools
            ]
            state = await run_graph(
                settings,
                state,
                create_chat_model(settings),
                client,
                tools,
                trace.data["corpus"]["papers"],
                store,
                thread_id,
                trace,
                on_event,
                resume=question is None,
            )
        store.save(thread_id, owner, state, release=True)
        acquired = False
        report = trace.directory / "answer.md"
        report.write_text(state["result"]["markdown"], encoding="utf-8")
        output = {
            "thread_id": thread_id,
            "run_id": owner,
            "turn_id": state["turn_id"],
            "session_status": state["status"],
            "question": state["question"],
            "model": settings.deepseek_model,
            "result": state["result"],
            "model_rounds": state["model_rounds"],
            "search_calls": state["search_calls"],
            "tool_calls": state["tool_calls"],
            "token_usage": state["token_usage"],
            "scope": state["scope"],
            "notes": state["notes"],
            "budget": store.budget(thread_id, state),
            "report": str(report),
            "trace": str(trace.directory / "trace.json"),
        }
        trace.finish(
            "incomplete"
            if state["result"].get("kind") == "incomplete"
            else "paused"
            if state["status"] == "paused"
            else "completed",
            output,
        )
        return output
    except BaseException as error:
        if acquired:
            if state and execution_started:
                state = store.get(thread_id) or state
                state["status"] = (
                    "paused" if isinstance(error, asyncio.CancelledError) else "failed"
                )
            store.save(
                thread_id,
                owner,
                state if execution_started else (previous or {}),
                release=True,
            )
        trace.finish(
            "cancelled" if isinstance(error, asyncio.CancelledError) else "failed",
            error=error,
        )
        raise
