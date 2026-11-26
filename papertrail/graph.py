"""用 LangGraph 组织持续科研会话，节点之间保存可恢复的执行状态。"""

from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, AsyncIterator, Awaitable, Callable, TypedDict, cast

from jsonschema import ValidationError as SchemaError
from langchain_core.messages import (
    AIMessage,
    SystemMessage,
    ToolMessage,
    messages_from_dict,
    messages_to_dict,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from pydantic import ValidationError
from typing_extensions import NotRequired

from papertrail.budgets import default_limits, pause_for_budget
from papertrail.config import Settings
from papertrail.context import ContextCapacityError, build_context
from papertrail.mcp_client import ToolClient
from papertrail.model import invoke_model
from papertrail.responses import Response, render_response
from papertrail.sessions import SessionStore
from papertrail.tools import SEARCH_TOOLS, ToolExecutor
from papertrail.tracing import RunTrace


class ResearchState(TypedDict):
    """仅包含可序列化业务数据；模型、连接和回调通过 Runtime 注入。"""

    scope: dict[str, Any]
    scope_id: str
    messages: list[dict[str, Any]]
    evidence: dict[str, Any]
    notes: dict[str, Any]
    question: str
    turn_id: str
    model_rounds: int
    search_calls: int
    tool_calls: int
    token_usage: dict[str, int]
    status: str
    result: dict[str, Any]
    response_preference: str
    partial_response: NotRequired[dict[str, Any] | None]
    limits: NotRequired[dict[str, int]]
    budget_baseline: NotRequired[int]
    context_metrics: NotRequired[dict[str, Any]]
    answer_draft: NotRequired[dict[str, Any] | None]
    verification: NotRequired[dict[str, Any] | None]


def pending_calls(state: dict[str, Any]) -> list[dict[str, Any]]:
    """返回最近一条模型消息中尚无对应工具观察的请求。"""
    messages = messages_from_dict(state["messages"])
    last_index = next(
        (
            i
            for i in range(len(messages) - 1, -1, -1)
            if isinstance(messages[i], AIMessage)
        ),
        -1,
    )
    if last_index < 0:
        return []
    answered = {
        message.tool_call_id
        for message in messages[last_index + 1 :]
        if isinstance(message, ToolMessage)
    }
    return [
        call for call in messages[last_index].tool_calls if call["id"] not in answered
    ]


@dataclass
class ResearchContext:
    """本次执行的非持久资源，禁止放入图检查点。"""

    settings: Settings
    runnable: Any
    executor: ToolExecutor
    inventory: list[dict[str, Any]]
    store: SessionStore
    session_id: str
    trace: RunTrace
    on_event: Callable[[dict[str, Any]], Awaitable[None]] | None = None

    def commit(self, state: ResearchState) -> None:
        """提交业务观察；LangGraph 在节点返回后提交自身检查点。"""
        self.store.save(self.session_id, self.trace.data["run_id"], state)
        self.trace.data["last_state"] = state
        self.trace.save()

    async def emit(self, activity: str, node: str = "model", **payload: Any) -> None:
        """向 CLI 和桌面共用通道发送公开进度。"""
        value = self.trace.clean({"node": node, "activity": activity, **payload})
        self.trace.record("progress", **value)
        if self.on_event:
            await self.on_event(value)

    @asynccontextmanager
    async def step(
        self, name: str, state: ResearchState
    ) -> AsyncIterator[ResearchState]:
        """隔离节点写入并记录真实节点执行区间。"""
        working = deepcopy(state)
        span = self.trace.begin("node", node=name)
        try:
            yield working
            self.commit(working)
        except BaseException as error:
            self.trace.end("node", span, node=name, status="error", error=str(error))
            raise
        else:
            self.trace.end("node", span, node=name, status="ok")


def dispatch(state: ResearchState, runtime: Runtime[ResearchContext]) -> dict[str, Any]:
    """记录当前控制状态，条件边选择下一步能力。"""
    runtime.context.trace.record(
        "graph.dispatch",
        status=state["status"],
        pending_tools=len(pending_calls(state)),
        model_rounds=state["model_rounds"],
        tool_calls=state["tool_calls"],
    )
    return {}


async def model_node(
    state: ResearchState, runtime: Runtime[ResearchContext]
) -> ResearchState:
    """用 LangChain 模型接口请求下一条消息或工具提议。"""
    context = runtime.context
    async with context.step("model", state) as working:
        try:
            packed, metrics = build_context(
                working,
                context.settings,
                context.inventory,
                context.trace.data.get("tool_schemas", []),
                context.store.context_history(
                    context.session_id, 12, working["scope_id"]
                ),
            )
        except ContextCapacityError as error:
            working["context_metrics"] = error.metrics
            pause_for_budget(working, "context", error.metrics)
            return working
        working["context_metrics"] = metrics
        context.trace.record("context.built", **metrics)
        await context.emit("context_built", **metrics)
        request_id = uuid.uuid4().hex
        expected = (
            metrics["estimated_input_tokens"] + context.settings.max_output_tokens
        )
        blocked = context.store.reserve_request(
            context.session_id,
            context.trace.data["run_id"],
            working,
            request_id,
            expected,
        )
        if blocked:
            pause_for_budget(working, blocked["resource"], blocked)
            context.trace.record("budget.paused", **blocked)
            return working
        working["model_rounds"] += 1
        context.commit(working)
        try:
            response = await invoke_model(
                context.runnable, packed, context.settings, context.trace, context.emit
            )
        except BaseException:
            context.store.settle_request(request_id, None)
            raise
        context.store.settle_request(request_id, response.usage_metadata)
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            working["token_usage"][key] = working["token_usage"].get(key, 0) + (
                response.usage_metadata or {}
            ).get(key, 0)
        context.commit(working)
        if response.response_metadata.get("finish_reason") == "length":
            working["partial_response"] = response.model_dump(mode="json")
            reason = (
                "模型回复被截断，可能达到输出或上下文上限；"
                "当前内容尚未完成，截断的工具提议未执行。"
            )
            fragment = response.content if isinstance(response.content, str) else ""
            if not fragment:
                fragment = next(
                    (
                        call["args"].get("message", "")
                        for call in response.tool_calls
                        if call["name"] == "respond"
                        and isinstance(call["args"].get("message"), str)
                    ),
                    "",
                )
            working["status"] = "paused"
            working["result"] = {
                "kind": "incomplete",
                "status": "partial",
                "message": reason,
                "claims": [],
                "references": [],
                "limitations": [reason],
                "partial_text": fragment,
                "markdown": reason
                + "\n\n原始片段已保存。调整输出要求或思考开关后可用 /resume 重新请求。"
                + ("\n\n### 未完成片段（尚未核验）\n\n" + fragment if fragment else ""),
            }
            context.trace.record(
                "control.decision", reason="output_truncated", target="user"
            )
            return working
        if "partial_response" in working:
            working["partial_response"] = None
        messages = messages_from_dict(working["messages"])
        messages.append(response)
        working["messages"] = messages_to_dict(messages)
        if not response.tool_calls:
            if not isinstance(response.content, str) or not response.content.strip():
                raise ValueError("模型返回空消息且没有工具请求。")
            if (working.get("verification") or {}).get("status") == "needs_revision":
                messages.append(
                    SystemMessage(
                        content=(
                            "当前完整草稿仍待修订。可继续调用工具；"
                            "结束时请重新用 respond 提交完整答案供 verify 校验。"
                            "若证据不足，可明确说明不确定性，"
                            "但不要用普通文本跳过草稿提交。"
                        )
                    )
                )
                working["messages"] = messages_to_dict(messages)
                context.trace.record("answer.resubmission_required")
                return working
            working["result"] = render_response(
                Response(message=response.content),
                working["evidence"],
                working["scope"]["paper_ids"],
            )
            working["status"] = "ready"
            context.trace.record(
                "control.decision", reason="assistant_reply", target="user"
            )
    return working


async def tools_node(
    state: ResearchState, runtime: Runtime[ResearchContext]
) -> ResearchState:
    """一次处理一个工具请求，每个完成结果均成为独立图步骤。"""
    context = runtime.context
    async with context.step("tools", state) as working:
        call = pending_calls(working)[0]
        name, arguments = call["name"], call["args"]
        if working["status"] != "running" or (
            working["tool_calls"]
            >= working.get("limits", default_limits(context.settings))["tools"]
        ):
            payload = {"error": "本轮已结束或工具预算已用尽，本请求未执行。"}
            context.trace.record(
                "tool.decision",
                name=name,
                tool_call_id=call["id"],
                status="rejected",
                reason=payload["error"],
            )
        else:
            working["tool_calls"] += 1
            context.commit(working)
            span = context.trace.begin(
                "tool", name=name, tool_call_id=call["id"], proposed_arguments=arguments
            )
            await context.emit(
                "tool_started", node="tools", tool=name, arguments=arguments
            )
            try:
                payload, effective = await context.executor.execute(
                    name, arguments, working
                )
                if name == "respond":
                    working["answer_draft"]["tool_call_id"] = call["id"]
                context.trace.end(
                    "tool", span, status="ok", arguments=effective, response=payload
                )
                await context.emit(
                    "tool_finished",
                    node="tools",
                    tool=name,
                    evidence_count=len(working["evidence"]),
                    observation=json.dumps(payload, ensure_ascii=False)[:1000],
                )
            except (ValueError, ValidationError, SchemaError) as error:
                payload = {"error": str(error)}
                context.trace.end("tool", span, status="rejected", error=str(error))
                await context.emit(
                    "tool_rejected", node="tools", tool=name, reason=str(error)
                )
            except BaseException as error:
                context.trace.end(
                    "tool",
                    span,
                    status="error",
                    error_type=type(error).__name__,
                    error=str(error),
                )
                raise
        if name == "respond" and working.get("answer_draft"):
            # 对应 ToolMessage 由 verify 写入，保证一个提议只有一个最终回执。
            return working
        messages = messages_from_dict(working["messages"])
        messages.append(
            ToolMessage(
                name=name,
                tool_call_id=call["id"],
                content=json.dumps(payload, ensure_ascii=False),
            )
        )
        working["messages"] = messages_to_dict(messages)
    return working


async def verify_node(
    state: ResearchState, runtime: Runtime[ResearchContext]
) -> ResearchState:
    """校验完整草稿；不通过时反馈具体问题，交回模型重新决定研究动作。"""
    context = runtime.context
    async with context.step("verify", state) as working:
        staged = working["answer_draft"]
        assert staged is not None
        await context.emit(
            "answer_verification_started",
            node="verify",
            message="正在校验回答草稿与引用。",
        )
        result = context.executor.verify_response(staged["arguments"], working)
        valid = result["valid"]
        feedback = {
            "status": "delivered" if valid else "needs_revision",
            "validation_errors": result["validation_errors"],
            "validation_details": result["validation_details"],
        }
        if not valid:
            feedback["message"] = (
                "完整草稿未交付，正文未被删除。请按具体引用问题补查证据、修正摘录或调整措辞，"
                "保留其余必要内容，再用 respond 提交完整答案。"
                "不要将未核实事实移到 message 绕过校验。"
            )
        working["verification"] = {
            **feedback,
            "draft": staged["arguments"],
            "tool_call_id": staged["tool_call_id"],
        }
        working["answer_draft"] = None
        working["result"] = result if valid else {}
        working["status"] = "ready" if valid else "running"
        messages = messages_from_dict(working["messages"])
        messages.append(
            ToolMessage(
                name="respond",
                tool_call_id=staged["tool_call_id"],
                content=json.dumps(feedback, ensure_ascii=False),
            )
        )
        working["messages"] = messages_to_dict(messages)
        # respond 是完整答案的提交边界。后续同批次提议由模型看到校验结果后重新决定。
        for call in pending_calls(working):
            messages.append(
                ToolMessage(
                    name=call["name"],
                    tool_call_id=call["id"],
                    content=json.dumps(
                        {
                            "error": "回答提交后的同批次请求未执行，"
                            "请根据校验回执重新决定。"
                        },
                        ensure_ascii=False,
                    ),
                )
            )
        working["messages"] = messages_to_dict(messages)
        context.trace.record("answer.verified", **working["verification"])
        await context.emit(
            "answer_verification_passed" if valid else "answer_verification_failed",
            node="verify",
            errors=result["validation_errors"],
            message="引用校验通过，交付完整回答。"
            if valid
            else (
                f"引用校验未通过（{len(result['validation_errors'])} 项），"
                "返回模型修订。"
            ),
        )
    return working


async def pause_node(
    state: ResearchState, runtime: Runtime[ResearchContext]
) -> ResearchState:
    """预算耗尽时保存已有研究内容，将控制权交回用户。"""
    context = runtime.context
    async with context.step("pause", state) as working:
        limits = working.get("limits", default_limits(context.settings))
        pending = pending_calls(working)
        resource = "models"
        if working["tool_calls"] >= limits["tools"]:
            resource = "tools"
        elif (
            pending
            and pending[0]["name"] in SEARCH_TOOLS
            and working["search_calls"] >= limits["searches"]
        ):
            resource = "searches"
        pause_for_budget(working, resource)
        context.trace.record("control.decision", reason=resource, target="user")
    return working


def build_research_graph(
    settings: Settings, checkpointer: BaseCheckpointSaver | None = None
) -> CompiledStateGraph:
    """注册实际执行节点与条件边，支持标准 LangGraph 检查点和可视化。

    Returns
    -------
    CompiledStateGraph
        dispatch 调度研究动作；verify 失败后通过条件边回到 model。
    """

    def route(state: ResearchState) -> str:
        limits = state.get("limits", default_limits(settings))
        if state["status"] in {"paused", "failed"}:
            return END
        if state.get("answer_draft"):
            return "verify"
        pending = pending_calls(state)
        if pending:
            if state["status"] == "running" and (
                state["tool_calls"] >= limits["tools"]
                or (
                    pending[0]["name"] in SEARCH_TOOLS
                    and state["search_calls"] >= limits["searches"]
                )
            ):
                return "pause"
            return "tools"
        if state["status"] != "running":
            return END
        if state["tool_calls"] >= limits["tools"] or (
            state["model_rounds"] >= limits["models"]
        ):
            return "pause"
        return "model"

    def after_verification(state: ResearchState) -> str:
        target = route(state)
        return "research" if target == "model" else target

    builder = StateGraph(ResearchState, context_schema=ResearchContext)
    builder.add_node("dispatch", dispatch)
    builder.add_node("model", model_node)
    builder.add_node("tools", tools_node)
    builder.add_node("verify", verify_node)
    builder.add_node("pause", pause_node)
    builder.add_edge(START, "dispatch")
    builder.add_conditional_edges(
        "dispatch",
        route,
        {key: key for key in ("model", "tools", "verify", "pause", END)},
    )
    builder.add_edge("model", "dispatch")
    builder.add_edge("tools", "dispatch")
    builder.add_conditional_edges(
        "verify",
        after_verification,
        {"research": "model", "pause": "pause", END: END},
    )
    builder.add_edge("pause", END)
    return builder.compile(checkpointer=checkpointer, name="PaperTrailResearch")


async def run_graph(
    settings: Settings,
    state: dict[str, Any],
    model: Any,
    client: ToolClient,
    tools: list[StructuredTool],
    inventory: list[dict[str, Any]],
    store: SessionStore,
    session_id: str,
    trace: RunTrace,
    on_event: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """运行持久状态图；恢复时对齐已提交业务观察后从检查点继续。"""
    context = ResearchContext(
        settings,
        model.bind_tools(tools),
        ToolExecutor(settings, client, tools, store, session_id),
        inventory,
        store,
        session_id,
        trace,
        on_event,
    )
    checkpoint_thread = session_id + ":" + state["turn_id"]
    config: RunnableConfig = {
        "configurable": {"thread_id": checkpoint_thread},
        "recursion_limit": max(
            1000,
            4
            * (
                state.get("limits", default_limits(settings))["tools"]
                + state.get("limits", default_limits(settings))["models"]
            ),
        ),
        "tags": ["papertrail", "research"],
    }
    async with AsyncSqliteSaver.from_conn_string(
        str(settings.data_dir / "graph_checkpoints.sqlite3")
    ) as saver:
        graph = build_research_graph(settings, saver)
        trace.data["graph"] = {
            "framework": "langgraph",
            "name": "PaperTrailResearch",
            "checkpoint_thread_id": checkpoint_thread,
            "durability": "sync",
            "definition": graph.get_graph().to_json(),
            "mermaid": graph.get_graph().draw_mermaid(),
        }
        initial: ResearchState | None = cast(ResearchState, state)
        if resume:
            snapshot = await graph.aget_state(config)
            if snapshot.values:
                await graph.aupdate_state(config, state, as_node="dispatch")
                initial = None
                trace.record(
                    "graph.resumed",
                    previous_next=list(snapshot.next),
                    checkpoint_thread_id=checkpoint_thread,
                    reconciled_from="committed_session_observations",
                )
        result = await graph.ainvoke(
            initial, config, context=context, durability="sync"
        )
        snapshot = await graph.aget_state(config)
        trace.data["graph"]["checkpoint_id"] = snapshot.config["configurable"].get(
            "checkpoint_id"
        )
        return dict(result)
