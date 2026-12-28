"""用 LangGraph 组织持续科研会话，节点之间保存可恢复的执行状态。"""

from __future__ import annotations

import asyncio
import base64
import json
import uuid
from collections import Counter
from contextlib import ExitStack, asynccontextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable, TypedDict, cast

from jsonschema import ValidationError as SchemaError
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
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
from papertrail.errors import ToolExecutionError
from papertrail.local_receipts import check_local_receipt, local_replay
from papertrail.mcp_client import ToolClient
from papertrail.model import invoke_model
from papertrail.project_visibility import (
    active_scope,
    check_dependencies,
    check_turn_access,
    hold_dispatch_access,
    independent_inputs,
    independent_request,
    note_dependencies,
    profile_request,
    visible_messages,
    visible_notes,
)
from papertrail.request_scope import InputScope
from papertrail.research_plan import record_receipt, request_key
from papertrail.responses import Response, render_response
from papertrail.search_limits import search_limit_errors
from papertrail.sessions import SessionStore
from papertrail.tools import SEARCH_TOOLS, ToolExecutor, capture_evidence
from papertrail.tracing import RunTrace
from papertrail.web_receipts import checked_snapshot


class ResearchState(TypedDict):
    """仅包含可序列化业务数据；模型、连接和回调通过 Runtime 注入。"""

    scope: dict[str, Any]
    scope_id: str
    input_scope: NotRequired[str]
    auto_papers: NotRequired[bool]
    plan: NotRequired[dict[str, dict[str, Any]]]
    messages: list[dict[str, Any]]
    evidence: dict[str, Any]
    notes: dict[str, Any]
    note_sources: NotRequired[list[str] | None]
    pending_note_sources: NotRequired[list[str]]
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
    execution_guard: NotRequired[dict[str, Any]]
    context_views: NotRequired[dict[str, str]]
    context_pins: NotRequired[list[str]]
    context_events_pending: NotRequired[list[dict[str, Any]]]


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
    _receipts: list[dict[str, Any]] = field(default_factory=list, init=False)

    def commit(self, state: ResearchState) -> None:
        """提交业务观察；LangGraph 在节点返回后提交自身检查点。"""
        self.store.save(self.session_id, self.trace.data["run_id"], state)
        self.trace.data["last_state"] = state
        self.trace.save()

    def begin_dispatch(
        self,
        state: ResearchState,
        *,
        model_sources: list[str] | None = None,
        search: bool = False,
    ) -> None:
        """同步核验授权，再持久化一次派发。此后不得再等待进度回调。

        Notes
        -----
        计数先写入独立的顶层副本。写入失败时，并行兄弟任务不能看到虚增；
        完整轨迹快照留到节点提交，避免已记账却因快照写入失败而没有派发。
        """

        def check_access() -> None:
            """取得会话写锁后才申请来源锁，等待会话时仍能撤权。"""
            guards.enter_context(
                hold_dispatch_access(
                    self.settings.data_dir, self.session_id, state, model_sources
                )
            )

        model = model_sources is not None
        counted = state.copy()
        counted["model_rounds"] += int(model)
        counted["tool_calls"] += int(not model)
        counted["search_calls"] += int(search)
        # 会话派发计数提交为本地派发点。提交后即释放来源锁，不跨模型或工具调用。
        with ExitStack() as guards:
            self.store.save(
                self.session_id,
                self.trace.data["run_id"],
                counted,
                dispatch_check=check_access,
            )
        state.update(counted)
        self.trace.data["last_state"] = state

    async def emit(self, activity: str, node: str = "model", **payload: Any) -> None:
        """向 CLI 和桌面共用通道发送公开进度。"""
        value = self.trace.clean({"node": node, "activity": activity, **payload})
        # 完成通知可能被取消或抛错，必须等节点保存整批回执后才向外发布。
        if activity in {
            "model_finished",
            "model_truncated",
            "tool_finished",
            "tool_failed",
            "tool_rejected",
        }:
            self._receipts.append(value)
            return
        await self._publish(value)

    async def _publish(self, value: dict[str, Any]) -> None:
        """将进度按原顺序写入轨迹并通知调用方。"""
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
            if working.get("result"):
                check_turn_access(self.settings.data_dir, self.session_id, working)
            self.commit(working)
            for value in self._receipts:
                await self._publish(value)
        except BaseException as error:
            self.trace.end("node", span, node=name, status="error", error=str(error))
            raise
        else:
            self.trace.end("node", span, node=name, status="ok")
        finally:
            self._receipts.clear()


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


def visual_context(state: ResearchState, settings: Settings) -> list[HumanMessage]:
    """从本轮页面工具回执重新载入图片，不将 base64 写入会话状态。"""
    messages = messages_from_dict(state["messages"])
    start = next(
        (
            i
            for i in range(len(messages) - 1, -1, -1)
            if isinstance(messages[i], HumanMessage)
        ),
        -1,
    )
    blocks: list[dict[str, Any]] = []
    seen: set[str] = set()
    for message in messages[start + 1 :]:
        if not isinstance(message, ToolMessage) or message.name not in {
            "view_pdf_page",
            "read_figure",
            "read_evidence",
        }:
            continue
        try:
            payload = json.loads(str(message.content))
            passage = payload.get("passage", {})
            filename = passage.get("image_file", "")
            if passage.get("evidence_level") != "page_image" or not filename:
                continue
            if passage["chunk_id"] in seen:
                continue
            seen.add(passage["chunk_id"])
            root = (settings.data_dir / "page_images").resolve()
            image_path = (root / filename).resolve()
            if image_path.parent != root or not image_path.is_file():
                raise ValueError("页面图像缓存不可用，请重新查看 PDF 页面。")
            encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
            blocks.extend(
                [
                    {
                        "type": "text",
                        "text": (
                            f"PDF 页面图像：{passage['chunk_id']}，"
                            f"第 {passage['page']} 页。"
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{encoded}"},
                    },
                ]
            )
        except (json.JSONDecodeError, TypeError):
            continue
    return [HumanMessage(content=blocks)] if blocks else []


def _turn_metadata(state: ResearchState) -> dict[str, Any]:
    """整轮的本地授权标识随发起消息归档，覆盖工具、中断及截断回答。"""
    current = next(m for m in reversed(state["messages"]) if m["type"] == "human")
    return current["data"].setdefault("response_metadata", {})


def _turn_materials(state: ResearchState) -> tuple[dict[str, Any], dict[str, str]]:
    """按本轮已完成的请求和回执重建证据及网页快照。

    Returns
    -------
    tuple of dict, dict
        可回读的片段和快照编号对应的网址。只有不带旧编号的打开操作
        可以引入快照。后续分页必须与先前成功打开的同一个网址匹配。
    """
    result: dict[str, Any] = {}
    snapshots: dict[str, str] = {}
    calls: dict[str, dict[str, Any]] = {}
    messages = state["messages"]
    start = next(
        (i for i in reversed(range(len(messages))) if messages[i]["type"] == "human"),
        len(messages),
    )
    current = messages[start:]
    receipts = Counter(
        m["data"].get("tool_call_id") for m in current if m["type"] == "tool"
    )
    ids = Counter(
        call.get("id")
        for m in current
        if m["type"] == "ai"
        for call in m["data"].get("tool_calls", [])
    )
    for message in current:
        data = message["data"]
        if message["type"] == "ai":
            calls = {
                call["id"]: call
                for call in data.get("tool_calls", [])
                if call.get("id") and ids[call["id"]] == receipts[call["id"]] == 1
            }
            continue
        if message["type"] != "tool":
            continue
        call = calls.pop(data.get("tool_call_id", ""), None)
        name = data.get("name")
        if not call or call.get("name") != name or data.get("status") != "success":
            continue
        if name not in {
            *SEARCH_TOOLS,
            "read_paper",
            "read_passage",
            "read_neighbors",
            "read_full_papers",
            "read_figure",
            "view_pdf_page",
            "open_webpage",
            "get_metadata",
        }:
            continue
        try:
            payload = json.loads(data.get("content"))
        except (ValueError, TypeError, RecursionError):
            continue
        if (
            not isinstance(payload, dict)
            or "error" in payload
            or payload.get("isError")
        ):
            continue
        try:
            if name == "open_webpage":
                args = call["args"]
                key = checked_snapshot(args, payload)
                if (
                    args.get("snapshot_id") is not None
                    and snapshots.get(key) != args["url"]
                ):
                    continue
                snapshots[key] = args["url"]
                passage = payload["passage"]
                result[passage["chunk_id"]] = passage
                continue
            check_local_receipt(
                name, call["args"], payload, state["scope"]["paper_ids"]
            )
            acquired = capture_evidence({}, payload, state["scope"]["paper_ids"])
        except (AttributeError, KeyError, ValueError, TypeError):
            continue
        result.update(
            (key, passage)
            for key, passage in acquired.items()
            if isinstance(key, str)
            and passage.get("evidence_level") != "webpage"
            and isinstance(passage.get("text"), str)
            and passage.get("paper_id")
        )
    return result, snapshots


def _fresh_evidence(state: ResearchState, access: InputScope) -> dict[str, Any]:
    """仅从本轮实际工具回执重建证据，防止校验器回退到会话旧摘录。"""
    if access is InputScope.NORMAL:
        return state["evidence"]
    if access is InputScope.MESSAGE_ONLY:
        return {}
    return _turn_materials(state)[0]


def _restricted_read(
    state: ResearchState, name: str, arguments: dict[str, Any]
) -> ResearchState:
    """限于当轮回执；读取证据时只交给执行器已命中的非空片段。"""
    if name == "manage_plan":
        raise ValueError("本轮独立提问未启用计划。")
    if name == "read_evidence":
        key = arguments.get("chunk_id")
        if not isinstance(key, str) or not (
            passage := _turn_materials(state)[0].get(key)
        ):
            raise ValueError("本轮未取得该证据，请先读取原文。")
        return {**state, "evidence": {key: passage}}
    if name == "find_in_webpage" or (
        name == "open_webpage" and arguments.get("snapshot_id") is not None
    ):
        key = arguments.get("snapshot_id")
        snapshots = _turn_materials(state)[1]
        if (
            not isinstance(key, str)
            or key not in snapshots
            or (name == "open_webpage" and snapshots[key] != arguments.get("url"))
        ):
            raise ValueError(
                "本轮尚未取得匹配的网页快照。请用原网址调用 open_webpage，"
                "不传 snapshot_id，再用本轮返回的编号查找或分页。"
            )
    return state


async def model_node(
    state: ResearchState, runtime: Runtime[ResearchContext]
) -> ResearchState:
    """用 LangChain 模型接口请求下一条消息或工具提议。"""
    context = runtime.context
    async with context.step("model", state) as working:
        try:
            access = active_scope(working)
            restricted = access is not InputScope.NORMAL
            message_only = access is InputScope.MESSAGE_ONLY
            profile, profile_sources = (
                ({}, [])
                if restricted
                else profile_request(context.settings.data_dir, context.session_id)
            )
            source_messages = working["messages"]
            if restricted:
                source_messages, _ = independent_inputs(
                    source_messages, [], current_only=True
                )
                source_messages = local_replay(
                    source_messages,
                    [] if message_only else working["scope"]["paper_ids"],
                )
            model_messages = visible_messages(
                context.settings.data_dir / "projects.sqlite3",
                context.session_id,
                source_messages,
            )
            history = (
                []
                if restricted
                else context.store.context_history(
                    context.session_id, 12, working["scope_id"]
                )
            )
            if restricted:
                notes = {}
            elif independent_request(model_messages):
                model_messages, history = independent_inputs(model_messages, history)
                notes = {}
            else:
                notes = visible_notes(
                    context.settings.data_dir / "projects.sqlite3",
                    context.session_id,
                    working,
                )
            view = {**working, "messages": model_messages, "notes": notes}
            if restricted:
                view.update(
                    evidence=_fresh_evidence(working, access),
                    context_views={},
                    context_pins=[],
                )
            if message_only:
                view["scope"] = {"paper_ids": [], "source_mode": "message_only"}
            packed, metrics = build_context(
                view,
                context.settings,
                [] if message_only else context.inventory,
                context.trace.data.get("tool_schemas", []),
                history,
                profile=profile,
            )
        except ContextCapacityError as error:
            working["context_metrics"] = error.metrics
            pause_for_budget(working, "context", error.metrics)
            return working
        images = [] if message_only else visual_context(view, context.settings)
        packed.extend(images)
        if images:
            metrics["visual_images"] = sum(
                block.get("type") == "image_url" for block in images[0].content
            )
            metrics["estimated_input_tokens"] += metrics["visual_images"] * 1024
            if metrics["estimated_input_tokens"] > metrics["input_token_limit"]:
                working["context_metrics"] = metrics
                pause_for_budget(working, "context", metrics)
                return working
        working["context_metrics"] = metrics
        context.trace.record("context.built", **metrics)
        await context.emit("context_built", **metrics)
        # 回答可能完全改写历史。以请求可见的来源为上界，不靠输出文字猜依赖。
        inherited = (working.get("note_sources") or []) if notes else []
        sources = note_dependencies(
            model_messages, history, inherited + profile_sources
        )
        check_dependencies(context.settings.data_dir, context.session_id, sources)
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
        dispatched = False
        settled = False

        def before_dispatch() -> None:
            """复核打包时读到的历史和资料，首轮派发前它们还未写入消息。"""
            nonlocal dispatched
            context.begin_dispatch(working, model_sources=sources)
            dispatched = True

        def record_usage(usage: dict[str, Any]) -> None:
            """先结算完整模型用量，即使后续工具参数损坏也不丢失回执。"""
            nonlocal settled
            context.store.settle_request(request_id, usage)
            settled = True
            for key in ("input_tokens", "output_tokens", "total_tokens"):
                working["token_usage"][key] = working["token_usage"].get(
                    key, 0
                ) + usage.get(key, 0)

        try:
            response = await invoke_model(
                context.runnable,
                packed,
                context.settings,
                context.trace,
                context.emit,
                before_dispatch=before_dispatch,
                on_usage=record_usage,
            )
        except BaseException:
            if settled:
                context.commit(working)
            elif dispatched:
                context.store.settle_request(request_id, None)
            else:
                context.store.release_unsent(request_id)
            raise
        if not settled:
            context.store.settle_request(request_id, None)
        # 请求失败没有可复用的派生内容。恢复时应按最新授权重新构造输入。
        if sources:
            _turn_metadata(working)["note_sources"] = sources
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
        if sources:
            response = response.model_copy(
                update={
                    "response_metadata": {
                        **response.response_metadata,
                        "note_sources": sources,
                    }
                }
            )
        if any(c["name"] == "update_research_notes" for c in response.tool_calls):
            working["pending_note_sources"] = sources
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
            problems = search_limit_errors(
                {"message": response.content}, working.get("plan", {})
            )
            if problems:
                messages.append(SystemMessage(content=problems[0]["message"]))
                working["messages"] = messages_to_dict(messages)
                context.trace.record("answer.search_inference_rejected")
                return working
            working["result"] = render_response(
                Response(message=response.content),
                view["evidence"],
                [] if message_only else working["scope"]["paper_ids"],
            )
            working["status"] = "ready"
            context.trace.record(
                "control.decision", reason="assistant_reply", target="user"
            )
    return working


def _skip_after_remote_failure(context: ResearchContext, state: ResearchState) -> None:
    """只为尚未启动的提议补齐回执，保留同批已完成的观察。"""
    for call in pending_calls(state):
        state["messages"].extend(
            messages_to_dict(
                [
                    ToolMessage(
                        name=call["name"],
                        tool_call_id=call["id"],
                        content=json.dumps(
                            {
                                "error": "同批远端工具失败，本请求未执行。请调整方案。",
                                "executed": False,
                            },
                            ensure_ascii=False,
                        ),
                    )
                ]
            )
        )
        context.trace.record(
            "tool.skipped",
            name=call["name"],
            tool_call_id=call["id"],
            reason="remote_error_replan",
        )


def _fingerprint(call: dict[str, Any]) -> str:
    """生成与调用 ID 无关的参数指纹。"""
    return request_key(call["name"], call["args"])


def _link_read(
    state: ResearchState,
    call: dict[str, Any],
    payload: dict[str, Any],
    effective: dict[str, Any],
) -> None:
    """仅在读取成功后关联实际返回且符合范围的片段。"""
    if "plan_task" in call["args"] and "error" not in payload:
        acquired = capture_evidence({}, payload, state["scope"]["paper_ids"])
        record_receipt(state, call, acquired, effective, payload)


def _read_batch(
    context: ResearchContext, state: ResearchState, pending: list[dict[str, Any]]
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """选择连续、互不重复的本地只读请求，遇写入、依赖或预算边界即停止。"""
    if state["status"] != "running" or len(pending) < 2:
        return []
    limits = state.get("limits", default_limits(context.settings))
    width = min(
        context.settings.max_parallel_reads, limits["tools"] - state["tool_calls"]
    )
    guard = state.get("execution_guard", {})
    if width < 2 or guard.get("consecutive_rejections"):
        return []
    seen = {guard.get("last_call")}
    searches = state["search_calls"]
    batch = []
    for call in pending[:width]:
        name = call["name"]
        if name == "search_passages":
            mode = call["args"].get("mode", "auto")
            if mode != "keyword" and not (
                mode == "auto" and not context.settings.embedding_enabled
            ):
                break
        elif name not in {
            "read_passage",
            "read_neighbors",
            "get_paper",
            "read_paper",
            "find_in_paper",
            "list_figures",
            "list_papers",
        }:
            break
        searches += int(name in SEARCH_TOOLS)
        fingerprint = _fingerprint(call)
        if fingerprint in seen or searches > limits["searches"]:
            break
        try:
            args = context.executor.prepare(name, call["args"], state)
        except (ValueError, SchemaError, ValidationError):
            break
        seen.add(fingerprint)
        batch.append((call, args))
    return batch if len(batch) > 1 else []


async def _parallel_reads(
    context: ResearchContext,
    state: ResearchState,
    batch: list[tuple[dict[str, Any], dict[str, Any]]],
) -> None:
    """按预检额度并发读取，逐项复核后记账，按提议顺序提交成功回执。"""
    await context.emit("parallel_reads", node="tools", count=len(batch))
    for call, _ in batch:
        await context.emit(
            "tool_started", node="tools", tool=call["name"], arguments=call["args"]
        )

    dispatched: set[int] = set()

    async def invoke(
        index: int, call: dict[str, Any], args: dict[str, Any]
    ) -> dict[str, Any]:
        name = call["name"]
        span = context.trace.begin(
            "tool",
            name=name,
            tool_call_id=call["id"],
            proposed_arguments=call["args"],
            parallel=True,
        )
        try:
            context.begin_dispatch(state, search=name in SEARCH_TOOLS)
            dispatched.add(index)
            observation = await context.executor.available[name].ainvoke(args)
            check_local_receipt(name, args, observation, state["scope"]["paper_ids"])
        except BaseException as error:
            context.trace.end(
                "tool",
                span,
                status="error",
                error_type=type(error).__name__,
                error=str(error),
            )
            raise
        context.trace.end(
            "tool", span, status="ok", arguments=args, response=observation
        )
        return observation

    tasks = [asyncio.create_task(invoke(i, *item)) for i, item in enumerate(batch)]
    failure: BaseException | None = None
    try:
        results = await asyncio.gather(*tasks, return_exceptions=True)
    except asyncio.CancelledError as error:
        failure = error
        for task in tasks:
            task.cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)

    guard = state.setdefault("execution_guard", {})
    remote_failed = False
    events = []
    for index, ((call, effective), result) in enumerate(zip(batch, results)):
        name = call["name"]
        if index not in dispatched and isinstance(result, BaseException):
            # 授权失败不得伪装成参数拒绝，否则模型会带着旧来源继续规划。
            failure = failure or result
            continue
        if isinstance(result, ToolExecutionError):
            remote_failed = True
            guard["tool_errors"] = guard.get("tool_errors", 0) + 1
            payload = {
                "error": str(result),
                "error_category": "remote_tool_error",
                "replan_required": True,
            }
            events.append(
                ("tool_failed", name, {"reason": str(result), "recoverable": True})
            )
        elif isinstance(result, (SchemaError, ValidationError, ValueError)):
            payload = {"error": str(result)}
            events.append(("tool_rejected", name, {"reason": str(result)}))
        elif isinstance(result, BaseException):
            failure = failure or result
            continue
        else:
            payload = result
            context.executor.accept_evidence(payload, state)
            _link_read(state, call, payload, effective)
            guard.update(last_call=_fingerprint(call), same_call_count=1)
            events.append(
                (
                    "tool_finished",
                    name,
                    {
                        "evidence_count": len(state["evidence"]),
                        "observation": json.dumps(payload, ensure_ascii=False)[:1000],
                    },
                )
            )
        guard["consecutive_rejections"] = (
            guard.get("consecutive_rejections", 0) + 1
            if events[-1][0] == "tool_rejected"
            else 0
        )
        state["messages"].extend(
            messages_to_dict(
                [
                    ToolMessage(
                        name=name,
                        tool_call_id=call["id"],
                        content=json.dumps(payload, ensure_ascii=False),
                    )
                ]
            )
        )
    if remote_failed and failure is None:
        _skip_after_remote_failure(context, state)
    _pause_rejected(context, state)
    if failure is not None:
        if dispatched:
            context.commit(state)
        raise failure
    for activity, name, details in events:
        await context.emit(activity, node="tools", tool=name, **details)


def _pause_rejected(context: ResearchContext, working: ResearchState) -> None:
    """连续五次提议被拒时暂停，保留已获取证据。"""
    if working.get("execution_guard", {}).get("consecutive_rejections", 0) >= 5:
        message = (
            "工具请求连续五次被拒绝，已暂停并保留证据。"
            "请调整目标后续问，或用 /resume 再次尝试。"
        )
        working["status"] = "paused"
        working["result"] = {
            "kind": "paused",
            "status": "discussion",
            "reason_code": "no_progress",
            "message": message,
            "markdown": message,
            "claims": [],
            "references": [],
            "limitations": [
                "仅检测完全相同的连续读取及连续参数错误，不判断语义近似循环。"
            ],
        }
        context.trace.record("control.decision", reason="no_progress", target="user")


async def tools_node(
    state: ResearchState, runtime: Runtime[ResearchContext]
) -> ResearchState:
    """连续独立的本地读取可并发，其他动作逐项提交。"""
    context = runtime.context
    async with context.step("tools", state) as working:
        check_turn_access(context.settings.data_dir, context.session_id, working)
        pending = pending_calls(working)
        access = active_scope(working)
        batch = (
            []
            if access is InputScope.MESSAGE_ONLY
            else _read_batch(context, working, pending)
        )
        if batch:
            await _parallel_reads(context, working, batch)
            return working
        call = pending[0]
        remote_failed = False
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
            await context.emit(
                "tool_started", node="tools", tool=name, arguments=arguments
            )
            context.begin_dispatch(working)
            span = context.trace.begin(
                "tool", name=name, tool_call_id=call["id"], proposed_arguments=arguments
            )
            try:
                guard = working.setdefault("execution_guard", {})
                if access is InputScope.MESSAGE_ONLY and name not in {
                    "ask_user",
                    "respond",
                }:
                    raise ValueError(
                        "本轮独立提问只允许使用本条消息，未执行资料或工具请求。"
                    )
                execution_state = (
                    _restricted_read(working, name, arguments)
                    if access is InputScope.NO_MEMORY
                    else working
                )
                if name in {
                    "recall_conversation",
                    "manage_context",
                    "read_research_notes",
                    "update_research_notes",
                } and (
                    access is not InputScope.NORMAL
                    or independent_request(working["messages"])
                ):
                    raise ValueError("本轮独立提问未启用历史和工作笔记。")
                fingerprint = _fingerprint(call)
                guarded = name in {
                    "read_passage",
                    "read_neighbors",
                    "read_paper",
                    "find_in_paper",
                    "search_passages",
                    "read_evidence",
                    "get_paper",
                }
                if (
                    guarded
                    and guard.get("last_call") == fingerprint
                    and guard.get("same_call_count", 0) >= 3
                ):
                    raise ValueError(
                        "重复调用未取得进展：相同读取已连续执行三次。"
                        "请改变查询/分页、使用已有证据回答或澄清目标。"
                    )
                payload, effective = await context.executor.execute(
                    name, arguments, execution_state
                )
                if access is InputScope.NO_MEMORY and name == "find_in_webpage":
                    key = arguments["snapshot_id"]
                    if (
                        not isinstance(payload, dict)
                        or payload.get("snapshot_id") != key
                        or payload.get("url") != _turn_materials(working)[1][key]
                        or "error" in payload
                        or payload.get("isError")
                    ):
                        raise ValueError("网页查找回执与本轮快照不匹配。")
                _link_read(working, call, payload, effective)
                guard["consecutive_rejections"] = 0
                guard["same_call_count"] = (
                    guard.get("same_call_count", 0) + 1
                    if guard.get("last_call") == fingerprint
                    else 1
                )
                guard["last_call"] = fingerprint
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
            except ToolExecutionError as error:
                remote_failed = True
                payload = {
                    "error": str(error),
                    "error_category": "remote_tool_error",
                    "replan_required": True,
                }
                guard["consecutive_rejections"] = 0
                guard["tool_errors"] = guard.get("tool_errors", 0) + 1
                context.trace.end(
                    "tool",
                    span,
                    status="error",
                    error_type=type(error).__name__,
                    error=str(error),
                )
                await context.emit(
                    "tool_failed",
                    node="tools",
                    tool=name,
                    reason=str(error),
                    recoverable=True,
                )
            except (ValueError, ValidationError, SchemaError) as error:
                payload = {"error": str(error)}
                guard["consecutive_rejections"] = (
                    guard.get("consecutive_rejections", 0) + 1
                )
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
                # 串行工具通过参数和额度检查后才消耗搜索次数。断连仍计入预算。
                if working["search_calls"] > state["search_calls"]:
                    context.commit(working)
                raise
        if name == "respond" and working.get("answer_draft"):
            # 对应 ToolMessage 由 verify 写入，保证一个提议只有一个最终回执。
            return working
        sources = []
        if name in {"read_research_notes", "update_research_notes"} and payload.get(
            "notes"
        ):
            sources = working.get("note_sources") or []
        elif name == "recall_conversation":
            sources = context.store.recalled_sources(
                context.session_id,
                working["scope_id"],
                [row["id"] for row in payload.get("turns", [])],
                by_turn=True,
            )
        elif name == "manage_context":
            targets = [row["id"] for row in payload.get("items", [])]
            if payload.get("id"):
                targets.append(payload["id"])
            sources = context.store.recalled_sources(
                context.session_id,
                working["scope_id"],
                targets,
                by_turn=False,
            )
        messages = messages_from_dict(working["messages"])
        messages.append(
            ToolMessage(
                name=name,
                tool_call_id=call["id"],
                content=json.dumps(payload, ensure_ascii=False),
                response_metadata={"note_sources": sources} if sources else {},
            )
        )
        working["messages"] = messages_to_dict(messages)
        if remote_failed:
            _skip_after_remote_failure(context, working)
        _pause_rejected(context, working)
    return working


async def verify_node(
    state: ResearchState, runtime: Runtime[ResearchContext]
) -> ResearchState:
    """校验完整草稿；不通过时反馈具体问题，交回模型重新决定研究动作。"""
    context = runtime.context
    async with context.step("verify", state) as working:
        check_turn_access(context.settings.data_dir, context.session_id, working)
        staged = working["answer_draft"]
        assert staged is not None
        await context.emit(
            "answer_verification_started",
            node="verify",
            message="正在校验回答草稿与引用。",
        )
        access = active_scope(working)
        if access is not InputScope.NORMAL:
            # 不允许用猜中的历史编号触发 verify_response 的档案回退读取。
            result = render_response(
                Response.model_validate(staged["arguments"]),
                _fresh_evidence(working, access),
                []
                if access is InputScope.MESSAGE_ONLY
                else working["scope"]["paper_ids"],
            )
        else:
            result = context.executor.verify_response(staged["arguments"], working)
        check_turn_access(context.settings.data_dir, context.session_id, working)
        problems = search_limit_errors(staged["arguments"], working.get("plan", {}))
        if problems:
            result["validation_errors"].extend(problems)
            result["valid"] = False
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
            # 用 dispatch 覆写检查点后，条件边会直接进入 verify 或结束。
            check_turn_access(settings.data_dir, session_id, state)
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
