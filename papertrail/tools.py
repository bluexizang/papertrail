"""会话工具及统一执行策略：范围、预算、证据和工作笔记。"""

from __future__ import annotations

import json
from typing import Any

from jsonschema import validate
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from papertrail.config import Settings
from papertrail.context_control import ContextAction, apply_context_action
from papertrail.knowledge_scope import single_knowledge_base
from papertrail.local_receipts import check_local_receipt
from papertrail.mcp_client import ToolClient
from papertrail.project_visibility import visible_notes
from papertrail.research_plan import PlanAction, apply_plan, check_binding
from papertrail.responses import AskUser, Response, render_response
from papertrail.sessions import SessionStore
from papertrail.tokens import estimate_tokens
from papertrail.web_receipts import checked_snapshot

ONLINE_TOOLS = {
    "search_papers",
    "get_metadata",
    "search_web",
    "open_webpage",
    "find_in_webpage",
    "download_arxiv_paper",
}
LOCAL_WRITE_TOOLS = {"import_downloaded_paper"}
SEARCH_TOOLS = {"search_passages", "search_papers", "search_web", "find_in_paper"}


class Notes(BaseModel):
    """当前范围内的研究工作记忆，完整替换为新的笔记。"""

    model_config = ConfigDict(extra="forbid")
    goal: str = Field(default="", max_length=2000)
    confirmed: list[str] = Field(default_factory=list, max_length=20)
    open_questions: list[str] = Field(default_factory=list, max_length=20)
    hypotheses: list[str] = Field(default_factory=list, max_length=20)
    next_steps: list[str] = Field(default_factory=list, max_length=20)


def capture_evidence(
    current: dict[str, Any], payload: dict[str, Any], paper_ids: list[str] | None
) -> dict[str, Any]:
    """只接收工具证据；完整证据持久化，上下文目录单独限量。"""
    result = dict(current)
    candidates = list(payload.get("matches", []))
    if "passage" in payload:
        candidates.append(payload["passage"])
    papers = [item for item in payload.get("papers", []) if item.get("source_id")]
    if payload.get("paper", {}).get("source_id"):
        papers.append(payload["paper"])
    for paper in papers:
        candidates.append(
            {
                "chunk_id": paper["source_id"] + ":" + paper["evidence_level"],
                "paper_id": paper["source_id"],
                "title": paper["title"],
                "page": None,
                "text": (
                    paper.get("abstract")
                    or (
                        "Title: "
                        + paper["title"]
                        + "; Authors: "
                        + ", ".join(paper.get("authors", []))
                    )
                )[:6000],
                "source_url": paper["source_url"],
                "evidence_level": paper["evidence_level"],
            }
        )
    for passage in candidates:
        online = passage.get("source_url") and passage.get("evidence_level") in {
            "snippet",
            "webpage",
            "abstract",
            "metadata",
        }
        if online or paper_ids is None or passage["paper_id"] in paper_ids:
            result[passage["chunk_id"]] = passage
    return result


def internal_tools() -> list[StructuredTool]:
    """提供会话、记忆和终态动作，不访问任意文件系统。"""

    async def unused(**kwargs: Any) -> dict[str, Any]:
        return {}

    definitions: list[tuple[str, str, Any]] = [
        ("ask_user", "向用户提出具体澄清问题，结束本轮并等待用户回复。", AskUser),
        (
            "respond",
            "提交完整回答草稿。verify 通过后交付；失败会返回引用问题供补查或修订。",
            Response,
        ),
        ("update_research_notes", "更新当前研究工作记忆，后续对话继续使用。", Notes),
        (
            "manage_plan",
            "仅复杂任务按需使用。add 用 tasks 追加本轮依赖计划，inspect 查看，"
            "complete 用 task_id 和 summary 记录就绪项结果。可并行读取独立项。"
            "阅读用 kind=read，反证检索用 countersearch，综合用 analysis。"
            "读取时传 plan_task 编号。可为反证任务指定 claim，命中后先用 assess "
            "传 task_id 和 review（chunk_id、quote、stance、reason）逐项判断。"
            "反证未命中不能推断不存在。"
            "完成标记不代表证据，回答仍需引用。普通问答直接处理。",
            PlanAction,
        ),
        (
            "manage_context",
            "自主管理工作上下文：inspect 检查，select 保留，compact 压缩，"
            "externalize 外部化，discard 移出，rewrite 改写，recall 回读，"
            "restore 恢复原始内容，history 查看修改历史，rollback 回滚指定版本。"
            "先 inspect 获取 target_ids，next_start 翻页。compact/rewrite 需 text。",
            ContextAction,
        ),
        (
            "read_research_notes",
            "读取当前研究工作记忆。",
            {"type": "object", "properties": {}, "additionalProperties": False},
        ),
        (
            "recall_conversation",
            "查找当前资料范围内的历史问答。",
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 10},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        ),
        (
            "read_evidence",
            "找回已经取得的证据原文窗口，start 为字符位置。",
            {
                "type": "object",
                "properties": {
                    "chunk_id": {"type": "string"},
                    "start": {"type": "integer", "minimum": 0},
                    "length": {"type": "integer", "minimum": 100, "maximum": 12000},
                },
                "required": ["chunk_id"],
                "additionalProperties": False,
            },
        ),
    ]
    return [
        StructuredTool(
            name=name, description=description, args_schema=schema, coroutine=unused
        )
        for name, description, schema in definitions
    ]


class ToolExecutor:
    """对模型的工具请求逐项校验并执行，不预设研究路径。"""

    def __init__(
        self,
        settings: Settings,
        client: ToolClient,
        tools: list[StructuredTool],
        store: SessionStore,
        session_id: str,
    ) -> None:
        self.settings, self.client, self.store, self.session_id = (
            settings,
            client,
            store,
            session_id,
        )
        self.schemas = {
            tool.name: tool.args_schema
            if isinstance(tool.args_schema, dict)
            else tool.args_schema.model_json_schema()
            for tool in tools
        }
        self.available = {tool.name: tool for tool in tools}

    def prepare(
        self, name: str, proposed: dict[str, Any], state: dict[str, Any]
    ) -> dict[str, Any]:
        """校验参数并注入当前资料范围。预检不扣额度，也不执行工具。"""
        if name not in self.schemas:
            raise ValueError("当前会话没有该工具：" + name)
        validate(proposed, {**self.schemas[name], "additionalProperties": False})
        arguments = dict(proposed)
        if "plan_task" in arguments:
            check_binding(state, name, arguments.pop("plan_task"), arguments)
        if name == "import_downloaded_paper":
            active_knowledge_base = single_knowledge_base(state["scope"]) or "default"
            requested_knowledge_base = arguments.get("knowledge_base_id")
            if (
                requested_knowledge_base is not None
                and requested_knowledge_base != active_knowledge_base
            ):
                raise ValueError("只能导入当前会话选中的知识库。")
            arguments["knowledge_base_id"] = active_knowledge_base
        selected = state["scope"]["paper_ids"]
        if name in {"list_papers", "search_passages", "read_full_papers"}:
            requested = arguments.get("paper_ids")
            if (
                selected is not None
                and requested is not None
                and not set(requested).issubset(selected)
            ):
                raise ValueError("请求的论文超出当前引用库。")
            arguments["paper_ids"] = requested if requested is not None else selected
        if name in {
            "read_paper",
            "find_in_paper",
            "get_paper",
            "list_figures",
            "view_pdf_page",
            "read_figure",
        }:
            if selected is not None and arguments.get("paper_id") not in selected:
                raise ValueError("该论文不在当前引用库。")
        if name in {"read_passage", "read_neighbors"}:
            if (
                selected is not None
                and str(arguments.get("chunk_id", "")).split(":", 1)[0] not in selected
            ):
                raise ValueError("该片段不在当前引用库。")
        return arguments

    def accept_evidence(self, payload: dict[str, Any], state: dict[str, Any]) -> None:
        """在图节点内归并只读观察，防止并行任务各自覆盖工作证据。"""
        acquired = capture_evidence({}, payload, state["scope"]["paper_ids"])
        self.store.save_evidence(self.session_id, state["scope_id"], acquired)
        state["evidence"].update(acquired)
        state["evidence"] = dict(
            list(state["evidence"].items())[-self.settings.max_evidence_passages :]
        )

    async def execute(
        self, name: str, proposed: dict[str, Any], state: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """返回观察与实际参数，所有副作用由调用者立即提交状态。"""
        arguments = self.prepare(name, proposed, state)
        if name in SEARCH_TOOLS:
            if state["search_calls"] >= state.get("limits", {}).get(
                "searches", self.settings.max_retrieval_rounds
            ):
                raise ValueError("本轮搜索预算已用尽，请整理已有证据或向用户澄清。")
            state["search_calls"] += 1
        if name == "ask_user":
            question = AskUser.model_validate(arguments)
            state["status"] = "awaiting_user"
            text = question.question + (
                "\n\n" + question.reason if question.reason else ""
            )
            text += (
                ""
                if not question.options
                else "\n\n" + "\n".join("- " + option for option in question.options)
            )
            state["result"] = {
                "kind": "question",
                "status": "discussion",
                "message": question.question,
                "question": question.model_dump(),
                "claims": [],
                "references": [],
                "limitations": [],
                "markdown": text,
            }
            return {"status": "awaiting_user", **question.model_dump()}, arguments
        if name == "respond":
            state["answer_draft"] = {
                "arguments": Response.model_validate(arguments).model_dump()
            }
            state["result"] = {}
            return {"status": "pending_verification"}, arguments
        if name == "update_research_notes":
            notes = Notes.model_validate(arguments).model_dump()
            if len(json.dumps(notes, ensure_ascii=False)) > 16000:
                raise ValueError("研究笔记总长度不得超过 16000 字符。")
            state["notes"] = notes
            state["note_sources"] = state.get("pending_note_sources")
            return {"notes": notes}, arguments
        if name == "read_research_notes":
            notes = visible_notes(
                self.settings.data_dir / "projects.sqlite3", self.session_id, state
            )
            return {"notes": notes}, arguments
        if name == "manage_plan":
            return apply_plan(
                state,
                PlanAction.model_validate(arguments),
                lambda key: self.store.get_evidence(
                    self.session_id, state["scope_id"], key
                ),
            ), arguments
        if name == "manage_context":
            return apply_context_action(
                state,
                ContextAction.model_validate(arguments),
                self.store,
                self.session_id,
            ), arguments
        if name == "recall_conversation":
            return {
                "turns": self.store.recall(
                    self.session_id, state["scope_id"], **arguments
                )
            }, arguments
        if name == "read_evidence":
            passage = state["evidence"].get(
                arguments["chunk_id"]
            ) or self.store.get_evidence(
                self.session_id, state["scope_id"], arguments["chunk_id"]
            )
            if passage is None:
                raise ValueError("尚未取得此证据，请先读取来源。")
            if passage.get("evidence_level") == "page_image":
                return {"passage": passage}, arguments
            start, length = arguments.get("start", 0), arguments.get("length", 6000)
            if start >= len(passage["text"]):
                raise ValueError("证据窗口超出内容范围。")
            return {
                "evidence": {
                    **passage,
                    "text": passage["text"][start : start + length],
                },
                "total_characters": len(passage["text"]),
            }, arguments
        payload = await self.available[name].ainvoke(arguments)
        check_local_receipt(name, arguments, payload, state["scope"]["paper_ids"])
        if name == "open_webpage":
            checked_snapshot(arguments, payload)
        if name == "find_in_webpage":
            # 查找位置与上下文不是新证据，不允许通过查找回执写入档案。
            return payload, arguments
        if name == "read_full_papers":
            limit = min(
                self.settings.max_context_tokens,
                self.settings.model_context_tokens
                - self.settings.max_output_tokens
                - 4096,
            )
            previous_input = state.get("context_metrics", {}).get(
                "estimated_input_tokens"
            )
            if previous_input is None:
                required = estimate_tokens(
                    {
                        "messages": state["messages"],
                        "tools": self.schemas,
                        "result": payload,
                    }
                )
            else:
                # 上次实际工作视图已包含工具定义及压缩结果，再计入新调用和全文。
                required = (
                    previous_input
                    + estimate_tokens(state["messages"][-1])
                    + estimate_tokens(payload)
                )
            if required > limit:
                raise ValueError(
                    f"论文及对话预计需要 {required} Token，超过工作窗口 {limit}；"
                    "请选择更少的论文、先管理上下文或分段阅读。"
                )
        self.accept_evidence(payload, state)
        return payload, arguments

    def verify_response(
        self, arguments: dict[str, Any], state: dict[str, Any]
    ) -> dict[str, Any]:
        """从当前与归档证据校验完整草稿，不改写原稿或提前结束会话。"""
        resolved = dict(state["evidence"])
        requested = [
            citation["chunk_id"]
            for fact in arguments.get("facts", [])
            for citation in fact.get("citations", [])
        ]
        requested += [
            key
            for item in arguments.get("analyses", []) + arguments.get("hypotheses", [])
            for key in item.get("basis", [])
        ]
        for key in requested:
            if key not in resolved:
                archived = self.store.get_evidence(
                    self.session_id, state["scope_id"], key
                )
                if archived:
                    resolved[key] = archived
        return render_response(
            Response.model_validate(arguments), resolved, state["scope"]["paper_ids"]
        )
