"""按真实交互契约验证持续会话，外部模型为明确的脚本替身。"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import time
import unittest
import uuid
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any, AsyncIterator
from unittest.mock import patch

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    ToolMessage,
    messages_to_dict,
)
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from papertrail.config import PYTHON, ROOT, Settings
from papertrail.context import build_context, compact_tool_observation
from papertrail.errors import ToolExecutionError
from papertrail.graph import ResearchContext, build_research_graph
from papertrail.knowledge_bases import KnowledgeBaseRegistry
from papertrail.library import PaperLibrary
from papertrail.mcp_client import connect_library
from papertrail.mcp_server import create_server
from papertrail.runtime import run_question
from papertrail.sessions import SessionStore, verified_response_index
from tests.helpers import write_fixture_pdf


def action(name: str, **arguments: Any) -> AIMessage:
    """生成受控工具提议，不代表真实模型质量。"""
    return AIMessage(
        content="",
        tool_calls=[{"id": uuid.uuid4().hex, "name": name, "args": arguments}],
    )


class ScriptedModel:
    """返回显式消息或故障，同时记录实际送入模型的上下文。"""

    def __init__(self, *steps: Any) -> None:
        self.steps = list(steps)
        self.requests: list[list] = []
        self.names: set[str] = set()

    def bind_tools(self, tools: list) -> ScriptedModel:
        self.names = {tool.name for tool in tools}
        return self

    async def ainvoke(self, messages: list) -> AIMessage:
        self.requests.append(messages)
        if not self.steps:
            raise AssertionError("脚本未提供下一条模型响应。")
        result = self.steps.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result(messages) if callable(result) else result


class InProcessClient:
    """执行实际 FastMCP 工具定义与存储，省去大多数契约测试的子进程。"""

    def __init__(self, settings: Settings) -> None:
        self.server = create_server(settings)
        self.calls: list[tuple[str, dict]] = []
        self.fail_once: str | None = None

    async def tools(self) -> list[StructuredTool]:
        def callback(name: str) -> Any:
            async def invoke(**kwargs: Any) -> dict:
                return await self.call(name, kwargs)

            return invoke

        return [
            StructuredTool(
                name=spec.name,
                description=spec.description or spec.name,
                args_schema=spec.inputSchema,
                coroutine=callback(spec.name),
            )
            for spec in await self.server.list_tools()
        ]

    async def call(self, name: str, arguments: dict) -> dict:
        self.calls.append((name, arguments))
        if self.fail_once == name:
            self.fail_once = None
            raise ConnectionError("合成工具连接故障")
        result = await self.server.call_tool(name, arguments)
        if isinstance(result, dict):
            return result
        if isinstance(result, tuple):
            return result[1]
        return json.loads(result[0].text)


class HarnessTests(unittest.IsolatedAsyncioTestCase):
    """覆盖多轮、澄清、笔记、引用、恢复、权限和预算。"""

    async def asyncSetUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.root = Path(self.temporary.name)
        self.settings = Settings(data_dir=self.root / "data")
        library = PaperLibrary(self.settings)
        self.ids = []
        self.passages = []
        for name in ("alpha", "beta"):
            path = self.root / (name + ".txt")
            path.write_text(
                f"Synthetic {name} alignment uses source labels.\n" * 50,
                encoding="utf-8",
            )
            result = library.ingest(path, keyword_only=True)
            self.ids.append(result["paper_id"])
            self.passages.append(library.read_paper(result["paper_id"])["matches"][0])
        library.close()
        self.client = InProcessClient(self.settings)

    async def asyncTearDown(self) -> None:
        artifacts = os.environ.get("PAPERTRAIL_TEST_ARTIFACTS")
        if artifacts and (self.root / "outputs").exists():
            shutil.copytree(
                self.root / "outputs",
                Path(artifacts) / self._testMethodName,
                dirs_exist_ok=True,
            )
        self.temporary.cleanup()

    async def ask(
        self,
        model: Any,
        question: str | None = "比较这些资料",
        thread: str = "research",
        **kwargs: Any,
    ) -> dict:
        @asynccontextmanager
        async def connection(
            *args: Any, **options: Any
        ) -> AsyncIterator[InProcessClient]:
            yield self.client

        with (
            patch("papertrail.runtime.ROOT", self.root),
            patch("papertrail.runtime.create_chat_model", return_value=model),
            patch("papertrail.runtime.connect_research_tools", connection),
        ):
            return await run_question(
                self.settings, question, thread_id=thread, **kwargs
            )

    async def test_automatic_scope_survives_graph_checkpoint(self) -> None:
        """由实际图和会话库保存选择意图，显式空集也需要保留。"""
        sessions = SessionStore(self.settings.data_dir)
        for selected in (None, [], self.ids[:1]):
            await self.ask(
                ScriptedModel(AIMessage(content="合成回答")),
                paper_ids=selected,
            )
            state = sessions.get("research")
            self.assertEqual(state["auto_papers"], selected is None)
            self.assertEqual(state["scope"]["paper_ids"], selected)

    async def test_repeated_reads_pause_and_can_resume_with_existing_evidence(
        self,
    ) -> None:
        identifier = self.passages[0]["chunk_id"]
        model = ScriptedModel(
            *[action("read_passage", chunk_id=identifier) for _ in range(8)]
        )
        result = await self.ask(model)
        self.assertEqual(result["session_status"], "paused")
        self.assertEqual(result["result"]["reason_code"], "no_progress")
        reads = [call for call in self.client.calls if call[0] == "read_passage"]
        self.assertEqual(len(reads), 3)
        resumed = await self.ask(ScriptedModel(self.fact_reply()), question=None)
        self.assertEqual(resumed["turn_id"], result["turn_id"])
        self.assertEqual(resumed["session_status"], "ready")

    async def test_pdf_image_reaches_model_and_can_be_cited(self) -> None:
        path = self.root / "figure.pdf"
        write_fixture_pdf(path, ["Figure 3. Source alignment improves results."])
        library = PaperLibrary(self.settings)
        paper_id = library.ingest(path, keyword_only=True)["paper_id"]
        library.close()

        def answer(messages: list) -> AIMessage:
            image_message = next(
                message
                for message in messages
                if isinstance(message, HumanMessage)
                and isinstance(message.content, list)
                and any(block.get("type") == "image_url" for block in message.content)
            )
            self.assertTrue(
                image_message.content[1]["image_url"]["url"].startswith(
                    "data:image/png;base64,"
                )
            )
            tool_message = next(
                message
                for message in messages
                if isinstance(message, ToolMessage) and message.name == "view_pdf_page"
            )
            evidence_id = json.loads(tool_message.content)["passage"]["chunk_id"]
            return action(
                "respond",
                facts=[
                    {
                        "text": "图展示实验结果。",
                        "citations": [{"chunk_id": evidence_id}],
                    }
                ],
            )

        model = ScriptedModel(
            action("view_pdf_page", paper_id=paper_id, page=1), answer
        )
        result = await self.ask(model, "看论文第一页", paper_ids=[paper_id])
        self.assertEqual(result["result"]["status"], "cited")
        self.assertEqual(result["result"]["references"][0]["page"], 1)
        trace = Path(result["trace"]).read_text(encoding="utf-8")
        self.assertNotIn("data:image/png;base64,", trace)

        def recalled(messages: list) -> AIMessage:
            self.assertTrue(
                any(
                    isinstance(message, HumanMessage)
                    and isinstance(message.content, list)
                    and any(
                        block.get("type") == "image_url" for block in message.content
                    )
                    for message in messages
                )
            )
            return AIMessage(content="已重新查看页面。")

        evidence_id = result["result"]["references"][0]["chunk_id"]
        followup = ScriptedModel(
            action("read_evidence", chunk_id=evidence_id), recalled
        )
        output = await self.ask(followup, "再看一次", paper_ids=[paper_id])
        self.assertEqual(output["session_status"], "ready")

    async def test_pdf_image_respects_scope(self) -> None:
        model = ScriptedModel(
            action("view_pdf_page", paper_id=self.ids[1], page=1),
            AIMessage(content="该论文不在范围内。"),
        )
        await self.ask(model, paper_ids=[self.ids[0]])
        self.assertFalse(any(name == "view_pdf_page" for name, _ in self.client.calls))

    async def test_full_papers_respect_selected_scope(self) -> None:
        def finish(messages: list) -> AIMessage:
            tool = next(
                message
                for message in messages
                if isinstance(message, ToolMessage)
                and message.name == "read_full_papers"
            )
            payload = json.loads(tool.content)
            self.assertTrue(payload["complete_ingested_text"])
            self.assertEqual({p["paper_id"] for p in payload["matches"]}, set(self.ids))
            return AIMessage(content="已阅读两篇全文。")

        model = ScriptedModel(action("read_full_papers", paper_ids=self.ids), finish)
        result = await self.ask(model, "阅读两篇论文全文", paper_ids=self.ids)
        self.assertEqual(result["session_status"], "ready")

        blocked = ScriptedModel(
            action("read_full_papers", paper_ids=[self.ids[1]]),
            AIMessage(content="超出范围。"),
        )
        previous = len(self.client.calls)
        await self.ask(
            blocked, "读取范围外论文", thread="different", paper_ids=[self.ids[0]]
        )
        self.assertEqual(len(self.client.calls), previous)

    async def test_manage_context_preserves_and_recalls_original(self) -> None:
        selected: dict[str, str] = {}

        def choose(messages: list) -> AIMessage:
            result = next(
                message
                for message in reversed(messages)
                if isinstance(message, ToolMessage) and message.name == "manage_context"
            )
            items = json.loads(result.content)["items"]
            selected["id"] = next(
                item["id"] for item in items if item["tool"] == "read_paper"
            )
            return action(
                "manage_context",
                action="compact",
                target_ids=[selected["id"]],
                text="保留要点：来源标签。",
            )

        def finish(messages: list) -> AIMessage:
            tool = next(
                message
                for message in messages
                if isinstance(message, ToolMessage) and message.name == "read_paper"
            )
            self.assertIn("保留要点", tool.content)
            self.assertTrue(
                any(
                    isinstance(message, HumanMessage)
                    and message.content == "阅读并整理"
                    for message in messages
                )
            )
            return AIMessage(content="已整理。")

        model = ScriptedModel(
            action("read_paper", paper_id=self.ids[0]),
            action("manage_context", action="inspect"),
            choose,
            finish,
        )
        await self.ask(model, "阅读并整理", paper_ids=[self.ids[0]])
        store = SessionStore(self.settings.data_dir)
        state = store.get("research")
        original = store.context_original("research", state["scope_id"], selected["id"])
        self.assertIn("Synthetic alpha alignment", original)
        self.assertIn(selected["id"], state["context_views"])

        def recalled(messages: list) -> AIMessage:
            tool = next(
                message
                for message in reversed(messages)
                if isinstance(message, ToolMessage) and message.name == "manage_context"
            )
            self.assertIn("Synthetic alpha alignment", json.loads(tool.content)["text"])
            return action(
                "manage_context", action="rollback", target_ids=[selected["id"]]
            )

        def rolled_back(messages: list) -> AIMessage:
            tool = next(
                message
                for message in messages
                if isinstance(message, ToolMessage) and message.name == "read_paper"
            )
            self.assertIn("Synthetic alpha alignment", tool.content)
            return AIMessage(content="已恢复原始内容。")

        followup = ScriptedModel(
            action("manage_context", action="recall", target_ids=[selected["id"]]),
            recalled,
            rolled_back,
        )
        output = await self.ask(followup, "回读原始资料", paper_ids=[self.ids[0]])
        self.assertEqual(output["session_status"], "ready")

    async def test_full_papers_reports_insufficient_context(self) -> None:
        path = self.root / "long.txt"
        path.write_text(
            "A long source with diverse readable content.\n" * 6000, encoding="utf-8"
        )
        library = PaperLibrary(self.settings)
        paper_id = library.ingest(path, keyword_only=True)["paper_id"]
        library.close()
        self.settings = replace(self.settings, max_context_tokens=12000)

        def finish(messages: list) -> AIMessage:
            tool = next(
                message
                for message in messages
                if isinstance(message, ToolMessage)
                and message.name == "read_full_papers"
            )
            self.assertIn("超过工作窗口", tool.content)
            return AIMessage(content="全文超过窗口，可分段阅读。")

        model = ScriptedModel(action("read_full_papers", paper_ids=[paper_id]), finish)
        result = await self.ask(model, "阅读全文", paper_ids=[paper_id])
        self.assertEqual(result["session_status"], "ready")

    async def test_unknown_tool_fields_are_rejected_before_execution(self) -> None:
        model = ScriptedModel(
            action(
                "read_passage",
                chunk_id=self.passages[0]["chunk_id"],
                ignored_field="must not be ignored",
            ),
            AIMessage(content="请求参数无效，已改为说明问题。"),
        )
        await self.ask(model)
        self.assertFalse(any(name == "read_passage" for name, _ in self.client.calls))
        self.assertIn(
            "Additional properties", json.dumps(model.requests[-1], default=str)
        )

    def fact_reply(self, index: int = 0) -> AIMessage:
        passage = self.passages[index]
        return action(
            "respond",
            message="以下是已核对的事实。",
            facts=[
                {
                    "text": "合成资料使用源标签。",
                    "citations": [
                        {"chunk_id": passage["chunk_id"], "quote": passage["text"][:50]}
                    ],
                }
            ],
        )

    async def test_direct_conversation_requires_no_retrieval(self) -> None:
        model = ScriptedModel(AIMessage(content="可以，我们先明确研究目标。"))
        output = await self.ask(model, "先聊一下研究方向")
        self.assertEqual(self.client.calls, [])
        self.assertEqual(output["search_calls"], 0)
        self.assertEqual(output["result"]["status"], "discussion")
        self.assertEqual(output["session_status"], "ready")

    async def test_question_yields_and_next_turn_keeps_context(self) -> None:
        first = ScriptedModel(
            action(
                "ask_user", question="更关注假设还是精度？", options=["假设", "精度"]
            )
        )
        output = await self.ask(first)
        self.assertEqual(output["session_status"], "awaiting_user")
        second = ScriptedModel(AIMessage(content="按方法假设来比较。"))
        await self.ask(second, "先看假设")
        content = str([message.content for message in second.requests[0]])
        self.assertIn("更关注假设还是精度", content)
        self.assertIn("先看假设", content)
        self.assertEqual(self.client.calls, [])

    async def test_read_without_search_notes_and_evidence_survive_followup(
        self,
    ) -> None:
        first = ScriptedModel(
            action("read_paper", paper_id=self.ids[0]),
            action(
                "update_research_notes",
                goal="比较监督假设",
                open_questions=["需要验证边界"],
            ),
            self.fact_reply(),
        )
        initial = await self.ask(first)
        self.assertEqual(initial["result"]["status"], "cited")
        self.assertEqual(self.client.calls[0][0], "read_paper")
        self.assertEqual(initial["search_calls"], 0)
        second = ScriptedModel(
            action("read_evidence", chunk_id=self.passages[0]["chunk_id"]),
            action(
                "respond",
                message="调整比较方向。",
                hypotheses=[
                    {
                        "idea": "合成研究假设",
                        "basis": [self.passages[0]["chunk_id"]],
                        "experiment": "固定协议后做对照",
                        "failure_condition": "对照无增益",
                    }
                ],
            ),
        )
        output = await self.ask(second, "不要排精度，谈可以怎样验证")
        self.assertEqual(output["notes"]["goal"], "比较监督假设")
        self.assertTrue(output["result"]["hypotheses"])
        self.assertIn("待验证", output["result"]["markdown"])

    async def test_scope_change_removes_old_context_and_notes(self) -> None:
        await self.ask(
            ScriptedModel(
                action("update_research_notes", goal="alpha private goal"),
                AIMessage(content="alpha reply"),
            ),
            paper_ids=[self.ids[0]],
        )
        model = ScriptedModel(AIMessage(content="beta reply"))
        output = await self.ask(model, "beta question", paper_ids=[self.ids[1]])
        self.assertNotIn("alpha private", str(model.requests))
        self.assertEqual(output["notes"], {})

    async def test_scope_enforced_on_browsing_and_search(self) -> None:
        model = ScriptedModel(
            action("read_paper", paper_id=self.ids[1]),
            action("search_passages", query="alignment", paper_ids=[self.ids[1]]),
            AIMessage(content="需要在当前资料范围内讨论。"),
        )
        result = await self.ask(model, paper_ids=[self.ids[0]])
        self.assertEqual(self.client.calls, [])
        trace = json.loads(Path(result["trace"]).read_text(encoding="utf-8"))
        rejected = [
            event
            for event in trace["timeline"]
            if event["kind"] == "tool.finished" and event["status"] == "rejected"
        ]
        self.assertEqual(len(rejected), 2)

    async def test_neighbors_and_directory_pagination(self) -> None:
        model = ScriptedModel(
            action("list_papers", start=0, limit=1),
            action("read_neighbors", chunk_id=self.passages[0]["chunk_id"]),
            self.fact_reply(),
        )
        output = await self.ask(model)
        self.assertEqual(output["result"]["status"], "cited")
        self.assertEqual(self.client.calls[0][1]["paper_ids"], None)

    async def test_failed_model_resume_does_not_repeat_completed_tool(self) -> None:
        with self.assertRaises(ConnectionError):
            await self.ask(
                ScriptedModel(
                    action("read_paper", paper_id=self.ids[0]),
                    ConnectionError("合成模型故障"),
                )
            )
        calls = len(self.client.calls)
        output = await self.ask(ScriptedModel(self.fact_reply()), None)
        self.assertEqual(len(self.client.calls), calls)
        self.assertEqual(output["result"]["status"], "cited")

    async def test_parallel_read_overlap_and_order(self) -> None:
        """第二次读取先完成，模型仍按提议顺序看到完整回执。"""
        batch = action("read_paper", paper_id=self.ids[0])
        batch.tool_calls += action("read_paper", paper_id=self.ids[1]).tool_calls
        second_done = asyncio.Event()
        original = self.client.call

        async def controlled(name: str, arguments: dict) -> dict:
            if arguments["paper_id"] == self.ids[0]:
                await asyncio.wait_for(second_done.wait(), timeout=5)
            result = await original(name, arguments)
            if arguments["paper_id"] == self.ids[1]:
                second_done.set()
            return result

        model = ScriptedModel(batch, self.fact_reply())
        with patch.object(self.client, "call", controlled):
            output = await self.ask(model)
        receipts = [m for m in model.requests[1] if isinstance(m, ToolMessage)]
        self.assertEqual(
            [m.tool_call_id for m in receipts],
            [call["id"] for call in batch.tool_calls],
        )
        self.assertEqual(output["result"]["status"], "cited")
        self.assertEqual(output["tool_calls"], 3)
        self.assertEqual(
            [json.loads(m.content)["matches"][0]["paper_id"] for m in receipts],
            self.ids,
        )

    async def test_parallel_reads_reserve_searches_and_stop_at_limit(self) -> None:
        """额度只够执行前两项，后续检索保持待执行。"""
        self.settings = replace(self.settings, max_retrieval_rounds=2)
        batch = action("find_in_paper", paper_id=self.ids[0], query="alpha")
        batch.tool_calls += action(
            "search_passages", query="beta", mode="keyword"
        ).tool_calls
        batch.tool_calls += action("search_passages", query="unspent").tool_calls
        result = await self.ask(ScriptedModel(batch))
        self.assertEqual(result["result"]["reason_code"], "searches")
        self.assertEqual((result["search_calls"], result["tool_calls"]), (2, 2))
        self.assertEqual(len(self.client.calls), 2)

    async def test_parallel_failure_preserves_sibling_and_skips_write(self) -> None:
        """可恢复远端异常只跳过还没分派的请求。"""
        batch = action("get_paper", paper_id=self.ids[1])
        batch.tool_calls += action("read_paper", paper_id=self.ids[0]).tool_calls
        batch.tool_calls += action("update_research_notes", goal="不得执行").tool_calls
        original = self.client.call

        async def unstable(name: str, arguments: dict) -> dict:
            if name == "get_paper":
                raise ToolExecutionError("模拟故障")
            return await original(name, arguments)

        model = ScriptedModel(batch, self.fact_reply())
        with patch.object(self.client, "call", unstable):
            output = await self.ask(model)
        self.assertEqual(output["result"]["status"], "cited")
        self.assertEqual(output["notes"], {})
        receipts = [
            json.loads(m.content)
            for m in model.requests[1]
            if isinstance(m, ToolMessage)
        ]
        self.assertTrue(receipts[0]["replan_required"])
        self.assertEqual(receipts[1]["matches"][0]["paper_id"], self.ids[0])
        self.assertFalse(receipts[2]["executed"])

    async def test_parallel_missing_first_receipt_resumes_only_first(self) -> None:
        """前项断连而后项成功时，同轮恢复不会重放后项。"""
        batch = action("get_paper", paper_id=self.ids[1])
        batch.tool_calls += action("read_paper", paper_id=self.ids[0]).tool_calls
        self.client.fail_once = "get_paper"
        with self.assertRaises(ConnectionError):
            await self.ask(ScriptedModel(batch))
        result = await self.ask(ScriptedModel(self.fact_reply()), None)
        self.assertEqual(result["result"]["status"], "cited")
        self.assertEqual(
            [key for key, _ in self.client.calls],
            ["get_paper", "read_paper", "get_paper"],
        )

    async def test_parallel_reads_reject_out_of_scope(self) -> None:
        """越界参数不会因并行预检而发送到服务端。"""
        batch = action("read_paper", paper_id=self.ids[0])
        batch.tool_calls += action("read_paper", paper_id=self.ids[1]).tool_calls
        await self.ask(ScriptedModel(batch, self.fact_reply()), paper_ids=self.ids[:1])
        self.assertEqual(len(self.client.calls), 1)
        self.assertEqual(self.client.calls[0][1]["paper_id"], self.ids[0])

    async def test_partial_tool_batch_resume_only_runs_pending_call(self) -> None:
        first = action("read_paper", paper_id=self.ids[0])
        first.tool_calls += action(
            "read_neighbors", chunk_id=self.passages[0]["chunk_id"]
        ).tool_calls
        self.client.fail_once = "read_neighbors"
        with self.assertRaises(ConnectionError):
            await self.ask(ScriptedModel(first))
        await self.ask(ScriptedModel(self.fact_reply()), None)
        self.assertEqual(sum(name == "read_paper" for name, _ in self.client.calls), 1)
        self.assertEqual(
            sum(name == "read_neighbors" for name, _ in self.client.calls), 2
        )

    async def test_native_checkpoints_and_trace_follow_actual_graph_steps(self) -> None:
        output = await self.ask(
            ScriptedModel(action("read_paper", paper_id=self.ids[0]), self.fact_reply())
        )
        trace = json.loads(Path(output["trace"]).read_text(encoding="utf-8"))
        config = {"configurable": {"thread_id": trace["graph"]["checkpoint_thread_id"]}}
        async with AsyncSqliteSaver.from_conn_string(
            str(self.settings.data_dir / "graph_checkpoints.sqlite3")
        ) as saver:
            graph = build_research_graph(self.settings, saver)
            snapshot = await graph.aget_state(config)
            history = [item async for item in graph.aget_state_history(config)]
        self.assertEqual(snapshot.next, ())
        self.assertEqual(snapshot.values["status"], "ready")
        self.assertEqual(snapshot.values["tool_calls"], 2)
        self.assertGreater(len(history), 5)
        self.assertTrue(any(item.values.get("tool_calls") == 1 for item in history))
        nodes = [
            event["node"]
            for event in trace["timeline"]
            if event["kind"] == "node.finished"
        ]
        self.assertEqual(nodes, ["model", "tools", "model", "tools", "verify"])
        self.assertEqual(trace["graph"]["durability"], "sync")

    async def test_business_commit_ahead_of_graph_checkpoint_does_not_repeat_tool(
        self,
    ) -> None:
        original = ResearchContext.commit
        fail_once = True

        def fail_after_commit(context: ResearchContext, state: dict) -> None:
            nonlocal fail_once
            original(context, state)
            if fail_once and state["messages"][-1]["type"] == "tool":
                fail_once = False
                raise ConnectionError("合成节点提交与图检查点之间的故障")

        with patch.object(ResearchContext, "commit", fail_after_commit):
            with self.assertRaises(ConnectionError):
                await self.ask(
                    ScriptedModel(action("read_paper", paper_id=self.ids[0]))
                )
        output = await self.ask(ScriptedModel(self.fact_reply()), None)
        self.assertEqual(sum(name == "read_paper" for name, _ in self.client.calls), 1)
        trace = json.loads(Path(output["trace"]).read_text(encoding="utf-8"))
        self.assertTrue(
            any(event["kind"] == "graph.resumed" for event in trace["timeline"])
        )

    async def test_committed_terminal_action_resumes_without_another_model_call(
        self,
    ) -> None:
        original = ResearchContext.commit
        for terminal, expected in (
            (action("ask_user", question="想比较哪一方面？"), "awaiting_user"),
            (action("respond", message="已经完成本轮讨论。"), "ready"),
        ):
            thread = terminal.tool_calls[0]["name"]
            failed = False

            def fail_after_terminal(context: ResearchContext, state: dict) -> None:
                nonlocal failed
                original(context, state)
                if not failed and state["status"] == expected:
                    failed = True
                    raise ConnectionError("终态已提交，但图检查点尚未写完")

            with patch.object(ResearchContext, "commit", fail_after_terminal):
                with self.assertRaises(ConnectionError):
                    await self.ask(ScriptedModel(terminal), thread=thread)
            recovered_model = ScriptedModel()
            output = await self.ask(recovered_model, None, thread=thread)
            self.assertEqual(output["session_status"], expected)
            self.assertEqual(recovered_model.requests, [])

    async def test_twenty_search_calls_then_rejection(self) -> None:
        self.settings = replace(
            self.settings, max_model_rounds=30, max_retrieval_rounds=20
        )
        model = ScriptedModel(
            *[
                # 每次查询不同，单独测试搜索额度；相同读取循环另有专项用例。
                action("search_passages", query=f"alignment topic {i}", mode="keyword")
                for i in range(21)
            ],
            AIMessage(content="搜索预算已用尽。"),
        )
        output = await self.ask(model)
        self.assertEqual(output["search_calls"], 20)
        self.assertEqual(len(self.client.calls), 20)

    async def test_notes_and_history_recall(self) -> None:
        await self.ask(
            ScriptedModel(AIMessage(content="初步目标是研究对齐。")), "讨论对齐"
        )
        model = ScriptedModel(
            action("recall_conversation", query="对齐"),
            AIMessage(content="找回了之前的讨论。"),
        )
        await self.ask(model, "接着之前的讨论")
        observations = [
            message
            for message in model.requests[-1]
            if isinstance(message, ToolMessage)
        ]
        self.assertIn("讨论对齐", observations[-1].content)

    async def test_unknown_evidence_in_analysis_is_rejected(self) -> None:
        model = ScriptedModel(
            action(
                "respond", analyses=[{"text": "未证实分析", "basis": ["fabricated"]}]
            ),
            action("respond", message="尚需取得证据。"),
        )
        output = await self.ask(model)
        self.assertEqual(output["result"]["message"], "尚需取得证据。")

    async def test_verify_returns_to_research_and_model_can_read_missing_evidence(
        self,
    ) -> None:
        first = self.fact_reply()
        model = ScriptedModel(
            first,
            action("read_paper", paper_id=self.ids[0]),
            self.fact_reply(),
        )
        output = await self.ask(model)
        feedback = next(
            item
            for item in model.requests[1]
            if isinstance(item, ToolMessage) and item.name == "respond"
        )
        problem = json.loads(feedback.content)
        self.assertEqual(problem["status"], "needs_revision")
        self.assertEqual(problem["validation_errors"][0]["reason"], "unknown_evidence")
        self.assertEqual(
            problem["validation_details"][0]["claim"]["text"], "合成资料使用源标签。"
        )
        self.assertEqual(output["result"]["status"], "cited")
        self.assertEqual(len(output["result"]["claims"]), 1)
        self.assertEqual([name for name, _ in self.client.calls], ["read_paper"])
        trace = json.loads(Path(output["trace"]).read_text("utf-8"))
        checks = [
            item for item in trace["timeline"] if item["kind"] == "answer.verified"
        ]
        self.assertEqual(
            [item["status"] for item in checks], ["needs_revision", "delivered"]
        )
        edges = trace["graph"]["definition"]["edges"]
        self.assertTrue(
            any(
                edge["source"] == "verify" and edge["target"] == "model"
                for edge in edges
            )
        )

    async def test_plain_text_cannot_bypass_failed_verification(self) -> None:
        output = await self.ask(
            ScriptedModel(
                self.fact_reply(),
                AIMessage(content="试图绕过校验的普通文字。"),
                action("respond", message="证据不足，尚不能确认该结论。"),
            )
        )
        self.assertEqual(output["model_rounds"], 3)
        self.assertEqual(output["result"]["message"], "证据不足，尚不能确认该结论。")
        self.assertEqual(output["session_status"], "ready")

    async def test_quote_repair_preserves_other_claims_and_needs_no_extra_tool(
        self,
    ) -> None:
        draft = self.fact_reply()
        second_fact = self.fact_reply().tool_calls[0]["args"]["facts"][0]
        second_fact["text"] = "第二条结论应由模型自行修订，而非被程序删除。"
        second_fact["citations"][0]["quote"] = "Wrong quote must be corrected"
        draft.tool_calls[0]["args"]["facts"].append(second_fact)
        revised = deepcopy(draft)
        revised.tool_calls[0]["id"] = uuid.uuid4().hex
        revised.tool_calls[0]["args"]["facts"][1]["citations"][0]["quote"] = (
            self.passages[0]["text"][:50]
        )
        model = ScriptedModel(
            action("read_paper", paper_id=self.ids[0]), draft, revised
        )
        output = await self.ask(model)
        feedback = json.loads(
            [
                item
                for item in model.requests[2]
                if isinstance(item, ToolMessage) and item.name == "respond"
            ][-1].content
        )
        self.assertEqual(len(feedback["validation_details"]), 2)
        self.assertTrue(feedback["validation_details"][0]["accepted"])
        self.assertEqual(feedback["validation_errors"][0]["reason"], "quote_mismatch")
        self.assertEqual(len(output["result"]["claims"]), 2)
        self.assertEqual(len(self.client.calls), 1)

    async def test_verify_pause_keeps_draft_feedback_and_resumes_same_turn(
        self,
    ) -> None:
        self.settings = replace(self.settings, max_model_rounds=1)
        first = await self.ask(ScriptedModel(self.fact_reply()))
        self.assertEqual(first["session_status"], "paused")
        store = SessionStore(self.settings.data_dir)
        saved = store.get("research")
        self.assertEqual(saved["verification"]["status"], "needs_revision")
        self.assertEqual(len(saved["verification"]["draft"]["facts"]), 1)
        store.adjust_budget("research", "models", 5)
        output = await self.ask(
            ScriptedModel(
                action("read_paper", paper_id=self.ids[0]), self.fact_reply()
            ),
            None,
        )
        self.assertEqual(output["turn_id"], first["turn_id"])
        self.assertEqual(output["result"]["status"], "cited")

    async def test_verify_resume_does_not_resubmit_already_staged_respond(self) -> None:
        from papertrail.tools import ToolExecutor

        with patch.object(
            ToolExecutor,
            "verify_response",
            side_effect=ConnectionError("合成校验节点中断"),
        ):
            with self.assertRaises(ConnectionError):
                await self.ask(
                    ScriptedModel(action("respond", message="完整讨论草稿。"))
                )
        store = SessionStore(self.settings.data_dir)
        before = store.get("research")
        self.assertIsNotNone(before["answer_draft"])
        model = ScriptedModel()
        output = await self.ask(model, None)
        self.assertEqual(output["turn_id"], before["turn_id"])
        self.assertEqual(output["tool_calls"], 1)
        self.assertEqual(model.requests, [])
        self.assertEqual(output["result"]["message"], "完整讨论草稿。")
        self.assertIsNone(store.get("research")["answer_draft"])

    async def test_failed_respond_cancels_later_batch_tools_until_model_replans(
        self,
    ) -> None:
        batch = self.fact_reply()
        batch.tool_calls += action("read_paper", paper_id=self.ids[1]).tool_calls
        model = ScriptedModel(
            batch, action("read_paper", paper_id=self.ids[0]), self.fact_reply()
        )
        output = await self.ask(model)
        observations = [
            item for item in model.requests[1] if isinstance(item, ToolMessage)
        ]
        self.assertEqual(len(observations), 2)
        self.assertEqual(len({item.tool_call_id for item in observations}), 2)
        self.assertIn("未执行", observations[1].content)
        self.assertEqual(
            [(name, args["paper_id"]) for name, args in self.client.calls],
            [("read_paper", self.ids[0])],
        )
        self.assertEqual(output["result"]["status"], "cited")

    async def test_all_verification_errors_reach_model_without_context_truncation(
        self,
    ) -> None:
        draft = action(
            "respond",
            facts=[
                {
                    "text": "必须保持完整的结论正文。" * 20,
                    "citations": [
                        {
                            "chunk_id": f"missing-{index}",
                            "quote": "Unknown evidence quote",
                        }
                    ],
                }
                for index in range(24)
            ],
        )

        def inspect(messages: list) -> AIMessage:
            feedback = json.loads(
                [
                    item
                    for item in messages
                    if isinstance(item, ToolMessage) and item.name == "respond"
                ][-1].content
            )
            self.assertEqual(len(feedback["validation_errors"]), 24)
            self.assertEqual(len(feedback["validation_details"]), 24)
            return action("respond", message="目前证据不足，需要补充资料。")

        await self.ask(ScriptedModel(draft, inspect))

    async def test_terminal_action_prevents_remaining_tools(self) -> None:
        batch = action("ask_user", question="请明确目标。")
        batch.tool_calls += action("search_passages", query="alignment").tool_calls
        output = await self.ask(ScriptedModel(batch))
        self.assertEqual(output["session_status"], "awaiting_user")
        self.assertEqual(self.client.calls, [])

    async def test_tool_budget_yields_without_forced_report(self) -> None:
        self.settings = replace(self.settings, max_tool_calls=1)
        output = await self.ask(
            ScriptedModel(action("read_paper", paper_id=self.ids[0]))
        )
        self.assertEqual(output["session_status"], "paused")
        self.assertEqual(output["result"]["kind"], "paused")
        again = await self.ask(ScriptedModel(), None)
        self.assertEqual(again["session_status"], "paused")
        SessionStore(self.settings.data_dir).adjust_budget("research", "tools", 5)
        resumed = await self.ask(ScriptedModel(self.fact_reply()), None)
        self.assertEqual(resumed["turn_id"], output["turn_id"])
        self.assertEqual(len(self.client.calls), 1)

    async def test_model_call_ids_can_repeat_across_turns(self) -> None:
        for _ in range(2):
            message = action("read_paper", paper_id=self.ids[0])
            message.tool_calls[0]["id"] = "same-call-id"
            await self.ask(ScriptedModel(message, self.fact_reply()))
        self.assertEqual(len(self.client.calls), 2)

    async def test_context_history_keeps_only_delivered_claims_and_evidence_ids(
        self,
    ) -> None:
        await self.ask(
            ScriptedModel(action("read_paper", paper_id=self.ids[0]), self.fact_reply())
        )
        store = SessionStore(self.settings.data_dir)
        history = store.context_history("research", 12)
        self.assertEqual(len(history), 1)
        claim = history[0]["evidence_index"][0]
        self.assertEqual(claim["kind"], "fact")
        self.assertEqual(claim["evidence_ids"], [self.passages[0]["chunk_id"]])

        proposed = action(
            "respond",
            facts=[
                {
                    "text": "尚未通过校验的结论。",
                    "citations": [{"chunk_id": "fake-id", "quote": "假引用"}],
                }
            ],
        )
        pending = messages_to_dict(
            [
                proposed,
                ToolMessage(
                    name="respond",
                    tool_call_id=proposed.tool_calls[0]["id"],
                    content=json.dumps({"status": "needs_revision"}),
                ),
            ]
        )
        self.assertEqual(verified_response_index(pending), [])
        self.assertEqual(verified_response_index(pending, "failed"), [])

        current_state = store.get("research")
        current_state["messages"] = messages_to_dict([HumanMessage(content="新的问题")])
        current_state["turn_id"] = "new-turn"
        packed, _ = build_context(current_state, self.settings, [], history=history)
        workspace = json.loads(packed[-1].content.removeprefix("本轮动态状态：\n"))
        self.assertEqual(
            workspace["history_digest"][0]["evidence_index"][0]["evidence_ids"],
            [self.passages[0]["chunk_id"]],
        )

    async def test_json_context_compaction_preserves_source_ids(self) -> None:
        content = json.dumps(
            {
                "total": 24,
                "status": "error",
                "error": {"code": "SOURCE_UNAVAILABLE", "reason": "来源暂时不可用"},
                "matches": [
                    {
                        "chunk_id": f"paper-{index}:p0001:c0000",
                        "paper_id": f"paper-{index}",
                        "text": "原始片段内容 " * 200,
                    }
                    for index in range(24)
                ],
            },
            ensure_ascii=False,
        )
        compacted, saved = compact_tool_observation(content, 2500)
        decoded = json.loads(compacted)
        self.assertTrue(decoded["_context_compacted"])
        self.assertEqual(decoded["status"], "error")
        self.assertEqual(decoded["error"]["code"], "SOURCE_UNAVAILABLE")
        self.assertEqual(decoded["matches"][0]["chunk_id"], "paper-0:p0001:c0000")
        self.assertGreater(saved, 0)
        self.assertLessEqual(len(compacted), 2500)

    async def test_context_layout_keeps_stable_prefix_ahead_of_dynamic_state(
        self,
    ) -> None:
        state = {
            "scope": {"paper_ids": None, "source_mode": "local"},
            "messages": messages_to_dict([HumanMessage(content="当前问题")]),
            "evidence": {},
            "notes": {},
            "response_preference": "answer",
            "limits": {"searches": 20, "tools": 40, "models": 40},
            "search_calls": 0,
            "tool_calls": 0,
            "model_rounds": 0,
            "turn_id": "stable-prefix-test",
        }
        inventory = [
            {"paper_id": "paper-a", "title": "固定文献目录"},
        ]
        first, first_metrics = build_context(state, self.settings, inventory)
        changed = dict(state)
        changed["notes"] = {**state["notes"], "goal": "本轮更新的目标"}
        changed["search_calls"] = state["search_calls"] + 1
        changed["response_preference"] = "clarify"
        second, second_metrics = build_context(changed, self.settings, inventory)

        self.assertEqual(first[0].content, second[0].content)
        self.assertEqual(first[1].content, second[1].content)
        self.assertNotEqual(first[-1].content, second[-1].content)
        self.assertTrue(first[-1].content.startswith("本轮动态状态：\n"))
        self.assertEqual(first[-2].content, "当前问题")
        stable_workspace = json.loads(
            first[1].content.removeprefix("固定工作区数据：\n")
        )
        self.assertEqual(set(stable_workspace["papers"][0]), {"paper_id", "title"})
        self.assertNotIn("response_preference", stable_workspace)
        self.assertEqual(
            json.loads(second[-1].content.removeprefix("本轮动态状态：\n"))[
                "response_preference"
            ],
            "clarify",
        )
        self.assertEqual(
            first_metrics["prompt_layout_version"],
            "stable_prefix_dynamic_tail_v1",
        )
        self.assertGreaterEqual(
            first_metrics["raw_estimated_input_tokens"],
            first_metrics["estimated_input_tokens"],
        )
        self.assertGreaterEqual(first_metrics["estimated_token_reduction_ratio"], 0)
        self.assertEqual(
            first_metrics["stable_prefix_estimated_tokens"],
            second_metrics["stable_prefix_estimated_tokens"],
        )

    async def test_agent_import_targets_active_library_for_next_turn(self) -> None:
        download_root = self.settings.data_dir / "downloads"
        download_root.mkdir(parents=True)
        write_fixture_pdf(
            download_root / "2401.12345.pdf", ["Synthetic imported source."]
        )
        registry = KnowledgeBaseRegistry(self.settings.data_dir)
        knowledge_base = registry.create("Harness 导入测试库")
        await self.ask(
            ScriptedModel(
                action("import_downloaded_paper", arxiv_id="2401.12345"),
                AIMessage(content="论文已经加入当前知识库。"),
            ),
            knowledge_base_id=knowledge_base["id"],
        )
        self.assertEqual(
            self.client.calls[0][1]["knowledge_base_id"], knowledge_base["id"]
        )
        paper_id = registry.paper_ids(knowledge_base["id"])[0]
        self.assertEqual(self.client.calls[0][0], "import_downloaded_paper")

        await self.ask(
            ScriptedModel(
                action("get_paper", paper_id=paper_id),
                AIMessage(content="下一轮可以读取刚导入的论文。"),
            ),
            question="读取刚才导入的论文",
            knowledge_base_id=knowledge_base["id"],
        )
        self.assertEqual(self.client.calls[1][0], "get_paper")
        self.assertEqual(self.client.calls[1][1]["paper_id"], paper_id)

    async def test_context_trimming_preserves_current_tool_pairs(self) -> None:
        await self.ask(ScriptedModel(AIMessage(content="开始")))
        state = SessionStore(self.settings.data_dir).get("research")
        messages = []
        for _ in range(12):
            messages.extend(
                [
                    HumanMessage(content="旧问题" * 1000),
                    AIMessage(content="旧回答" * 1000),
                ]
            )
        pending = action("read_paper", paper_id=self.ids[0])
        messages.extend(
            [
                HumanMessage(content="当前问题"),
                pending,
                ToolMessage(
                    content="实际观察", tool_call_id=pending.tool_calls[0]["id"]
                ),
            ]
        )
        state["messages"] = messages_to_dict(messages)
        packed, metrics = build_context(
            state, replace(self.settings, max_context_characters=20000), []
        )
        self.assertGreater(metrics["omitted_turns"], 0)
        self.assertLessEqual(metrics["characters"], 20000)
        self.assertTrue(
            any(
                isinstance(message, ToolMessage)
                and message.tool_call_id == pending.tool_calls[0]["id"]
                for message in packed
            )
        )
        self.assertTrue(packed[-1].content.startswith("本轮动态状态：\n"))

    async def test_stream_and_cancel_are_recorded(self) -> None:
        class StreamModel(ScriptedModel):
            async def astream(self, messages: list) -> AsyncIterator[AIMessageChunk]:
                yield AIMessageChunk(
                    content="公开研究进度。",
                    usage_metadata={
                        "input_tokens": 1,
                        "output_tokens": 2,
                        "total_tokens": 3,
                    },
                )

        events = []

        async def sink(value: dict) -> None:
            events.append(value)

        output = await self.ask(StreamModel(), on_event=sink)
        self.assertTrue(
            any(event.get("activity") == "model_text_delta" for event in events)
        )
        self.assertEqual(output["token_usage"]["total_tokens"], 3)
        started = asyncio.Event()

        class Blocking(ScriptedModel):
            async def ainvoke(self, messages: list) -> AIMessage:
                started.set()
                await asyncio.Future()

        task = asyncio.create_task(self.ask(Blocking(), thread="cancelled"))
        await asyncio.wait_for(started.wait(), 10)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(
            SessionStore(self.settings.data_dir).get("cancelled")["status"], "paused"
        )

    async def test_truncated_tool_response_is_saved_without_execution(self) -> None:
        truncated = action("respond", message="未完成的回答片段")
        truncated.response_metadata["finish_reason"] = "length"
        truncated.additional_kwargs["reasoning_content"] = "尚未完成的合成分析。"
        truncated.usage_metadata = {
            "input_tokens": 10,
            "output_tokens": 20,
            "total_tokens": 30,
        }
        output = await self.ask(ScriptedModel(truncated))
        self.assertEqual(output["session_status"], "paused")
        self.assertEqual(output["result"]["kind"], "incomplete")
        self.assertEqual(output["tool_calls"], 0)
        self.assertEqual(output["token_usage"]["total_tokens"], 30)
        state = SessionStore(self.settings.data_dir).get("research")
        self.assertEqual([item["type"] for item in state["messages"]], ["human"])
        self.assertEqual(
            state["partial_response"]["additional_kwargs"]["reasoning_content"],
            "尚未完成的合成分析。",
        )
        trace = json.loads(Path(output["trace"]).read_text(encoding="utf-8"))
        self.assertEqual(trace["status"], "incomplete")
        recovered = await self.ask(ScriptedModel(AIMessage(content="完整回复")), None)
        self.assertEqual(recovered["session_status"], "ready")
        self.assertEqual(self.client.calls, [])
        self.assertIsNone(
            SessionStore(self.settings.data_dir).get("research").get("partial_response")
        )

    async def test_turn_token_budget_grant_resumes_same_turn(self) -> None:
        self.settings = replace(self.settings, turn_token_budget=1)
        blocked_model = ScriptedModel(AIMessage(content="不应调用"))
        paused = await self.ask(blocked_model)
        self.assertEqual(paused["result"]["reason_code"], "turn_tokens")
        self.assertEqual(blocked_model.requests, [])
        store = SessionStore(self.settings.data_dir)
        self.assertEqual(store.history("research")[0]["status"], "paused")
        store.adjust_budget("research", "tokens", 100000)
        reply = AIMessage(
            content="追加后完成。",
            usage_metadata={
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
            },
        )
        result = await self.ask(ScriptedModel(reply), None)
        self.assertEqual(result["turn_id"], paused["turn_id"])
        self.assertEqual(result["budget"]["turn_used"], 15)
        self.assertEqual(result["budget"]["session_used"], 15)
        self.assertEqual(len(store.history("research")), 1)
        self.assertEqual(store.history("research")[0]["status"], "ready")

    async def test_session_budget_spans_turns_and_can_be_extended(self) -> None:
        self.settings = replace(self.settings, session_token_budget=100000)
        first = AIMessage(
            content="第一轮完成。",
            usage_metadata={
                "input_tokens": 80000,
                "output_tokens": 100,
                "total_tokens": 80100,
            },
        )
        await self.ask(ScriptedModel(first), "第一轮")
        blocked_model = ScriptedModel()
        paused = await self.ask(blocked_model, "第二轮")
        self.assertEqual(paused["result"]["reason_code"], "session_tokens")
        self.assertEqual(blocked_model.requests, [])
        SessionStore(self.settings.data_dir).adjust_budget(
            "research", "session", 100000
        )
        second = AIMessage(
            content="第二轮完成。",
            usage_metadata={
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
            },
        )
        result = await self.ask(ScriptedModel(second), None)
        self.assertEqual(result["turn_id"], paused["turn_id"])
        self.assertEqual(result["budget"]["session_used"], 80115)

    async def test_plan_parallel_baseline(self) -> None:
        """同一批读取对比无计划路径和有依赖路径，验证实际重叠。"""
        batch = action("read_paper", paper_id=self.ids[0])
        batch.tool_calls += action("read_paper", paper_id=self.ids[1]).tool_calls
        baseline = await self.ask(
            ScriptedModel(batch, self.fact_reply()), thread="base"
        )
        self.assertEqual(baseline["tool_calls"], 3)
        initial = action(
            "manage_plan",
            action="add",
            tasks=[
                {"id": "a", "title": "阅读甲"},
                {"id": "b", "title": "阅读乙"},
                {"id": "c", "title": "比较", "after": ["a", "b"]},
            ],
        )
        finish = action("manage_plan", action="complete", task_id="a", summary="甲")
        for key in ("b", "c"):
            finish.tool_calls += action(
                "manage_plan", action="complete", task_id=key, summary="完成"
            ).tool_calls
        original = self.client.call
        second = asyncio.Event()

        async def overlap(name: str, args: dict) -> dict:
            if args["paper_id"] == self.ids[0]:
                await asyncio.wait_for(second.wait(), timeout=5)
            result = await original(name, args)
            second.set()
            return result

        planned = ScriptedModel(initial, batch, finish, self.fact_reply())
        with patch.object(self.client, "call", overlap):
            result = await self.ask(planned)
        self.assertEqual(result["tool_calls"], 7)
        self.assertEqual(result["result"]["status"], "cited")
        self.assertEqual(result["result"]["status"], baseline["result"]["status"])
        store = SessionStore(self.settings.data_dir)
        self.assertEqual(
            set(store.get("research")["evidence"]), set(store.get("base")["evidence"])
        )
        self.assertEqual(len(self.client.calls), 4)
        saved = SessionStore(self.settings.data_dir).get("research")
        self.assertEqual(saved["plan"]["c"]["summary"], "完成")

    async def test_plan_resume_keeps_completed_read(self) -> None:
        """预算暂停后保留任务结果，只执行剩余读取。"""
        self.settings = replace(self.settings, max_tool_calls=3)
        batch = action("manage_plan", action="add", tasks=[
            {"id": "a", "title": "初读"},
            {"id": "b", "title": "核对邻段", "after": ["a"]},
        ])
        batch.tool_calls += action("read_paper", paper_id=self.ids[0]).tool_calls
        batch.tool_calls += action(
            "manage_plan", action="complete", task_id="a", summary="已定位"
        ).tool_calls
        batch.tool_calls += action(
            "read_neighbors", chunk_id=self.passages[0]["chunk_id"]
        ).tool_calls
        paused = await self.ask(ScriptedModel(batch))
        self.assertEqual(paused["result"]["reason_code"], "tools")
        store = SessionStore(self.settings.data_dir)
        self.assertEqual(store.get("research")["plan"]["a"]["summary"], "已定位")
        store.adjust_budget("research", "tools", 5)
        finish = action("manage_plan", action="complete", task_id="b", summary="已核对")
        result = await self.ask(ScriptedModel(finish, self.fact_reply()), None)
        self.assertEqual(result["turn_id"], paused["turn_id"])
        self.assertEqual(result["result"]["status"], "cited")
        self.assertEqual(
            [name for name, _ in self.client.calls], ["read_paper", "read_neighbors"]
        )
        self.assertEqual(store.get("research")["plan"]["b"]["summary"], "已核对")
        await self.ask(ScriptedModel(self.fact_reply()), "继续")
        self.assertFalse(store.get("research").get("plan"))

    async def test_tool_batch_budget_keeps_unexecuted_call_for_resume(self) -> None:
        self.settings = replace(self.settings, max_tool_calls=1)
        batch = action("read_paper", paper_id=self.ids[0])
        batch.tool_calls += action(
            "read_neighbors", chunk_id=self.passages[0]["chunk_id"]
        ).tool_calls
        paused = await self.ask(ScriptedModel(batch))
        self.assertEqual(paused["result"]["reason_code"], "tools")
        self.assertEqual([name for name, _ in self.client.calls], ["read_paper"])
        SessionStore(self.settings.data_dir).adjust_budget("research", "tools", 3)
        result = await self.ask(ScriptedModel(self.fact_reply()), None)
        self.assertEqual(result["turn_id"], paused["turn_id"])
        self.assertEqual(
            [name for name, _ in self.client.calls], ["read_paper", "read_neighbors"]
        )
        self.assertEqual(result["result"]["status"], "cited")

    async def test_context_pause_can_resume_with_larger_window(self) -> None:
        self.settings = replace(self.settings, max_context_tokens=4096)
        blocked = ScriptedModel()
        paused = await self.ask(blocked, "需要记住的条件。" * 700)
        self.assertEqual(paused["result"]["reason_code"], "context")
        self.assertEqual(blocked.requests, [])
        store = SessionStore(self.settings.data_dir)
        store.adjust_budget("research", "context", 131072, replace_value=True)
        result = await self.ask(
            ScriptedModel(AIMessage(content="已保留条件并继续。")), None
        )
        self.assertEqual(result["turn_id"], paused["turn_id"])
        self.assertEqual(result["session_status"], "ready")

    async def test_generation_preferences_persist_across_turns(self) -> None:
        await self.ask(ScriptedModel(AIMessage(content="开始。")))
        store = SessionStore(self.settings.data_dir)
        store.adjust_budget("research", "output", 65536, replace_value=True)
        store.adjust_budget("research", "context", 524288, replace_value=True)
        await self.ask(ScriptedModel(AIMessage(content="继续。")), "后续消息")
        state = store.get("research")
        self.assertEqual(state["context_metrics"]["output_reserve"], 65536)
        self.assertEqual(state["context_metrics"]["input_token_limit"], 524288)

    async def test_reasoning_is_preserved_across_graph_and_next_turn(self) -> None:
        message = AIMessage(
            content="本轮完整回复。",
            additional_kwargs={"reasoning_content": "合成分析。"},
        )
        await self.ask(ScriptedModel(message))
        followup = ScriptedModel(AIMessage(content="继续讨论。"))
        await self.ask(followup, "继续")
        earlier = [item for item in followup.requests[0] if isinstance(item, AIMessage)]
        self.assertEqual(
            earlier[0].additional_kwargs["reasoning_content"], "合成分析。"
        )

    async def test_real_mcp_browsing(self) -> None:
        async with connect_library(self.settings) as client:
            payload = await client.call(
                "read_paper", {"paper_id": self.ids[0], "limit": 1}
            )
            self.assertTrue(payload["matches"])
            neighbors = await client.call(
                "read_neighbors", {"chunk_id": payload["matches"][0]["chunk_id"]}
            )
            self.assertTrue(neighbors["matches"])

    async def test_archived_evidence_can_be_cited_after_working_set_eviction(
        self,
    ) -> None:
        self.settings = replace(self.settings, max_evidence_passages=1)
        output = await self.ask(
            ScriptedModel(
                action("read_paper", paper_id=self.ids[0], limit=1),
                action("read_paper", paper_id=self.ids[1], limit=1),
                action("read_evidence", chunk_id=self.passages[0]["chunk_id"]),
                self.fact_reply(),
            )
        )
        self.assertEqual(output["result"]["status"], "cited")
        state = SessionStore(self.settings.data_dir).get("research")
        self.assertEqual(len(state["evidence"]), 1)

    async def test_hypothesis_without_document_evidence_is_explicit(self) -> None:
        output = await self.ask(
            ScriptedModel(
                action(
                    "respond",
                    hypotheses=[
                        {
                            "idea": "合成、尚未验证的假设",
                            "basis": [],
                            "experiment": "固定变量后对照",
                            "failure_condition": "没有稳定增益",
                        }
                    ],
                )
            )
        )
        self.assertEqual(output["result"]["status"], "discussion")
        self.assertIn("尚无文献依据", output["result"]["markdown"])

    async def test_invalid_new_scope_does_not_destroy_prior_session(self) -> None:
        await self.ask(
            ScriptedModel(
                action("update_research_notes", goal="应当保存的目标"),
                AIMessage(content="继续讨论"),
            )
        )
        before = SessionStore(self.settings.data_dir).get("research")
        with self.assertRaises(ValueError):
            await self.ask(ScriptedModel(), folder_id="missing-folder")
        self.assertEqual(SessionStore(self.settings.data_dir).get("research"), before)

    async def test_online_mode_hides_local_tools(self) -> None:
        model = ScriptedModel(
            action("read_paper", paper_id=self.ids[0]),
            AIMessage(content="使用在线资料模式。"),
        )
        await self.ask(model, source_mode="online")
        self.assertNotIn("read_paper", model.names)
        self.assertIn("import_downloaded_paper", model.names)
        self.assertEqual(self.client.calls, [])

    async def test_timeout_retains_unknown_usage_and_resumes_same_turn(self) -> None:
        """触发真实 wait_for 超时，不把未知用量或未完成回复当成成功。"""

        class NeverReplies(ScriptedModel):
            async def ainvoke(self, messages: list) -> AIMessage:
                await asyncio.Future()

        self.settings = replace(self.settings, request_timeout=0.01)
        with self.assertRaises(asyncio.TimeoutError):
            await self.ask(NeverReplies())
        store = SessionStore(self.settings.data_dir)
        before = store.get("research")
        self.assertEqual(before["status"], "failed")
        self.assertEqual(store.history("research")[0]["answer"], "")
        self.assertGreater(store.budget("research", before)["held_tokens"], 0)
        resumed = await self.ask(ScriptedModel(AIMessage(content="超时后恢复。")), None)
        self.assertEqual(resumed["turn_id"], before["turn_id"])
        self.assertEqual(resumed["session_status"], "ready")
        self.assertEqual(len(store.history("research")), 1)

    async def test_stream_disconnect_preserves_fragments_without_final_answer(
        self,
    ) -> None:
        """流中断后片段可追溯，但不进入成功回答档案。"""

        class Disconnects(ScriptedModel):
            async def astream(self, messages: list) -> AsyncIterator[AIMessageChunk]:
                yield AIMessageChunk(
                    content="尚未完成的片段。",
                    additional_kwargs={"reasoning_content": "服务实际返回的片段。"},
                )
                raise ConnectionError("合成 SSE 中途断流")

        with self.assertRaises(ConnectionError):
            await self.ask(Disconnects())
        store = SessionStore(self.settings.data_dir)
        before = store.get("research")
        trace = json.loads(
            (self.root / "outputs/research/trace.json").read_text("utf-8")
        )
        self.assertEqual(trace["status"], "failed")
        self.assertTrue(
            any(event["kind"] == "model.output_delta" for event in trace["timeline"])
        )
        self.assertTrue(
            any(event["kind"] == "model.reasoning_delta" for event in trace["timeline"])
        )
        self.assertEqual(store.history("research")[0]["answer"], "")
        resumed = await self.ask(
            ScriptedModel(AIMessage(content="重新生成完整回复。")), None
        )
        self.assertEqual(resumed["turn_id"], before["turn_id"])

    async def test_empty_and_malformed_responses_fail_without_tool_execution(
        self,
    ) -> None:
        """空回复和损坏的工具 JSON 都不能冒充答案或触发副作用。"""
        responses = [
            AIMessage(content=""),
            AIMessage(
                content="",
                invalid_tool_calls=[
                    {
                        "id": "broken",
                        "name": "respond",
                        "args": '{"message":',
                        "error": "Invalid JSON",
                    }
                ],
            ),
        ]
        for index, response in enumerate(responses):
            with self.subTest(response=index):
                thread = f"invalid-{index}"
                with self.assertRaisesRegex(ValueError, "空消息|JSON"):
                    await self.ask(ScriptedModel(response), thread=thread)
                store = SessionStore(self.settings.data_dir)
                before = store.get(thread)
                self.assertEqual(before["status"], "failed")
                self.assertEqual(before["tool_calls"], 0)
                self.assertEqual(store.history(thread)[0]["answer"], "")
                resumed = await self.ask(
                    ScriptedModel(AIMessage(content="恢复完成。")), None, thread=thread
                )
                self.assertEqual(resumed["turn_id"], before["turn_id"])
        self.assertEqual(self.client.calls, [])

    async def test_hard_exit_after_tool_commit_recovers_after_lease_expiry(
        self,
    ) -> None:
        """子进程不执行 finally 直接退出；租约过期后恢复实际图。"""
        process = await asyncio.to_thread(
            subprocess.run,
            [
                str(PYTHON),
                str(ROOT / "tests/failure_worker.py"),
                str(self.root),
                self.ids[0],
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
        )
        self.assertEqual(process.returncode, 73, process.stderr)
        store = SessionStore(self.settings.data_dir)
        before = store.get("hard-exit")
        self.assertEqual(before["status"], "running")
        self.assertEqual(before["messages"][-1]["type"], "tool")
        with self.assertRaisesRegex(ValueError, "正在执行"):
            store.acquire("hard-exit", "competing-owner")
        # 快进租约时钟，避免实际等待五分钟；不解除仍有效的租约。
        with patch("papertrail.sessions.time.time", return_value=time.time() + 301):
            resumed = await self.ask(
                ScriptedModel(self.fact_reply()), None, thread="hard-exit"
            )
        self.assertEqual(resumed["turn_id"], before["turn_id"])
        self.assertEqual(resumed["result"]["status"], "cited")
        self.assertEqual(self.client.calls, [])
        journal = (self.root / "outputs/hard-exit/runs").glob("*/events.jsonl")
        self.assertGreaterEqual(len(list(journal)), 2)


class SessionTests(unittest.TestCase):
    """执行权和失败输入不能破坏已保存状态。"""

    def test_lease_excludes_concurrent_writer(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as directory:
            store = SessionStore(Path(directory))
            store.acquire("session", "owner-a")
            with self.assertRaises(ValueError):
                store.acquire("session", "owner-b")
            store.save(
                "session", "owner-a", {"notes": {"goal": "真实目标"}}, release=True
            )
            state = store.acquire("session", "owner-b")
            self.assertEqual(state["notes"]["goal"], "真实目标")
            with self.assertRaises(RuntimeError):
                store.save("session", "owner-a", {})
