"""通过真实 MCP 子进程验证图执行、预算和检查点恢复。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from papertrail.agent import build_research_graph
from papertrail.config import ROOT, Settings
from papertrail.library import PaperLibrary
from papertrail.mcp_client import connect_library
from tests.helpers import ReplayModel, write_fixture_pdf


class WorkflowTests(unittest.IsolatedAsyncioTestCase):
    """云端模型用回放替身，MCP 与存储全部执行真实代码。"""

    async def asyncSetUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.root = Path(self.temporary.name)
        self.settings = Settings(data_dir=self.root / "data", max_model_rounds=2)
        source = self.root / "fixture.pdf"
        write_fixture_pdf(
            source, ["Synthetic fixture. Domain alignment uses source labels only."]
        )
        library = PaperLibrary(self.settings)
        library.ingest(source, keyword_only=True)
        library.close()
        self.initial = {
            "question": "alignment",
            "paper_ids": None,
            "messages": [],
            "evidence": {},
            "model_rounds": 0,
            "retrieval_rounds": 0,
            "events": [],
            "draft": {},
            "result": {},
        }

    async def asyncTearDown(self) -> None:
        self.temporary.cleanup()

    async def test_real_mcp_discovery_and_tool_error(self) -> None:
        async with connect_library(self.settings) as client:
            tools = await client.tools()
            self.assertEqual(
                {tool.name for tool in tools},
                {
                    "list_papers",
                    "search_passages",
                    "read_passage",
                    "get_paper",
                },
            )
            response = await client.call(
                "search_passages", {"query": "alignment", "mode": "keyword"}
            )
            self.assertTrue(response["matches"])
            with self.assertRaises(ValueError):
                await client.call("read_passage", {"chunk_id": "missing"})

    async def test_graph_calls_real_mcp_and_validates_report(self) -> None:
        async with connect_library(self.settings) as client:
            model = ReplayModel()
            graph = build_research_graph(
                self.settings, client, await client.tools(), model
            ).compile()
            state = await graph.ainvoke(self.initial)
            self.assertEqual(state["result"]["status"], "cited")
            self.assertIn(
                "read_passage", [event.get("tool") for event in state["events"]]
            )
            self.assertEqual(state["model_rounds"], 2)

    async def test_tool_loop_stops_at_configured_budget(self) -> None:
        async with connect_library(self.settings) as client:
            model = ReplayModel(repeat_tools=True)
            graph = build_research_graph(
                self.settings, client, await client.tools(), model
            ).compile()
            state = await graph.ainvoke(self.initial)
            self.assertEqual(state["model_rounds"], 2)
            self.assertEqual(state["retrieval_rounds"], 2)
            self.assertTrue(
                any(event.get("status") == "rejected" for event in state["events"])
            )

    async def test_selected_papers_each_contribute_initial_evidence(self) -> None:
        source = self.root / "second.pdf"
        write_fixture_pdf(
            source, ["Synthetic second fixture. Alignment uses different labels."]
        )
        library = PaperLibrary(self.settings)
        library.ingest(source, keyword_only=True)
        selected = [paper["paper_id"] for paper in library.list_papers()]
        library.close()
        initial = {**self.initial, "paper_ids": selected}
        async with connect_library(self.settings) as client:
            model = ReplayModel()
            graph = build_research_graph(
                self.settings,
                client,
                await client.tools(),
                model,
            ).compile()
            state = await graph.ainvoke(initial)
            papers = {item["paper_id"] for item in state["evidence"].values()}
            self.assertEqual(papers, set(selected))

    async def test_checkpoint_resumes_failed_report_without_retrieval(self) -> None:
        configuration = {"configurable": {"thread_id": "offline-recovery"}}
        model = ReplayModel(fail_report_once=True)
        database = self.root / "checkpoints.sqlite3"
        async with connect_library(self.settings) as client:
            tools = await client.tools()
            async with AsyncSqliteSaver.from_conn_string(str(database)) as saver:
                graph = build_research_graph(
                    self.settings, client, tools, model
                ).compile(checkpointer=saver)
                with self.assertRaises(ConnectionError):
                    await graph.ainvoke(self.initial, configuration)
        research_calls = model.calls
        # 关闭数据库与 MCP 后重建图，验证持久化而非内存恢复。
        async with connect_library(self.settings) as client:
            async with AsyncSqliteSaver.from_conn_string(str(database)) as saver:
                graph = build_research_graph(
                    self.settings, client, await client.tools(), model
                ).compile(checkpointer=saver)
                state = await graph.ainvoke(None, configuration)
                self.assertEqual(state["result"]["status"], "cited")
                self.assertEqual(model.calls, research_calls)

    async def test_large_folder_scope_keeps_initial_retrieval_bounded(self) -> None:
        library = PaperLibrary(self.settings)
        for index in range(6):
            path = self.root / f"source-{index}.txt"
            path.write_text(
                f"Synthetic alignment document number {index}.", encoding="utf-8"
            )
            library.ingest(path, keyword_only=True)
        selected = [paper["paper_id"] for paper in library.list_papers()]
        library.close()
        async with connect_library(self.settings) as client:
            graph = build_research_graph(
                self.settings, client, await client.tools(), ReplayModel()
            ).compile()
            state = await graph.ainvoke(
                {**self.initial, "paper_ids": selected, "collection_scope": True}
            )
        self.assertEqual(sum(e["node"] == "retrieve" for e in state["events"]), 1)
        self.assertLessEqual(len(state["evidence"]), 5)
        self.assertTrue(
            all(p["paper_id"] in selected for p in state["evidence"].values())
        )

    async def test_model_inventory_is_limited_to_selected_sources(self) -> None:
        library = PaperLibrary(self.settings)
        selected = [library.list_papers()[0]["paper_id"]]
        other = self.root / "outside.txt"
        other.write_text(
            "Other folder metadata must stay outside this scope.", encoding="utf-8"
        )
        library.ingest(other, keyword_only=True)
        library.close()
        inventory = {}

        class InventoryRunnable:
            async def ainvoke(self, messages: list) -> AIMessage:
                if len(messages) == 2:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "list_papers",
                                "args": {},
                                "id": "inventory",
                                "type": "tool_call",
                            }
                        ],
                    )
                inventory.update(json.loads(messages[-1].content))
                return AIMessage(content="已查阅当前范围的资料清单。")

        model = ReplayModel()
        model.bind_tools = lambda tools: InventoryRunnable()
        async with connect_library(self.settings) as client:
            graph = build_research_graph(
                self.settings, client, await client.tools(), model
            ).compile()
            await graph.ainvoke({**self.initial, "paper_ids": selected})
        self.assertEqual(inventory["total"], 1)
        self.assertEqual(inventory["papers"][0]["paper_id"], selected[0])

    async def test_overlong_model_quote_gets_one_bounded_repair(self) -> None:
        async with connect_library(self.settings) as client:
            model = ReplayModel(invalid_reports=1)
            graph = build_research_graph(
                self.settings,
                client,
                await client.tools(),
                model,
            ).compile()
            state = await graph.ainvoke(self.initial)
            self.assertEqual(state["result"]["status"], "cited")
            self.assertEqual(model.report_calls, 2)
            self.assertTrue(
                any(
                    event.get("status") == "invalid_output" for event in state["events"]
                )
            )

    async def test_invalid_model_output_stops_after_two_attempts(self) -> None:
        async with connect_library(self.settings) as client:
            model = ReplayModel(invalid_reports=9)
            graph = build_research_graph(
                self.settings,
                client,
                await client.tools(),
                model,
            ).compile()
            with self.assertRaises(ValueError):
                await graph.ainvoke(self.initial)
            self.assertEqual(model.report_calls, 2)

    async def test_online_only_rejects_model_attempt_to_read_local_library(
        self,
    ) -> None:
        client = AsyncMock()
        client.call.return_value = {
            "papers": [
                {
                    "source_id": "arxiv:2401.12345v1",
                    "title": "Synthetic online fixture",
                    "abstract": "Synthetic online abstract with original evidence.",
                    "source_url": "https://arxiv.org/abs/2401.12345v1",
                    "evidence_level": "abstract",
                }
            ]
        }
        async with connect_library(self.settings) as local:
            graph = build_research_graph(
                self.settings,
                client,
                await local.tools(),
                ReplayModel(repeat_tools=True),
            ).compile()
            state = await graph.ainvoke({**self.initial, "source_mode": "online"})
        self.assertEqual(client.call.await_count, 1)
        self.assertEqual(client.call.await_args.args[0], "search_papers")
        self.assertTrue(
            all(item["page"] is None for item in state["evidence"].values())
        )
        self.assertTrue(any(e.get("status") == "rejected" for e in state["events"]))
