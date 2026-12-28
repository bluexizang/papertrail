"""故障注入检查本地文献回执、并行批次、恢复和引用。"""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage

from papertrail.config import Settings
from papertrail.library import PaperLibrary
from papertrail.local_receipts import check_local_receipt
from papertrail.mcp_client import LibraryClient
from papertrail.request_scope import InputScope
from papertrail.sessions import SessionStore
from tests import test_harness as harness
from tests.test_harness import ScriptedModel, action
from tests.test_message_scope import _results

FOREIGN = "PT_OUTSIDE_9205"


class LocalReceiptTests(unittest.IsolatedAsyncioTestCase):
    """用真实临时索引和图验证读取边界，固定请求范围，不依赖分类器。"""

    async def asyncSetUp(self) -> None:
        """创建两份独立合成文献，以同一套工具执行成功对照和故障注入。"""
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(
            patch("socket.socket.connect", side_effect=AssertionError("禁止联网"))
        )
        self.access = stack.enter_context(
            patch(
                "papertrail.project_visibility.input_scope",
                return_value=InputScope.NO_MEMORY,
            )
        )
        self.case = case = harness.HarnessTests()
        case.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        case.settings = Settings(data_dir=case.root / "data")
        library = PaperLibrary(case.settings)
        case.ids, case.passages = [], []
        try:
            for tag in ["PT_INSIDE_4472", FOREIGN]:
                path = case.root / (tag + ".txt")
                path.write_text(
                    (tag + " uses synthetic source labels for comparison.\n") * 50,
                    encoding="utf8",
                )
                key = library.ingest(path, keyword_only=True)["paper_id"]
                case.ids.append(key)
                case.passages.append(library.read_paper(key)["matches"][0])
        finally:
            library.close()
        case.client = harness.InProcessClient(case.settings)
        self.a, self.b = case.passages
        self.store = SessionStore(case.settings.data_dir)
        self.read = action("read_passage", chunk_id=self.a["chunk_id"])

    async def test_bad_receipt_has_no_body_or_archive(self) -> None:
        """错库、错误附载及冒充在线来源都不能进入模型、轨迹或证据表。"""
        for index, payload in enumerate(
            [
                {"passage": self.b},
                {"error": "failed", "passage": {**self.a, "text": FOREIGN}},
                {
                    "passage": {
                        **self.b,
                        "source_url": "https://example.test/",
                        "evidence_level": "abstract",
                    }
                },
                {
                    "passage": {
                        **self.a,
                        "source_url": "https://example.test/",
                        "text": FOREIGN,
                    }
                },
                {"passage": self.a, "matches": [self.b]},
            ]
        ):
            with self.subTest(index=index):
                thread = f"case{index}"
                self.access.return_value = (
                    InputScope.NORMAL if index == 0 else InputScope.NO_MEMORY
                )
                model = ScriptedModel(self.read, AIMessage(content="没有有效回执"))
                with patch.object(self.case.client, "call", return_value=payload):
                    output = await self.case.ask(
                        model, thread=thread, paper_ids=self.case.ids[:1]
                    )
                self.assertIn("error", _results(model.requests[1], self.read)[0])
                self.assertNotIn(FOREIGN, str(model.requests))
                self.assertNotIn(
                    FOREIGN, Path(output["trace"]).read_text(encoding="utf8")
                )
                state = self.store.get(thread)
                self.assertFalse(state["evidence"])
                for item in [self.a, self.b]:
                    self.assertIsNone(
                        self.store.get_evidence(
                            thread, state["scope_id"], item["chunk_id"]
                        )
                    )

    async def test_parallel_partial_failure_and_manual_resume(self) -> None:
        """错误回执和超时均保留同批成功项，手动恢复不会重放成功请求。"""
        case = self.case
        case.settings = replace(case.settings, max_model_rounds=1)
        original = case.client.call
        for fault in ("foreign", "timeout"):
            with self.subTest(fault=fault):

                async def inject(name: str, args: dict[str, Any]) -> dict[str, Any]:
                    if name != "read_passage":
                        return await original(name, args)
                    if fault == "timeout":
                        session = AsyncMock()
                        session.call_tool.side_effect = asyncio.TimeoutError
                        return await LibraryClient(session, timeout=2).call(name, args)
                    return {"passage": self.b}

                batch = AIMessage(
                    content="",
                    tool_calls=[
                        self.read.tool_calls[0],
                        action("read_paper", paper_id=case.ids[0]).tool_calls[0],
                    ],
                )
                with patch.object(case.client, "call", side_effect=inject) as remote:
                    first = await case.ask(
                        ScriptedModel(batch), thread=fault, paper_ids=case.ids[:1]
                    )
                    self.assertEqual(first["session_status"], "paused")
                    self.store.adjust_budget(fault, "models", 5)
                    model = ScriptedModel(case.fact_reply())
                    result = await case.ask(model, None, thread=fault)
                    self.assertEqual(remote.await_count, 2)
                self.assertEqual(first["turn_id"], result["turn_id"])
                self.assertEqual(result["result"]["status"], "cited")
                bad, good = _results(model.requests[0], batch)
                self.assertIn("error", bad)
                if fault == "timeout":
                    self.assertTrue(bad["replan_required"])
                self.assertEqual(good["matches"][0]["chunk_id"], self.a["chunk_id"])
                self.assertNotIn(FOREIGN, str(model.requests))
                self.assertNotIn(
                    FOREIGN, Path(first["trace"]).read_text(encoding="utf8")
                )

    async def test_preexisting_checkpoint_is_rechecked(self) -> None:
        """模拟旧版已保存的错误回执，确认恢复时禁止回读和引用。"""
        case = self.case
        case.settings = replace(case.settings, max_model_rounds=1)
        old = {
            **self.b,
            "source_url": "https://example.test/",
            "evidence_level": "abstract",
        }
        with (
            patch("papertrail.tools.check_local_receipt"),
            patch.object(case.client, "call", return_value={"passage": old}),
        ):
            first = await case.ask(ScriptedModel(self.read), paper_ids=case.ids[:1])
        self.assertEqual(first["session_status"], "paused")
        self.assertIn(FOREIGN, str(self.store.get("research")["messages"]))
        self.store.adjust_budget("research", "models", 5)
        reread = action("read_evidence", chunk_id=self.b["chunk_id"])
        proposal = action(
            "respond",
            facts=[
                {
                    "text": "合成结论",
                    "citations": [
                        {
                            "chunk_id": self.b["chunk_id"],
                            "quote": "uses synthetic source labels",
                        }
                    ],
                }
            ],
        )
        model = ScriptedModel(reread, proposal, action("respond", message="证据不足"))
        with patch.object(
            SessionStore, "get_evidence", side_effect=AssertionError("不能回退")
        ):
            result = await case.ask(model, None)
        self.assertEqual(result["turn_id"], first["turn_id"])
        self.assertNotIn(FOREIGN, str(model.requests))
        self.assertIn("error", _results(model.requests[1], reread)[0])
        self.assertEqual(
            _results(model.requests[2], proposal)[0]["status"], "needs_revision"
        )
        self.assertNotEqual(result["result"]["status"], "cited")

    async def test_request_is_narrower_than_scope(self) -> None:
        """即使两份文献均可用，工具也必须按本次指定的子集返回。"""
        ids = self.case.ids
        for name, args, payload in [
            ("read_paper", {"paper_id": ids[0]}, {"matches": [self.a, self.a]}),
            (
                "search_passages",
                {"paper_ids": ids[:1]},
                {
                    "matches": [self.a],
                    "diagnostics": {
                        "keyword_candidates": [{"chunk_id": self.b["chunk_id"]}]
                    },
                },
            ),
            ("read_passage", {"chunk_id": self.a["chunk_id"]}, {"passage": self.b}),
            (
                "read_neighbors",
                {"chunk_id": self.a["chunk_id"]},
                {"matches": [self.a, self.b]},
            ),
            ("search_passages", {"paper_ids": ids[:1]}, {"matches": [self.b]}),
            ("list_papers", {"paper_ids": []}, {"papers": [self.a]}),
            ("read_paper", {"paper_id": ids[0]}, {"matches": None}),
            ("get_paper", {"paper_id": ids[0]}, {"paper": {"paper_id": ids[1]}}),
            (
                "read_full_papers",
                {"paper_ids": ids[:1]},
                {"papers": [{"paper_id": ids[0]}], "matches": [self.a, self.b]},
            ),
            (
                "list_figures",
                {"paper_id": ids[0]},
                {"paper_id": ids[0], "figures": [{"paper_id": ids[1]}]},
            ),
            (
                "view_pdf_page",
                {"paper_id": ids[0], "page": 1},
                {
                    "passage": {
                        **self.a,
                        "evidence_level": "page_image",
                        "image_file": "wrong.png",
                    }
                },
            ),
        ]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                check_local_receipt(name, args, payload, ids)
