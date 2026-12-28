"""使用隔离 SQLite、脚本模型和进程内 FastMCP 验证本轮网页权限。"""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import ExitStack, closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
    messages_to_dict,
)

from papertrail.config import Settings
from papertrail.graph import _turn_materials
from papertrail.request_scope import InputScope
from papertrail.scholarly_server import create_scholarly_server
from papertrail.sessions import SessionStore
from papertrail.web_search import WebSearch
from tests import test_harness as harness
from tests.test_harness import ScriptedModel, action
from tests.test_message_scope import _results

URL = "https://example.test/synthetic"
OLD = "Stale material. " * 30
NEW = "New material. " * 30


def _batch(*steps: AIMessage) -> AIMessage:
    """把多项调用放在同一模型输出，保留各自的调用编号。"""
    return AIMessage(content="", tool_calls=[step.tool_calls[0] for step in steps])


class TurnWebAccessTests(unittest.IsolatedAsyncioTestCase):
    """固定输入范围，仅验证执行阶段的历史隔离和同轮恢复。"""

    async def asyncSetUp(self) -> None:
        """模拟旧网页过期后正文变化，所有读写仅发生在临时目录。"""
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
        case.settings = Settings(data_dir=case.root / "data", max_evidence_passages=1)
        case.client = harness.InProcessClient(case.settings)
        case.client.server = create_scholarly_server(case.settings)
        web = WebSearch(case.settings)
        self.extract = stack.enter_context(
            patch.object(
                WebSearch, "request", return_value={"results": [{"raw_content": OLD}]}
            )
        )
        self.old = await web.open(URL)
        with closing(web.connect()) as db, db:
            db.execute("UPDATE snapshots SET fetched=fetched-86400")
        self.extract.return_value = {"results": [{"raw_content": NEW}]}
        self.new = await web.open(URL, length=100)
        self.extract.reset_mock()
        self.lookup = stack.enter_context(
            patch.object(
                SessionStore,
                "get_evidence",
                side_effect=AssertionError("禁止回退到旧档案"),
            )
        )

    async def test_order_url_and_evidence_windows(self) -> None:
        """旧号与先于首次打开的查找均拒绝，之后允许同网址查找与分页。"""
        old, key = self.old["snapshot_id"], self.new["snapshot_id"]
        first = self.new["passage"]["chunk_id"]
        batch = _batch(
            action("open_webpage", url=URL, snapshot_id=old),
            action("find_in_webpage", snapshot_id=old, query="material"),
            action("find_in_webpage", snapshot_id=key, query="material"),
            action("open_webpage", url=URL, length=100),
            action("open_webpage", url=URL + "/other", snapshot_id=key),
            action("find_in_webpage", snapshot_id=key, query="material"),
            action("open_webpage", url=URL, snapshot_id=key, start=100, length=100),
            action("read_evidence", chunk_id=self.old["passage"]["chunk_id"]),
            action("read_evidence", chunk_id=first, start=5, length=100),
        )
        model = ScriptedModel(batch, AIMessage(content="完成"))
        await self.case.ask(model, f"查阅旧编号 {old}", source_mode="online")
        results = _results(model.requests[-1], batch)
        self.assertEqual(
            [i for i, result in enumerate(results) if "error" in result],
            [0, 1, 2, 4, 7],
        )
        self.assertIn("原网址", results[0]["error"])
        self.assertEqual(results[3]["snapshot_id"], key)
        self.assertTrue(results[5]["positions"])
        self.assertEqual(results[6]["passage"]["text"], NEW[100:200])
        self.assertEqual(results[8]["evidence"]["text"], NEW[5:100])
        self.assertNotIn("Stale material", str(model.requests))
        self.assertEqual(
            [name for name, _ in self.case.client.calls],
            ["open_webpage", "find_in_webpage", "open_webpage"],
        )
        self.lookup.assert_not_called()
        self.extract.assert_not_awaited()

    async def test_resume_with_same_snapshot(self) -> None:
        """恢复预算后继续同一轮的第二页，引用已移出热缓存的第一页。"""
        case = self.case
        case.settings = replace(case.settings, max_model_rounds=1)
        first = await case.ask(
            ScriptedModel(action("open_webpage", url=URL, length=100)),
            source_mode="online",
        )
        self.assertEqual(first["session_status"], "paused")
        SessionStore(case.settings.data_dir).adjust_budget("research", "models", 5)
        key = self.new["snapshot_id"]
        page = action("open_webpage", url=URL, snapshot_id=key, start=100)
        citation = {"chunk_id": self.new["passage"]["chunk_id"], "quote": NEW[:50]}
        model = ScriptedModel(
            page,
            action(
                "respond",
                message="已核对。",
                facts=[{"text": "来自新正文。", "citations": [citation]}],
            ),
        )
        output = await case.ask(model, None, source_mode="online")
        self.assertEqual(first["turn_id"], output["turn_id"])
        self.assertEqual(output["result"]["status"], "cited")
        self.assertEqual(
            _results(model.requests[-1], page)[0]["passage"]["text"], NEW[100:]
        )
        self.assertEqual(len(case.client.calls), 2)
        self.lookup.assert_not_called()

    async def test_wrong_source_is_hidden(self) -> None:
        """错配正文不得进入下一包，也不能授予随后的查找权限。"""
        batch = _batch(
            action("open_webpage", url=URL + "/other"),
            action(
                "find_in_webpage", snapshot_id=self.old["snapshot_id"], query="material"
            ),
        )
        model = ScriptedModel(batch, AIMessage(content="完成"))
        with (
            patch.object(self.case.client, "call", return_value=self.old) as remote,
            patch.object(SessionStore, "save_evidence") as archive,
        ):
            await self.case.ask(model, source_mode="online")
        archive.assert_not_called()
        remote.assert_awaited_once()
        self.assertNotIn("Stale material", str(model.requests))
        self.assertEqual(
            ["error" in row for row in _results(model.requests[-1], batch)],
            [True, True],
        )

    async def test_normal_and_message_only(self) -> None:
        """普通轮仍能按编号查看固定版本，仅本条消息轮完全禁止网页。"""
        for scope in [InputScope.NORMAL, InputScope.MESSAGE_ONLY]:
            self.access.return_value = scope
            step = action("open_webpage", url=URL, snapshot_id=self.old["snapshot_id"])
            model = ScriptedModel(step, AIMessage(content="完成"))
            await self.case.ask(model, source_mode="online")
            self.assertEqual(
                "Stale material" in str(model.requests), scope is InputScope.NORMAL
            )
        self.assertEqual(len(self.case.client.calls), 1)

    async def test_only_valid_receipts_authorize(self) -> None:
        """错误、重复、缺少提议或错配的回执一律不能引入可回读材料。"""
        step = action("open_webpage", url=URL, length=100)
        receipt = ToolMessage(
            content=json.dumps(self.new),
            name="open_webpage",
            tool_call_id=step.tool_calls[0]["id"],
        )
        human = HumanMessage(content="本轮")
        invalid = [
            {**self.new, "matches": [self.old["passage"]]},
            {
                **self.new,
                "passage": {**self.new["passage"], "source_url": URL + "/other"},
            },
            {
                **self.new,
                "passage": {**self.new["passage"], "chunk_id": "web:unknown:0-10"},
            },
            {**self.new, "next_start": 0},
            {**self.new, "isError": True},
            {**self.new, "snapshot_id": "other"},
            {**self.new, "error": "失败"},
        ]
        for messages in [
            [receipt],
            [step, receipt, human],
            [_batch(step, step), receipt],
            [step, receipt, receipt],
            [step, receipt.model_copy(update={"status": "error"})],
            [step, receipt.model_copy(update={"name": "read_passage"})],
            [step, receipt.model_copy(update={"content": "{"})],
            *(
                [step, receipt.model_copy(update={"content": json.dumps(row)})]
                for row in invalid
            ),
        ]:
            with self.subTest(messages=messages):
                self.assertEqual(
                    _turn_materials(
                        {
                            "messages": messages_to_dict([human, *messages]),
                            "scope": {"paper_ids": None},
                        }
                    ),
                    ({}, {}),
                )

    async def test_latest_local_receipt_wins(self) -> None:
        """同编号多次取得后只回读本轮最新合法内容，忽略会话旧值。"""
        messages = [HumanMessage(content="本轮")]
        for text in ["first", "last"]:
            step = action("read_passage", chunk_id="x")
            payload = {"passage": {"chunk_id": "x", "text": text, "paper_id": "p"}}
            messages.extend(
                [
                    step,
                    ToolMessage(
                        name="read_passage",
                        tool_call_id=step.tool_calls[0]["id"],
                        content=json.dumps(payload),
                    ),
                ]
            )
        evidence, _ = _turn_materials(
            {
                "messages": messages_to_dict(messages),
                "scope": {"paper_ids": None},
                "evidence": {"x": {"text": "old"}},
            }
        )
        self.assertEqual(evidence["x"]["text"], "last")
