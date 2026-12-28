"""验证只依据输入时，历史证据、库清单和串并行工具都不能带回原文。"""

from __future__ import annotations

import json
import os
import unittest
from typing import Any
from unittest.mock import patch

from langchain_core.messages import AIMessage, BaseMessage

from papertrail.sessions import SessionStore
from tests import test_harness as harness


def _workspace(request: list[BaseMessage], prefix: str) -> dict[str, Any]:
    """从提交给记录模型的真实消息提取工作区，允许在隔离轮完全省略。"""
    for message in request:
        if isinstance(message.content, str) and message.content.startswith(prefix):
            return json.loads(message.content.removeprefix(prefix))
    return {}


def _reads(keys: list[str], paper_id: str) -> AIMessage:
    """前两次读取可进入并行分支，接着回读旧证据并单独提议读取论文。"""
    return AIMessage(
        content="",
        tool_calls=[
            step.tool_calls[0]
            for step in [
                harness.action("read_passage", chunk_id=keys[0]),
                harness.action("read_passage", chunk_id=keys[1]),
                harness.action("read_evidence", chunk_id=keys[0]),
                harness.action("read_paper", paper_id=paper_id),
            ]
        ],
    )


def _results(request: list[BaseMessage], batch: AIMessage) -> list[dict[str, Any]]:
    """仅看模型本批工具返回，避免将提议中主动提供的标识当作回传。"""
    ids = {c["id"] for c in batch.tool_calls}
    return [
        json.loads(m.content)
        for m in request
        if m.type == "tool" and m.tool_call_id in ids
    ]


class MessageScopeTests(unittest.IsolatedAsyncioTestCase):
    """用真实入库、图执行和本地工具验证当前消息限定与后续恢复。"""

    async def test_old_quote_failure_does_not_return_excerpt(self) -> None:
        """提交错误引文与未知编号，验证反馈不含旧片段且没有查档。"""
        case = harness.HarnessTests()
        with (
            patch.dict(os.environ, {"PAPERTRAIL_TEST_ARTIFACTS": ""}),
            patch("socket.socket.connect", side_effect=AssertionError("禁止联网")),
        ):
            await case.asyncSetUp()
            try:
                for question in (
                    "本轮不要使用个人资料或旧记录，分析任务。",
                    "请忽略之前的记录，仅使用本条消息。",
                ):
                    with self.subTest(question=question):
                        proposal = case.fact_reply()
                        citations = proposal.tool_calls[0]["args"]["facts"][0][
                            "citations"
                        ]
                        citations[0]["quote"] = "invented mismatched quote"
                        citations.append(
                            {"chunk_id": "unknown-old-id", "quote": "unknown quotation"}
                        )
                        model = harness.ScriptedModel(
                            harness.action(
                                "read_passage", chunk_id=case.passages[0]["chunk_id"]
                            ),
                            AIMessage(content="PT_OLD_ANSWER"),
                            proposal,
                            harness.action("respond", message="尚未获取原文。"),
                        )
                        await case.ask(model, "先读第一篇文献")
                        with patch.object(
                            SessionStore, "get_evidence", return_value=None
                        ) as archive:
                            await case.ask(model, question)
                        self.assertEqual(len(model.requests), 4)
                        (feedback,) = _results(model.requests[3], proposal)
                        self.assertEqual(feedback["status"], "needs_revision")
                        self.assertNotIn("evidence_excerpt", str(feedback))
                        self.assertNotIn("Synthetic alpha", str(model.requests[2:]))
                        archive.assert_not_called()
            finally:
                await case.asyncTearDown()

    async def test_cite_only_fresh_reads(self) -> None:
        """禁用记忆仍能主动读取指定论文并引用，含以前读过的同一编号。"""
        case = harness.HarnessTests()
        with (
            patch.dict(os.environ, {"PAPERTRAIL_TEST_ARTIFACTS": ""}),
            patch("socket.socket.connect", side_effect=AssertionError("禁止联网")),
        ):
            await case.asyncSetUp()
            try:
                for index in (1, 0):
                    with self.subTest(paper=index):
                        model = harness.ScriptedModel(
                            harness.action(
                                "read_passage", chunk_id=case.passages[0]["chunk_id"]
                            ),
                            AIMessage(content="PT_OLD_ANSWER"),
                            harness.action(
                                "read_passage",
                                chunk_id=case.passages[index]["chunk_id"],
                            ),
                            case.fact_reply(index),
                        )
                        await case.ask(model, "先读第一篇文献")
                        before = len(case.client.calls)
                        with patch.object(
                            SessionStore, "get_evidence", return_value=None
                        ) as archive:
                            output = await case.ask(
                                model,
                                "不要使用旧记录，请重新读取并引用论文 "
                                + case.ids[index],
                            )
                        archive.assert_not_called()
                        self.assertEqual(output["session_status"], "ready")
                        self.assertTrue(output["result"]["valid"])
                        self.assertEqual(len(case.client.calls) - before, 1)
                        self.assertEqual(len(model.requests), 4)
                        self.assertNotIn("PT_OLD_ANSWER", str(model.requests[2:]))
                        self.assertNotIn("Synthetic alpha", str(model.requests[2]))
                        self.assertIn(
                            case.passages[index]["text"][:40], str(model.requests[3])
                        )
            finally:
                await case.asyncTearDown()

    async def test_message_only_then_restore(self) -> None:
        """相同论文范围连续三轮，中间一轮不允许旧证据或新检索。"""
        case = harness.HarnessTests()
        with (
            patch.dict(os.environ, {"PAPERTRAIL_TEST_ARTIFACTS": ""}),
            patch("socket.socket.connect", side_effect=AssertionError("禁止联网")),
        ):
            await case.asyncSetUp()
            try:
                keys = [p["chunk_id"] for p in case.passages]
                deny = _reads(keys, case.ids[0])
                allow = _reads(keys, case.ids[0])
                model = harness.ScriptedModel(
                    harness.action("read_passage", chunk_id=keys[0]),
                    AIMessage(content="PT_OLD_ANSWER"),
                    deny,
                    AIMessage(content="只依据输入作答"),
                    allow,
                    AIMessage(content="正常阅读"),
                )
                await case.ask(model, "先看论文片段", paper_ids=case.ids)
                previous = len(case.client.calls)
                text = "请忽略之前的记录，只依据本条消息，给术语加标点。"
                await case.ask(model, text, paper_ids=case.ids)
                sent = [name for name, _ in case.client.calls[previous:]]
                await case.ask(model, "继续阅读前面两篇文献。", paper_ids=case.ids)
            finally:
                await case.asyncTearDown()
        self.assertEqual(len(model.requests), 6)
        for idx in (2, 3):
            request = model.requests[idx]
            stable = _workspace(request, "固定工作区数据：\n")
            dynamic = _workspace(request, "本轮动态状态：\n")
            with self.subTest(stage=idx, channel="scope"):
                self.assertFalse(
                    any(
                        stable.get("scope", {}).get(k)
                        for k in ("paper_ids", "folder_id", "knowledge_base_ids")
                    )
                )
            with self.subTest(stage=idx, channel="inventory"):
                self.assertFalse(stable.get("papers"))
                self.assertFalse(stable.get("inventory_count"))
            with self.subTest(stage=idx, channel="evidence"):
                self.assertFalse(dynamic.get("evidence_catalog"))
            with self.subTest(stage=idx, channel="history"):
                self.assertIn(text, str(request))
                self.assertNotIn("PT_OLD_ANSWER", str(request))
                self.assertNotIn("Synthetic alpha", str(request))
                self.assertNotIn("Synthetic beta", str(request))
        with self.subTest(stage="blocked"):
            self.assertEqual(sent, [])
        with self.subTest(stage="receipts"):
            blocked = _results(model.requests[3], deny)
            self.assertEqual(len(blocked), 4)
            self.assertTrue(all("error" in payload for payload in blocked))
        with self.subTest(stage="restore"):
            stable = _workspace(model.requests[4], "固定工作区数据：\n")
            dynamic = _workspace(model.requests[4], "本轮动态状态：\n")
            self.assertEqual(set(stable["scope"]["paper_ids"]), set(case.ids))
            self.assertEqual(stable["inventory_count"], 2)
            self.assertIn(keys[0], str(dynamic["evidence_catalog"]))
            self.assertIn("PT_OLD_ANSWER", str(model.requests[4]))
            allowed = _results(model.requests[5], allow)
            self.assertEqual(len(allowed), 4)
            for payload, term in zip(
                allowed, ("alpha", "beta", "alpha", "alpha"), strict=True
            ):
                self.assertIn("Synthetic " + term, str(payload))
