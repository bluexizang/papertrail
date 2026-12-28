"""核对模型用量、工具回执与已过期执行者的恢复边界。"""

from __future__ import annotations

import asyncio
import unittest
from contextlib import closing
from typing import Any, AsyncIterator
from unittest.mock import patch

from langchain_core.messages import AIMessage, AIMessageChunk

from papertrail.graph import pending_calls
from papertrail.sessions import SessionStore
from tests import test_harness as harness


class DispatchReceiptTests(unittest.IsolatedAsyncioTestCase):
    """通过真实图与临时 SQLite 核对回调异常后的业务状态。"""

    async def asyncSetUp(self) -> None:
        """准备禁用外联的临时资料库和模型替身。"""
        guard = patch("socket.socket.connect", side_effect=AssertionError("禁止外联"))
        guard.start()
        self.addCleanup(guard.stop)
        self.case = harness.HarnessTests()
        await self.case.asyncSetUp()
        self.addCleanup(self.case.temporary.cleanup)
        self.store = SessionStore(self.case.settings.data_dir)
        self.proposal = harness.action(
            "find_in_paper", paper_id=self.case.ids[0], query="a"
        )
        self.proposal.usage_metadata = {
            "input_tokens": 2,
            "output_tokens": 1,
            "total_tokens": 3,
        }

    def expire(self) -> None:
        """让旧租约到期，保持原执行者标识不变。"""
        with closing(self.store.connect()) as db, db:
            db.execute("UPDATE sessions SET lease_until=0 WHERE id='research'")

    def check_settled(self) -> dict[str, Any]:
        """核对已知用量和会话内累计用量，并确认已释放租约。"""
        state = self.store.get("research")
        with closing(self.store.connect()) as db:
            rows = db.execute("SELECT status,total_tokens FROM model_requests")
            self.assertEqual([tuple(row) for row in rows], [("settled", 3)])
            row = db.execute(
                "SELECT owner,lease_until FROM sessions WHERE id='research'"
            ).fetchone()
            self.assertEqual(tuple(row), (None, 0))
        self.assertEqual(state["token_usage"], self.proposal.usage_metadata)
        self.assertEqual(self.store.budget("research", state)["held_tokens"], 0)
        return state

    async def test_invalid_tool_json_settles_usage(self) -> None:
        """损坏的提议不执行，已返回的用量仍需精确结算。"""
        self.proposal.invalid_tool_calls = [
            {"name": "respond", "args": "{", "id": "bad", "error": "JSON"}
        ]
        with self.assertRaisesRegex(ValueError, "JSON"):
            await self.case.ask(harness.ScriptedModel(self.proposal))
        state = self.check_settled()
        self.assertEqual(pending_calls(state), [])
        self.assertEqual(self.case.client.calls, [])

    async def test_stream_tail_failure_settles_complete_usage(self) -> None:
        """流已完整结束，发布最后一段短文本失败仍有完整用量。"""
        usage = self.proposal.usage_metadata

        class Stream(harness.ScriptedModel):
            async def astream(
                self, messages: list[Any]
            ) -> AsyncIterator[AIMessageChunk]:
                yield AIMessageChunk(content="合成回复", usage_metadata=usage)

        async def fail(event: dict[str, Any]) -> None:
            if event["activity"] == "model_text_delta":
                raise RuntimeError("流式通知失败")

        with self.assertRaisesRegex(RuntimeError, "流式通知失败"):
            await self.case.ask(Stream(), on_event=fail)
        self.check_settled()

    async def test_stream_disconnect_keeps_unknown(self) -> None:
        """中途断流不能将局部用量误当最终结算。"""
        usage = self.proposal.usage_metadata

        class Stream(harness.ScriptedModel):
            async def astream(
                self, messages: list[Any]
            ) -> AsyncIterator[AIMessageChunk]:
                yield AIMessageChunk(content="仅有片段", usage_metadata=usage)
                raise ConnectionError("流式中断")

        with self.assertRaisesRegex(ConnectionError, "流式中断"):
            await self.case.ask(Stream())
        with closing(self.store.connect()) as db:
            row = db.execute(
                "SELECT status,total_tokens FROM model_requests"
            ).fetchone()
            self.assertEqual(tuple(row), ("unknown", 0))
        state = self.store.get("research")
        self.assertGreater(self.store.budget("research", state)["held_tokens"], 0)

    async def test_model_callback_failure_preserves_proposal(self) -> None:
        """通知失败后同轮从待执行的提议继续，避免再次向模型索取提议。"""

        async def fail(event: dict[str, Any]) -> None:
            if event["activity"] == "model_finished":
                raise RuntimeError("模型通知失败")

        with self.assertRaisesRegex(RuntimeError, "模型通知失败"):
            await self.case.ask(harness.ScriptedModel(self.proposal), on_event=fail)
        await self.resume_proposal()

    async def resume_proposal(self) -> None:
        """检查待处理的原提议仅在恢复后执行一次。"""
        state = self.check_settled()
        self.assertEqual(len(pending_calls(state)), 1)
        self.assertEqual(self.case.client.calls, [])
        result = await self.case.ask(
            harness.ScriptedModel(AIMessage(content="已恢复")), question=None
        )
        self.assertEqual(result["turn_id"], state["turn_id"])
        self.assertEqual(result["model_rounds"], 2)
        self.assertEqual(len(self.case.client.calls), 1)

    async def check_tool_callback(self, width: int) -> None:
        """第一条完成通知被取消时，整批已执行的读取均应保留。"""
        if width == 2:
            self.proposal.tool_calls += harness.action(
                "find_in_paper", paper_id=self.case.ids[1], query="b"
            ).tool_calls

        async def cancel(event: dict[str, Any]) -> None:
            if event["activity"] == "tool_finished":
                raise asyncio.CancelledError()

        with self.assertRaises(asyncio.CancelledError):
            await self.case.ask(harness.ScriptedModel(self.proposal), on_event=cancel)
        state = self.check_settled()
        self.assertEqual(pending_calls(state), [])
        self.assertEqual((state["tool_calls"], state["search_calls"]), (width, width))
        self.assertEqual(len(self.case.client.calls), width)
        result = await self.case.ask(
            harness.ScriptedModel(AIMessage(content="已恢复")), question=None
        )
        self.assertEqual(result["turn_id"], state["turn_id"])
        self.assertEqual(len(self.case.client.calls), width)

    async def test_serial_callback_cancellation(self) -> None:
        """串行回执可恢复，异常不被重复结束轨迹的 KeyError 掩盖。"""
        await self.check_tool_callback(1)

    async def test_parallel_callback_cancellation(self) -> None:
        """并行回执均可恢复。"""
        await self.check_tool_callback(2)

    async def test_expired_save_cannot_renew_or_reserve(self) -> None:
        """允许写入迟到回执，但不得延长租约或发起新预留。"""
        self.store.acquire("research", "old")
        self.expire()
        state = {"turn_id": "T", "tool_calls": 1}
        self.store.save("research", "old", state)
        with closing(self.store.connect()) as db:
            self.assertEqual(
                db.execute("SELECT lease_until FROM sessions").fetchone()[0], 0
            )
        with self.assertRaisesRegex(RuntimeError, "执行权"):
            self.store.reserve_request("research", "old", state, "new", 1)
        self.assertEqual(self.store.acquire("research", "new"), state)
        with self.assertRaisesRegex(RuntimeError, "执行权"):
            self.store.save("research", "old", {}, release=True)
        self.assertEqual(self.store.get("research"), state)

    async def test_expiry_during_model(self) -> None:
        """模型返回时已过期，应保存提议并拦截后续工具。"""

        def expire_before_return(messages: list[Any]) -> AIMessage:
            self.expire()
            return self.proposal

        model = harness.ScriptedModel(expire_before_return, AIMessage(content="意外"))
        with self.assertRaisesRegex(RuntimeError, "执行权"):
            await self.case.ask(model)
        await self.resume_proposal()
