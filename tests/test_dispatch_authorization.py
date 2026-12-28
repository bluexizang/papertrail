"""用临时库在进度回调与请求调度之间撤权，检查真实调用和计数。"""

from __future__ import annotations

import asyncio
import unittest
from contextlib import closing
from typing import Any, AsyncIterator
from unittest.mock import patch

from langchain_core.messages import AIMessage, AIMessageChunk

from papertrail.sessions import SessionStore
from papertrail.user_memory import memory_command
from tests import test_harness as harness


class StreamingModel(harness.ScriptedModel):
    """只要真正进入流式请求就记录实参。"""

    async def astream(self, messages: list[Any]) -> AsyncIterator[AIMessageChunk]:
        """生成合成片段。"""
        self.requests.append(messages)
        yield AIMessageChunk(content="未获授权时不应执行")


class DispatchTests(unittest.IsolatedAsyncioTestCase):
    """复用离线工具，直接检查临时会话数据库。"""

    async def asyncSetUp(self) -> None:
        """禁止网络连接，准备已授权的合成用户偏好。"""
        guard = patch("socket.socket.connect", side_effect=AssertionError("禁止外联"))
        guard.start()
        self.addCleanup(guard.stop)
        self.case = harness.HarnessTests()
        await self.case.asyncSetUp()
        self.addCleanup(self.case.temporary.cleanup)
        self.data = self.case.settings.data_dir
        self.store = SessionStore(self.data)
        memory_command(self.data, "research", "set 偏好 先列假设")
        _, preview = memory_command(self.data, "research", "use 偏好")
        memory_command(self.data, "research", "confirm", preview)

    def ledger(self) -> list[str]:
        """按请求读取账本，零用量的虚假结算也会被发现。"""
        with closing(self.store.connect()) as db:
            return [r[0] for r in db.execute("SELECT status FROM model_requests")]

    def expire(self) -> None:
        """模拟租约在回调中到期，但尚未由另一运行接管。"""
        with closing(self.store.connect()) as db, db:
            db.execute("UPDATE sessions SET lease_until=0 WHERE id='research'")

    async def test_stream_queued_revocation(self) -> None:
        """回调返回后、超时保护内的子协程开始前撤回资料。"""
        model = StreamingModel()

        async def queue(event: dict[str, Any]) -> None:
            if event["activity"] == "model_started":
                asyncio.get_running_loop().call_soon(
                    memory_command, self.data, "research", "off"
                )

        with self.assertRaisesRegex(ValueError, "重新提问"):
            await self.case.ask(model, on_event=queue)
        self.assertEqual(model.requests, [])
        self.assertEqual(self.ledger(), [])
        self.assertEqual(self.store.get("research")["model_rounds"], 0)

    async def test_expired_before_nonstream(self) -> None:
        """未接管的过期租约也不允许派发。"""
        model = harness.ScriptedModel(AIMessage(content="不应执行"))

        async def expire(event: dict[str, Any]) -> None:
            if event["activity"] == "model_started":
                asyncio.get_running_loop().call_soon(self.expire)

        with self.assertRaisesRegex(RuntimeError, "执行权"):
            await self.case.ask(model, on_event=expire)
        self.assertEqual(model.requests, [])
        self.assertEqual(self.ledger(), [])
        self.assertEqual(self.store.get("research")["model_rounds"], 0)

    async def test_cancelled_callback(self) -> None:
        """回调取消尚未派发的请求，预留应完全释放。"""

        async def cancel(event: dict[str, Any]) -> None:
            if event["activity"] == "model_started":
                raise asyncio.CancelledError()

        with self.assertRaises(asyncio.CancelledError):
            await self.case.ask(harness.ScriptedModel(), on_event=cancel)
        self.assertEqual(self.ledger(), [])
        self.assertEqual(self.store.get("research")["model_rounds"], 0)

    async def test_unknown_and_settled_survive_cleanup(self) -> None:
        """模型已接收请求后中断保留估算，正常结算也不能被清理。"""
        model = harness.ScriptedModel(ConnectionError("已进入适配器"))
        with self.assertRaises(ConnectionError):
            await self.case.ask(model)
        self.assertEqual(len(model.requests), 1)
        state = self.store.get("research")
        self.assertEqual(state["model_rounds"], 1)
        self.assertGreater(self.store.budget("research", state)["held_tokens"], 0)
        response = AIMessage(
            content="完成",
            usage_metadata={"input_tokens": 2, "output_tokens": 1, "total_tokens": 3},
        )
        await self.case.ask(harness.ScriptedModel(response), question=None)
        with closing(self.store.connect()) as db:
            keys = [row[0] for row in db.execute("SELECT id FROM model_requests")]
        for key in keys:
            self.store.release_unsent(key)
        self.assertCountEqual(self.ledger(), ["unknown", "settled"])

    async def check_tools(self, width: int) -> None:
        """最后一条开始事件中撤权，整批不得产生工具请求。"""
        proposal = harness.action("find_in_paper", paper_id=self.case.ids[0], query="a")
        if width == 2:
            proposal.tool_calls += harness.action(
                "find_in_paper", paper_id=self.case.ids[1], query="b"
            ).tool_calls
        model = harness.ScriptedModel(proposal)
        count = 0

        async def revoke(event: dict[str, Any]) -> None:
            nonlocal count
            if event["activity"] == "tool_started":
                count += 1
                if count == width:
                    memory_command(self.data, "research", "off")

        with self.assertRaisesRegex(ValueError, "重新提问"):
            await self.case.ask(model, on_event=revoke)
        self.assertEqual(count, width)
        self.assertEqual(self.case.client.calls, [])
        state = self.store.get("research")
        self.assertEqual((state["tool_calls"], state["search_calls"]), (0, 0))
        self.assertEqual(len(model.requests), 1)

    async def test_serial_tool(self) -> None:
        """单项工具回调撤权。"""
        await self.check_tools(1)

    async def test_parallel_tools(self) -> None:
        """并行工具最后一个回调撤权。"""
        await self.check_tools(2)
