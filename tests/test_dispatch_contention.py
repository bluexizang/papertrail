"""在派发写入等待真实 SQLite 写锁时改变授权或执行权。"""

from __future__ import annotations

import sqlite3
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from typing import Any, Literal
from unittest.mock import patch

from langchain_core.messages import AIMessage

from papertrail.sessions import SessionStore
from papertrail.user_memory import memory_command
from tests import test_harness as harness


class DispatchContentionTests(unittest.IsolatedAsyncioTestCase):
    """使用两个真实数据库连接、独立写线程与离线适配器。"""

    async def asyncSetUp(self) -> None:
        """准备仅限临时会话使用的合成资料。"""
        guard = patch("socket.socket.connect", side_effect=AssertionError("禁止外联"))
        guard.start()
        self.addCleanup(guard.stop)
        self.case = harness.HarnessTests()
        await self.case.asyncSetUp()
        self.addCleanup(self.case.temporary.cleanup)
        self.data = self.case.settings.data_dir
        self.store = SessionStore(self.data)
        memory_command(self.data, "research", "set 偏好 PT_LOCKED")
        _, preview = memory_command(self.data, "research", "use 偏好")
        memory_command(self.data, "research", "confirm", preview)

    async def check_contention(
        self, change: Literal["off", "expire", "takeover"], *, tools: int = 0
    ) -> None:
        """等到派发连接执行写语句时再撤权，不依赖固定等待时间。

        Parameters
        ----------
        change
            撤销用户资料、让原执行租约失效或由新运行接管。
        tools
            零表示拦截模型调用，正数表示模型提议的工具数。
        """
        locked = threading.Event()
        attempted = threading.Event()
        connect = SessionStore.connect

        def observe(sql: str) -> None:
            """只观察派发连接的写锁请求，未改写 SQL 或返回值。"""
            if (
                sql.lstrip()
                .upper()
                .startswith(("BEGIN IMMEDIATE", "UPDATE ", "INSERT "))
            ):
                attempted.set()

        def observed_connect(store: SessionStore) -> sqlite3.Connection:
            """在进度回调之后的会话连接上安装 SQLite 观察器。"""
            db = connect(store)
            if locked.is_set() and store.path == self.store.path:
                db.set_trace_callback(observe)
            return db

        def hold_lock() -> None:
            """锁内改变持久化状态，在竞争连接开始申请写锁后提交。"""
            with closing(connect(self.store)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                locked.set()
                self.assertTrue(attempted.wait(8), "派发连接没有申请写锁")
                if change == "off":
                    memory_command(self.data, "research", "off")
                elif change == "expire":
                    db.execute("UPDATE sessions SET lease_until=0 WHERE id='research'")
                else:
                    db.execute(
                        "UPDATE sessions SET owner='new-run' WHERE id='research'"
                    )

        reply = AIMessage(content="合成回复")
        if tools:
            reply = harness.action(
                "find_in_paper", paper_id=self.case.ids[0], query="a"
            )
            if tools == 2:
                reply.tool_calls += harness.action(
                    "find_in_paper", paper_id=self.case.ids[1], query="b"
                ).tool_calls
            reply.usage_metadata = {
                "input_tokens": 1,
                "output_tokens": 1,
                "total_tokens": 2,
            }
        model = harness.ScriptedModel(reply, AIMessage(content="不应执行"))
        barrier = "tool_started" if tools else "model_started"
        with ThreadPoolExecutor(max_workers=1) as pool:
            workers = []

            async def start(event: dict[str, Any]) -> None:
                """先取得写锁，再放行派发协程。"""
                if event["activity"] == barrier and not workers:
                    workers.append(pool.submit(hold_lock))
                    self.assertTrue(locked.wait(8), "未取得会话库写锁")

            failure = None
            with patch.object(SessionStore, "connect", observed_connect):
                try:
                    await self.case.ask(model, on_event=start)
                except (ValueError, RuntimeError) as error:
                    failure = error
            self.assertEqual(len(workers), 1)
            workers[0].result()

        self.assertEqual(len(model.requests), int(bool(tools)))
        self.assertEqual(self.case.client.calls, [])
        self.assertIsNotNone(failure)
        self.assertIn("授权" if change == "off" else "执行权", str(failure))
        state = self.store.get("research")
        self.assertEqual(state["model_rounds"], int(bool(tools)))
        self.assertEqual((state["tool_calls"], state["search_calls"]), (0, 0))
        with closing(self.store.connect()) as db:
            ledger = [row[0] for row in db.execute("SELECT status FROM model_requests")]
            self.assertEqual(ledger, ["settled"] if tools else [])
            owner = db.execute(
                "SELECT owner FROM sessions WHERE id='research'"
            ).fetchone()
            self.assertEqual(owner[0], "new-run" if change == "takeover" else None)

    async def test_revocation_during_model_write(self) -> None:
        """等待写锁时撤销授权，不派发、不计数、不保留预留。"""
        await self.check_contention("off")

    async def test_expiry_during_model_write(self) -> None:
        """原执行者不能靠等待后的首次派发给过期租约续期。"""
        await self.check_contention("expire")

    async def test_takeover_during_model_write(self) -> None:
        """接管后原执行者不得发出模型请求或释放新执行者的租约。"""
        await self.check_contention("takeover")

    async def test_revocation_during_serial_tool_write(self) -> None:
        """撤销发生在单个工具派发时，前一个已结算模型请求不受影响。"""
        await self.check_contention("off", tools=1)

    async def test_revocation_during_parallel_tool_write(self) -> None:
        """首项写锁等待时撤权，并行组任何一项都不应送达适配器。"""
        await self.check_contention("off", tools=2)

    async def test_search_disconnect_preserves_dispatched_count(self) -> None:
        """单项检索送达后断连，续跑重试应分别消耗工具与检索额度。"""
        name = "find_in_paper"
        proposal = harness.action(name, paper_id=self.case.ids[0], query="alpha")
        self.case.client.fail_once = name
        with self.assertRaises(ConnectionError):
            await self.case.ask(harness.ScriptedModel(proposal))
        state = self.store.get("research")
        self.assertEqual([call[0] for call in self.case.client.calls], [name])
        self.assertEqual((state["tool_calls"], state["search_calls"]), (1, 1))
        result = await self.case.ask(
            harness.ScriptedModel(AIMessage(content="已恢复")), question=None
        )
        self.assertEqual(result["turn_id"], state["turn_id"])
        self.assertEqual([call[0] for call in self.case.client.calls], [name, name])
        self.assertEqual((result["tool_calls"], result["search_calls"]), (2, 2))
