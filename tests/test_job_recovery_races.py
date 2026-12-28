"""真实 SQLite、队列、租约与运行边界的合成故障回归，不连接任何模型。"""

from __future__ import annotations

import asyncio
import sqlite3
import subprocess
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from typing import Any
from unittest.mock import AsyncMock, patch

from httpx import ASGITransport, AsyncClient

from papertrail.config import PYTHON, ROOT, Settings
from papertrail.jobs import JobManager, JobStore
from papertrail.sessions import SessionStore
from papertrail.web import create_app


class JobRecoveryTests(unittest.IsolatedAsyncioTestCase):
    """每个用例单独建库，阻断模型构造与实际工具连接。"""

    def setUp(self) -> None:
        """把运行记录和会话状态都放入临时目录。"""
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.settings = Settings(data_dir=self.root)
        self.manager = JobManager(self.settings)
        self.store = self.manager.store
        self.sessions = SessionStore(self.root)
        for target, value in (
            ("ROOT", self.root),
            ("create_chat_model", None),
            ("connect_research_tools", None),
        ):
            replacement = patch(f"papertrail.runtime.{target}", value)
            replacement.start()
            self.addCleanup(replacement.stop)

    def _session(self, question: str, turn: str, status: str) -> None:
        """模拟另一轮次已在本地落库。"""
        self.sessions.acquire("s", "local")
        self.sessions.save(
            "s",
            "local",
            {"status": status, "question": question, "turn_id": turn},
            release=True,
        )

    async def _drain(self, manager: JobManager) -> None:
        """从持久化恢复后等待所有任务离开队列。"""
        await manager.start()
        try:
            await asyncio.wait_for(manager.queue.join(), timeout=10)
        finally:
            await manager.close()

    async def _web_grant(self, *, recorded_scope: bool = True) -> str:
        """经实际 ASGI 路由追加预算，在调度器开始消费前返回已提交编号。"""
        self.sessions.acquire("s", "local")
        self.sessions.save(
            "s",
            "local",
            {
                "status": "paused",
                "question": "A",
                "turn_id": "turn-A",
                **({"input_scope": "NORMAL"} if recorded_scope else {}),
                "scope": {"source_mode": "local", "paper_ids": []},
                "scope_id": "scope",
                "result": {"kind": "paused"},
                "model_rounds": 1,
                "tool_calls": 0,
                "search_calls": 0,
                "notes": {},
                "messages": [{"type": "human", "data": {"content": "A"}}],
                "limits": {"tokens": 100},
                "token_usage": {},
            },
            release=True,
        )
        app = create_app(self.settings)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            response = await client.post(
                "/api/sessions/s/budget",
                json={
                    "operation": "add",
                    "resource": "tokens",
                    "amount": 50,
                    "turn_id": "forged",
                    "resume_turn": "forged",
                    "input_scope": "NORMAL",
                },
                headers={"X-PaperTrail-Client": "1"},
            )
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["budget"]["turn_limit"], 150)
        identifier = data["job"]["id"]
        self.assertEqual(self.store.get(identifier)["status"], "queued")
        self.assertEqual(self.store.attempt(identifier)[1], "turn-A")
        return identifier

    async def test_web_grant_restarts_original_turn(self) -> None:
        """重建调度器后沿用本地轮次，外部传入的伪造编号不能指定恢复对象。"""
        identifier = await self._web_grant()

        def finish(
            settings: Settings, state: dict[str, Any], *args: Any, **kwargs: Any
        ) -> dict[str, Any]:
            self.assertTrue(kwargs["resume"])
            self.assertEqual(state["turn_id"], "turn-A")
            self.assertEqual(state["input_scope"], "NORMAL")
            self.assertEqual(state["limits"]["tokens"], 150)
            return {
                **state,
                "status": "ready",
                "result": {"kind": "answer", "markdown": "已完成"},
            }

        with (
            patch("papertrail.runtime.connect_research_tools") as tools,
            patch("papertrail.runtime.create_chat_model", return_value=None),
            patch("papertrail.runtime.run_graph", new_callable=AsyncMock) as graph,
        ):
            tools.return_value.__aenter__.return_value.tools = AsyncMock(
                return_value=[]
            )
            graph.side_effect = finish
            await self._drain(JobManager(self.settings))
            graph.assert_awaited_once()
        job = self.store.get(identifier)
        self.assertEqual(job["status"], "completed", job["error"])
        self.assertEqual(job["result"]["turn_id"], "turn-A")
        self.assertEqual(self.sessions.get("s")["status"], "ready")

    async def test_web_grant_cannot_supply_missing_scope(self) -> None:
        """旧业务状态和追踪都缺失当初的范围时，追加预算不能替代原记录。"""
        identifier = await self._web_grant(recorded_scope=False)
        before = self.sessions.get("s")
        with (
            patch("papertrail.runtime.connect_research_tools") as tools,
            patch("papertrail.runtime.run_graph", new_callable=AsyncMock) as graph,
        ):
            await self._drain(JobManager(self.settings))
            tools.assert_not_called()
            graph.assert_not_awaited()
        self.assertIn("无法核实原轮", self.store.get(identifier)["error"])
        self.assertEqual(self.sessions.get("s"), before)

    async def test_web_grant_does_not_resume_switched_turn(self) -> None:
        """预算追加与队列执行之间发生轮次切换时，拒绝恢复另一条记录。"""
        identifier = await self._web_grant()
        self._session("B", "turn-B", "paused")
        with patch("papertrail.runtime.connect_research_tools") as tools:
            await self._drain(JobManager(self.settings))
            tools.assert_not_called()
        self.assertIn("阻止重放", self.store.get(identifier)["error"])
        self.assertEqual(self.sessions.get("s")["turn_id"], "turn-B")
        with self.assertRaisesRegex(ValueError, "可核验"):
            await self.manager.submit(
                "research",
                {
                    "thread_id": "s",
                    "resume": True,
                    "turn_id": "turn-B",
                    "resume_turn": "turn-B",
                },
            )

    async def test_cancel_before_start_keeps_other_paused_turn(self) -> None:
        """B 从未启动，重试时不能恢复或覆盖 A。"""
        original = await self.manager.submit(
            "research", {"thread_id": "s", "question": "B"}
        )
        await self.manager.cancel(original["id"])
        child = await self.manager.retry(original["id"])
        self._session("A", "turn-A", "paused")
        before = self.sessions.get("s")
        with patch("papertrail.runtime.connect_research_tools") as tools:
            await self._drain(self.manager)
            tools.assert_not_called()
        self.assertEqual(self.sessions.get("s"), before)
        self.assertEqual(self.store.get(original["id"])["status"], "cancelled")
        self.assertIn("其他未完成轮次", self.store.get(child["id"])["error"])

    async def test_active_cancel_then_different_question(self) -> None:
        """真实运行已保存检查点时取消，在重试排队后换成另一轮。"""
        manager = self.manager
        entered = asyncio.Event()

        class WaitingTools:
            """在工具连接前暂停，确保取消发生在首次检查点之后。"""

            async def __aenter__(self) -> None:
                entered.set()
                await asyncio.Event().wait()

            async def __aexit__(self, *args: Any) -> None:
                pass

        with patch(
            "papertrail.runtime.connect_research_tools", return_value=WaitingTools()
        ):
            await manager.start()
            try:
                original = await manager.submit(
                    "research", {"thread_id": "s", "question": "A"}
                )
                await asyncio.wait_for(entered.wait(), timeout=10)
                await manager.cancel(original["id"])
                await asyncio.wait_for(manager.queue.join(), timeout=10)
            finally:
                await manager.close()
        self.assertEqual(self.store.get(original["id"])["status"], "interrupted")
        self.assertEqual(self.sessions.get("s")["status"], "paused")
        child = await manager.retry(original["id"])
        self._session("B", "turn-B", "failed")
        with patch("papertrail.runtime.connect_research_tools") as tools:
            await self._drain(JobManager(self.settings))
            tools.assert_not_called()
        self.assertIn("阻止重放", self.store.get(child["id"])["error"])
        self.assertEqual(self.sessions.get("s")["turn_id"], "turn-B")

    async def test_manual_turn_keeps_independent_identity(self) -> None:
        """普通调用不借用任务编号，每次新问题生成独立轮次。"""
        from papertrail.runtime import run_question

        turns = set()
        with patch(
            "papertrail.runtime.connect_research_tools",
            side_effect=ConnectionError("中断"),
        ):
            for _ in range(2):
                with self.assertRaises(ConnectionError):
                    await run_question(self.settings, "A", thread_id="s")
                turns.add(self.sessions.get("s")["turn_id"])
        self.assertEqual(len(turns), 2)
        self.assertFalse(self.store.list())

    async def test_retry_changed_turn_never_replays(self) -> None:
        """原任务开始后丢失检查点、切换到同名问题或已完成，都不得重放。"""
        old = self.store.create("research", {"thread_id": "s", "question": "同名"})
        self.store.update(old["id"], "running")
        self.store.update(old["id"], "failed")
        child = await self.manager.retry(old["id"])
        with patch("papertrail.runtime.connect_research_tools") as tools:
            for status in (None, "failed", "paused", "running", "ready"):
                with self.subTest(status=status):
                    if status:
                        turn = old["id"] if status == "ready" else "different"
                        self._session("同名", turn, status)
                    with self.assertRaisesRegex(ValueError, "阻止重放"):
                        await self.manager._execute(child["id"])
            tools.assert_not_called()

    async def test_resume_chain_after_restart(self) -> None:
        """首次运行写入真实轮次，再让工具连接前失败，重启后只恢复该轮。"""

        def interrupt(*args: Any, **kwargs: Any) -> None:
            raise ConnectionError("模拟启动中断")

        original = self.store.create(
            "research",
            {
                "thread_id": "s",
                "question": "第一次",
                "job_id": "forged",
                "turn_id": "forged",
            },
        )
        with patch(
            "papertrail.runtime.connect_research_tools", side_effect=interrupt
        ) as tools:
            await self._drain(self.manager)
            first = self.sessions.get("s")
            self.assertEqual(first["turn_id"], original["id"])
            self.assertEqual(first["status"], "failed")
            next_manager = JobManager(self.settings)
            retry = await next_manager.retry(original["id"])
            await next_manager.cancel(retry["id"])
            child = await next_manager.retry(retry["id"])
            await self._drain(JobManager(self.settings))
            self.assertEqual(tools.call_count, 2)
        self.assertEqual(self.sessions.get("s")["turn_id"], original["id"])
        self.assertEqual(self.store.get(child["id"])["status"], "failed")
        self.assertEqual(len(self.sessions.history("s")), 1)

    async def test_duplicate_retry_and_queue(self) -> None:
        """两个独立连接同时请求重试，队列里重复收到同一编号也只执行一次。"""
        job = self.store.create("research", {"thread_id": "s", "question": "C"})
        self.store.update(job["id"], "failed")
        gate = Barrier(2, timeout=10)

        def retry() -> tuple[str, bool]:
            store = JobStore(self.root)
            gate.wait()
            return store.retry_once(job["id"])

        with ThreadPoolExecutor(max_workers=2) as pool:
            calls = [pool.submit(retry) for _ in range(2)]
            responses = [f.result(timeout=20) for f in calls]
        self.assertEqual(len({r[0] for r in responses}), 1)
        self.assertEqual(sum(r[1] for r in responses), 1)
        child = responses[0][0]
        await self.manager.queue.put(child)
        with patch.object(self.manager, "_execute", return_value={"ok": True}) as run:
            await self._drain(self.manager)
            run.assert_awaited_once_with(child)
        again = await self.manager.retry(job["id"])
        self.assertEqual(again["id"], child)
        self.assertEqual(again["status"], "completed")
        self.assertTrue(self.manager.queue.empty())

    async def test_atomic_event_and_late_receipt(self) -> None:
        """用 SQLite 触发器注入事件写失败，检查主记录回滚和迟到回执。"""
        job = self.store.create("research", {})["id"]
        self.store.update(job, "running")
        with closing(self.store.connect()) as db, db:
            db.execute("""CREATE TRIGGER fail_event BEFORE INSERT ON events
                          BEGIN SELECT RAISE(ABORT, 'event failure'); END""")
        with self.assertRaisesRegex(sqlite3.IntegrityError, "event failure"):
            self.store.update(job, "completed", result={"ok": True})
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.create("research", {})
        self.assertEqual(len(self.store.list()), 1)
        self.assertEqual(JobStore(self.root).get(job)["status"], "running")
        with closing(self.store.connect()) as db, db:
            db.execute("DROP TRIGGER fail_event")
        self.store.update(job, "interrupted")
        self.assertFalse(self.store.update(job, "completed", result={"late": True}))
        self.store.event(job, {"status": "running", "message": "late"})
        self.assertIsNone(self.store.get(job)["result"])
        self.assertEqual(
            [e["status"] for e in self.store.events(job)],
            ["queued", "running", "interrupted"],
        )

    async def test_actual_exit_and_backlog(self) -> None:
        """子进程写入已启动、已排队和千条终态记录后直接退出。"""
        script = """
import os, site, sys
from contextlib import closing
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
site.addsitedir(str(Path.cwd()/'.runtime/site-packages'))
from papertrail.jobs import JobStore
store=JobStore(Path(sys.argv[1]))
job=store.create("research",{"thread_id":"s","question":"A"})
store.update(job["id"],"running")
store.create("research",{"thread_id":"s","question":"B"})
with closing(store.connect()) as db,db:
    db.executemany(
        "INSERT INTO jobs VALUES (?, 'research', 'completed', '{}', NULL, NULL, ?, ?)",
        [(str(i),4000000000+i,4000000000+i) for i in range(1000)],
    )
os._exit(23)
"""
        result = await asyncio.to_thread(
            subprocess.run,
            [str(PYTHON), "-B", "-I", "-c", script, str(self.root)],
            cwd=ROOT,
            timeout=60,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 23, result.stderr)
        running, queued = self.store.pending()
        with patch.object(self.manager, "_execute", return_value={"ok": True}) as run:
            await self._drain(self.manager)
            run.assert_awaited_once_with(queued["id"])
        self.assertEqual(self.store.get(running["id"])["status"], "interrupted")
        self.assertEqual(self.store.get(queued["id"])["status"], "completed")

    async def test_legacy_jobs_without_receipts(self) -> None:
        """原数据库旧记录不得因新增表被误认成从未执行的新请求。"""
        with closing(self.store.connect()) as db, db:
            db.execute("DROP TABLE job_attempts")
            db.executemany(
                "INSERT INTO jobs VALUES (?, 'research', ?, '{}', NULL, NULL, 1, 1)",
                [
                    (status, status)
                    for status in ("failed", "interrupted", "cancelled", "running")
                ],
            )
        reopened = JobManager(self.settings)
        await self._drain(reopened)
        for status in ("failed", "interrupted", "cancelled", "running"):
            with (
                self.subTest(status=status),
                self.assertRaisesRegex(ValueError, "缺少执行记录"),
            ):
                await reopened.retry(status)
        self.assertEqual(len(self.store.list()), 4)
