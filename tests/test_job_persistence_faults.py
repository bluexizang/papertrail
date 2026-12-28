"""用临时任务库验证写入故障不会终止队列或重放业务。"""

from __future__ import annotations

import asyncio
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import patch

from papertrail.config import ROOT, Settings
from papertrail.jobs import JobManager


class PersistenceFaultTests(unittest.IsolatedAsyncioTestCase):
    """单调度器依次消费两项任务，第一项注入故障。"""

    async def asyncSetUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.addCleanup(temporary.cleanup)
        self.manager = JobManager(Settings(data_dir=Path(temporary.name)))
        self.addAsyncCleanup(self.manager.close)
        self.store = self.manager.store
        self.first = self.store.create("research", {"thread_id": "first"})["id"]
        self.second = self.store.create("research", {"thread_id": "second"})["id"]

    def block_events(self, *statuses: str) -> None:
        """在插入特定事件时中止事务，模拟主表更新之后的写入错误。"""
        with closing(self.store.connect()) as connection, connection:
            connection.execute("CREATE TABLE faults(job_id TEXT, status TEXT)")
            connection.executemany(
                "INSERT INTO faults VALUES(?,?)",
                [(self.first, status) for status in statuses],
            )
            connection.execute("""
                CREATE TRIGGER fail_event BEFORE INSERT ON events
                WHEN EXISTS(SELECT 1 FROM faults WHERE job_id=NEW.job_id
                    AND status=json_extract(NEW.payload,'$.status'))
                BEGIN SELECT RAISE(ABORT,'synthetic-secret'); END
            """)

    async def drain(self, outcomes: list[Any], calls: list[str]) -> dict[str, Any]:
        """替代外部执行器并核对实际调用次序、敏感信息和后继任务。"""
        with (
            patch.object(self.manager, "_execute", side_effect=outcomes) as execute,
            self.assertLogs("papertrail.jobs", level="WARNING") as logs,
        ):
            await self.manager.start()
            await asyncio.wait_for(self.manager.queue.join(), timeout=5)
            self.assertEqual([call.args[0] for call in execute.await_args_list], calls)
        self.assertNotIn("synthetic-secret", str(logs.output))
        self.assertFalse(self.manager.worker.done())
        self.assertEqual(self.store.get(self.second)["status"], "completed")
        return self.store.get(self.first)

    async def test_claim_rollback_does_not_execute(self) -> None:
        """领取失败保留未开始标志，业务入口不被调用。"""
        self.block_events("running")
        first = await self.drain([{}], [self.second])
        self.assertEqual(first["status"], "failed")
        self.assertIn("未进入执行", first["error"])
        retry, _ = self.store.retry_once(self.first)
        self.assertIsNone(self.store.attempt(retry)[1])
        self.assertEqual(
            [e["status"] for e in self.store.events(self.first)], ["queued", "failed"]
        )

    async def test_completion_rollback_records_uncertain_result(self) -> None:
        """完成事件写入失败时标记中断，明确提示先核对副作用。"""
        self.block_events("completed")
        first = await self.drain([{"ok": True}, {}], [self.first, self.second])
        self.assertEqual(first["status"], "interrupted")
        self.assertIsNone(first["result"])
        self.assertIn("核对", first["error"])
        self.assertEqual(
            [e["status"] for e in self.store.events(self.first)],
            ["queued", "running", "interrupted"],
        )

    async def test_transient_completion_fault_only_retries_receipt(self) -> None:
        """第一次写入失败后仅补写回执，业务仍只执行一次。"""
        update = self.store.update
        attempts = 0

        def transient(identifier: str, status: str, **kwargs: Any) -> bool:
            nonlocal attempts
            if identifier == self.first and status == "completed":
                attempts += 1
                if attempts == 1:
                    raise sqlite3.OperationalError("synthetic-secret")
            return update(identifier, status, **kwargs)

        with patch.object(self.store, "update", transient):
            first = await self.drain([{"ok": True}, {}], [self.first, self.second])
        self.assertEqual(attempts, 2)
        self.assertEqual(first["result"], {"ok": True})
        self.assertEqual(len(self.store.events(self.first)), 3)

    async def test_lost_completion_ack_preserves_terminal_result(self) -> None:
        """提交后丢失确认，条件更新防止重复事件或降级终态。"""
        update = self.store.update

        def lost_ack(identifier: str, status: str, **kwargs: Any) -> bool:
            changed = update(identifier, status, **kwargs)
            if changed and identifier == self.first and status == "completed":
                raise sqlite3.OperationalError("synthetic-secret")
            return changed

        with patch.object(self.store, "update", lost_ack):
            first = await self.drain([{"ok": True}, {}], [self.first, self.second])
        self.assertEqual(first["status"], "completed")
        self.assertEqual(first["result"], {"ok": True})
        self.assertEqual(len(self.store.events(self.first)), 3)

    async def test_failed_receipt_does_not_kill_worker(self) -> None:
        """失败事件也写不入时保留最后一次已提交的状态。"""
        self.block_events("failed")
        first = await self.drain([TimeoutError(), {}], [self.first, self.second])
        self.assertEqual(first["status"], "running")

    async def test_interrupted_receipt_does_not_kill_worker(self) -> None:
        """可取消任务被打断，写入中断状态失败也能继续调度。"""
        self.block_events("interrupted")
        first = await self.drain(
            [asyncio.CancelledError(), {}], [self.first, self.second]
        )
        self.assertEqual(first["status"], "running")
        self.assertEqual(len(self.store.events(self.first)), 2)

    async def test_unclaimed_job_is_recovered_once_after_repair(self) -> None:
        """领取和失败事件均无法保存，重启后只执行尚未领取的任务。"""
        self.block_events("running", "failed")
        first = await self.drain([{}], [self.second])
        self.assertEqual(first["status"], "queued")
        await self.manager.close()
        with closing(self.store.connect()) as connection, connection:
            connection.execute("DROP TRIGGER fail_event")
        with patch.object(self.manager, "_execute", return_value={}) as execute:
            await self.manager.start()
            await asyncio.wait_for(self.manager.queue.join(), timeout=5)
            execute.assert_awaited_once_with(self.first)
        self.assertEqual(self.store.get(self.first)["status"], "completed")

    async def test_unwritable_receipts_are_never_replayed_on_restart(self) -> None:
        """终态及兜底均无法写入，重启扫描不执行遗留 running。"""
        self.block_events("completed", "interrupted")
        first = await self.drain([{}, {}], [self.first, self.second])
        self.assertEqual(first["status"], "running")
        await self.manager.close()
        self.second = self.store.create("research", {"thread_id": "third"})["id"]
        await self.drain([{}], [self.second])
        await self.manager.close()
        with closing(self.store.connect()) as connection, connection:
            connection.execute("DROP TRIGGER fail_event")
        await self.manager.start()
        self.assertEqual(self.store.get(self.first)["status"], "interrupted")
        self.assertTrue(self.manager.queue.empty())
