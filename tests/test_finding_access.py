"""使用临时项目验证受限发现、授权变更与独立手动摘录。"""

from __future__ import annotations

import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import patch

from papertrail.finding_review import _index_state
from papertrail.project_commands import project_command
from papertrail.project_lookup import lookup
from papertrail.project_matrix import research_matrix
from papertrail.projects import ProjectStore
from papertrail.storage import open_sqlite
from papertrail.user_memory import _execute, memory_command, profile_snapshot
from tests import test_project_transfer as fixtures


class FindingAccessTests(unittest.TestCase):
    """项目内两会话可共享普通摘录，仅甲能使用自己的受限快照。"""

    def setUp(self) -> None:
        """从实际手动摘录派生合成记录，仅使用临时 SQLite 数据。"""
        fixture = fixtures.ProjectTransferTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.store = fixture.store
        self.pid = fixture.pid
        self.store.bind("b", self.pid)
        self.public = fixture.finding
        self.folder = self.store.path.parent
        self.public_command = fixture.command
        memory_command(self.folder, "a", "set 偏好 合成条件")
        self._grant("a")
        source = self.store.snapshot(self.pid, self.public)
        source.update(tool_call_id="synthetic", turn_id="private")
        source["payload"].update(section="受限栏目", text="受限结论")
        source["evidence"][0]["title"] = "受限题名"
        self.key = self.store.save_snapshot(
            self.pid,
            "a",
            "finding",
            "受限结论",
            source,
            profile_grants=profile_snapshot(self.folder, "a")[1],
        )["id"]
        self.transfer = self.public_command.replace(self.public, self.key, 1)
        self.reviews = f"reviews {self.key}"
        self.review = f"review {self.key} 1 支持 合成评语"
        self._run(self._confirm(self._run(self.review)))

    def _grant(self, thread: str) -> None:
        """两个会话可独立授权同一资料字段。"""
        _, pending = memory_command(self.folder, thread, "use 偏好")
        memory_command(self.folder, thread, "confirm", pending)

    def _run(self, command: str, thread: str = "a") -> str:
        """经过实际终端命令分发，限定选篇为临时论文。"""
        if command.startswith("transfer"):
            return lookup(self.store, thread, command, ["p"])
        return project_command(self.store, thread, command)

    def _confirm(self, text: str) -> str:
        """复制预览生成的完整确认命令。"""
        command = text.splitlines()[-1]
        self.assertTrue(command.startswith("/project "))
        return command.removeprefix("/project ")

    def _denied(self, thread: str) -> None:
        """不得暴露题名、栏目、缺项、原文或复核。"""
        for command in ("matrix", "cell p 受限栏目", "gaps"):
            result = self._run(command, thread)
            for marker in ("受限题名", "受限栏目", "受限结论", self.key):
                self.assertNotIn(marker, result)
        for command in (self.reviews, self.review, self.transfer):
            with self.assertRaisesRegex(ValueError, "当前项目中没有该条目"):
                self._run(command, thread)

    def test_same_project_independent_grants(self) -> None:
        """同字段授权不能代替另一个会话的授权批次。"""
        self._grant("b")
        self._denied("b")
        self.assertIn("受限结论", self._run("matrix"))
        self.assertIn("受限结论", self._run("cell p 受限栏目"))
        self.assertIn("合成评语", self._run(self.reviews))
        self.assertIn("合成评语", self._run(self.transfer))
        self.assertNotIn("受限结论", research_matrix(self.store, self.pid, []))
        with self.assertRaises(ValueError):
            research_matrix(self.store, self.pid, [], thread="unbound")

    def test_revoke_and_confirm(self) -> None:
        """撤回后旧预览无法写入，重新授权同字段也不能复活原批次。"""
        pending = [
            self._confirm(self._run(self.review + "补充")),
            self._confirm(self._run(self.transfer)),
        ]
        latest = self.store.latest_review(self.pid, self.key)
        before = self.store.timeline(self.pid)
        memory_command(self.folder, "a", "off")
        self.store = ProjectStore(self.store.path)
        for thread in ("a", "b"):
            self._denied(thread)
            for command in pending:
                with self.assertRaises(ValueError):
                    self._run(command, thread)
        self._grant("a")
        self._denied("a")
        self.assertEqual(self.store.latest_review(self.pid, self.key), latest)
        self.assertEqual(self.store.timeline(self.pid), before)
        self.assertIn("120 EPOCHS", self._run(self.public_command, "b"))
        self.assertIn("120 EPOCHS", self._run(f"reviews {self.public}", "b"))

    def test_historical_review(self) -> None:
        """移除受限依据并独立改写后，旧版本的评语仍按原绑定判断。"""
        key = self.public
        self._run(f"link {key} 1 限定 {self.key} 1 依赖")
        self._run(self._confirm(self._run(f"review {key} 2 支持 机密评语")))
        with self.assertRaises(ValueError):
            self._run(self.public_command, "b")
        self._run(f"link {key} 2 移除 {self.key} 1 移除")
        self.store.revise(self.pid, key, 3, "独立复核后公开结论", "a")
        self.assertIn("机密评语", self._run(f"reviews {key}"))
        for command in (
            f"reviews {key}",
            self.public_command,
            f"brief meeting {key}",
            f"brief defense {key}",
        ):
            visible = self._run(command, "b")
            self.assertIn("独立复核后公开结论", visible)
            self.assertNotIn("机密评语", visible)
        preview = self._run(f"brief meeting {key}")
        self.assertIn("机密评语", preview)
        memory_command(self.folder, "a", "off")
        with self.assertRaises(ValueError):
            self._run(self._confirm(preview))
        self.assertNotIn("机密评语", self._run(f"brief meeting {key}"))
        self.assertFalse((self.folder / "exports").exists())

    def test_revoke_during_review_save(self) -> None:
        """模拟确认事务已开始，读取索引时另一连接撤销了原资料授权。"""
        pending = self._confirm(self._run(self.review + "补充"))
        latest = self.store.latest_review(self.pid, self.key)

        def revoke(
            store: ProjectStore, source: dict[str, Any]
        ) -> tuple[str, list[str]]:
            """在最初的授权检查与实际写入之间撤销。"""
            state = _index_state(store, source)
            memory_command(self.folder, "a", "off")
            return state

        with patch("papertrail.finding_review._index_state", side_effect=revoke):
            with self.assertRaises(ValueError):
                self._run(pending)
        self.assertEqual(self.store.latest_review(self.pid, self.key), latest)

    def test_commit_holds_grant_until_project_commit(self) -> None:
        """在 SQLite 即将提交时，以独立资料连接运行实际撤权事务体。"""
        pending = self._confirm(self._run(self.review + "提交"))
        events: list[str] = []
        path = self.folder / "user_memory.sqlite3"
        inserted = False

        def trace(statement: str) -> None:
            """回调内不抛断言，SQLite 会吞掉回调异常。"""
            nonlocal inserted
            if statement.strip().upper().startswith("INSERT INTO FINDING_REVIEWS"):
                inserted = True
            if not inserted or statement.strip().upper() != "COMMIT":
                return
            try:
                with closing(open_sqlite(path, timeout=0.05)) as other, other:
                    other.execute("BEGIN IMMEDIATE")
                    _execute(other, "a", "off", None)
                events.append("撤权已提交")
            except sqlite3.OperationalError as error:
                events.append("写锁占用" if "locked" in str(error) else str(error))

        def instrument(path: Path, **options: Any) -> sqlite3.Connection:
            """只监测项目连接，资料读写沿用真实实现。"""
            db = open_sqlite(path, **options)
            if path == self.store.path:
                db.set_trace_callback(trace)
            return db

        with patch("papertrail.projects.open_sqlite", side_effect=instrument):
            self.assertIn("已追加", self._run(pending))
        self.assertEqual(events, ["写锁占用"])
        self.assertIn("合成评语提交", self._run(self.reviews))
        memory_command(self.folder, "a", "off")
        self._denied("a")

    def test_review_guard_timeout_allows_retry(self) -> None:
        """若另一连接已锁住授权库，超时不写入，释放后同预览可重试。"""
        pending = self._confirm(self._run(self.review + "重试"))
        latest = self.store.latest_review(self.pid, self.key)
        with closing(open_sqlite(self.folder / "user_memory.sqlite3")) as other:
            other.execute("BEGIN IMMEDIATE")
            with self.assertRaisesRegex(ValueError, "授权"):
                self._run(pending)
        self.assertEqual(self.store.latest_review(self.pid, self.key), latest)
        self.assertIn("已追加", self._run(pending))
        self.assertIn("未重复写入", self._run(pending))

    def test_guard_depends_on_actual_sources(self) -> None:
        """无依赖的摘录不争锁，添加受限来源后须检查间接授权。"""
        public = self.public
        path = self.folder / "user_memory.sqlite3"
        with closing(open_sqlite(path)) as other:
            other.execute("BEGIN IMMEDIATE")
            preview = self._run(f"review {public} 1 支持 独立摘录")
            self.assertIn("已追加", self._run(self._confirm(preview)))
        self._run(f"link {public} 1 限定 {self.key} 1 依赖")
        pending = self._confirm(self._run(f"review {public} 2 支持 依赖上游"))
        with closing(open_sqlite(path)) as other:
            other.execute("BEGIN IMMEDIATE")
            with self.assertRaisesRegex(ValueError, "授权"):
                self._run(pending)
        self.assertNotIn("依赖上游", self._run(f"reviews {public}"))
        self.assertIn("已追加", self._run(pending))

    def test_project_commit_failure_releases_guard(self) -> None:
        """仅拒绝复核写入的提交，SQLite 回滚后两个库均可继续写入。"""
        pending = self._confirm(self._run(self.review + "回滚"))
        latest = self.store.latest_review(self.pid, self.key)
        events: list[str] = []

        def authorize(
            operation: int,
            target: str | None,
            _column: str | None,
            _database: str | None,
            _trigger: str | None,
        ) -> int:
            """模拟项目提交失败，仍允许回滚。"""
            if operation == sqlite3.SQLITE_INSERT and target == "finding_reviews":
                events.append("insert")
            if operation == sqlite3.SQLITE_TRANSACTION and events:
                events.append(str(target))
                if target == "COMMIT":
                    return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        def instrument(path: Path, **options: Any) -> sqlite3.Connection:
            """只在项目库连接启用提交故障注入。"""
            db = open_sqlite(path, **options)
            if path == self.store.path:
                db.set_authorizer(authorize)
            return db

        with patch("papertrail.projects.open_sqlite", side_effect=instrument):
            with self.assertRaises(sqlite3.DatabaseError):
                self._run(pending)
        self.assertEqual(events, ["insert", "COMMIT", "ROLLBACK"])
        self.assertEqual(self.store.latest_review(self.pid, self.key), latest)
        self.assertIn("已追加", self._run(pending))
