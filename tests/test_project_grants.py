"""用独立资料连接检验项目写入的授权生效顺序。"""

from __future__ import annotations

import sqlite3
import unittest
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

from papertrail.project_capture import capture_answer
from papertrail.project_grants import hold_grants, sensitive_inputs
from papertrail.project_lookup import lookup
from papertrail.project_visibility import profile_request
from papertrail.projects import ProjectStore
from papertrail.storage import open_sqlite
from papertrail.user_memory import _execute, memory_command, profile_snapshot
from tests import test_project_explain as examples
from tests.test_project_capture import _answer_state

_OWNER = "original-session"


class ProjectGrantTests(unittest.TestCase):
    """项目 COMMIT 之前和之后分别从资料库申请写锁。"""

    def setUp(self) -> None:
        """建立真实临时数据库，合成回答只带授权编号。"""
        self.case = c = examples.ProjectExplainTests()
        c.setUp()
        self.addCleanup(c.doCleanups)
        self.memory = c.data / "user_memory.sqlite3"
        memory_command(c.data, _OWNER, "set 偏好 合成条件")
        _, pending = memory_command(c.data, _OWNER, "use 偏好")
        memory_command(c.data, _OWNER, "confirm", pending)
        self.state = _answer_state()
        self.state["messages"] = [
            {
                "type": "ai",
                "data": {
                    "response_metadata": {
                        "note_sources": profile_request(c.data, _OWNER)[1]
                    }
                },
            }
        ]

    def _capture(self) -> str:
        """从已交付的回答收录同一条发现。"""
        return capture_answer(self.case.store, _OWNER, self.state, "finding", 1)["id"]

    def _transfer_command(self, origin: str) -> str:
        """给冻结来源提供匹配的合成原文，取终端实际返回的确认指令。"""
        c = self.case
        with closing(sqlite3.connect(c.data / "library.sqlite3")) as db, db:
            db.execute("CREATE TABLE passages(paper_id TEXT,chunk_id TEXT,text TEXT)")
            db.execute(
                "INSERT INTO passages VALUES ('p','p:1',?)",
                (self.state["evidence"]["p:1"]["text"],),
            )
        question = c.add("question", "无关的公开问题")
        preview = lookup(
            c.store, _OWNER, f"transfer {origin} {question} 方法 先验 对照 风险", ["p"]
        )
        command = preview.splitlines()[-1].removeprefix("/project ")
        self.assertTrue(command.startswith("transfer-save "))
        return command

    @contextmanager
    def _compete(self, phase: str = "COMMIT") -> Iterator[None]:
        """仅在项目写事务的指定语句前抢一次锁，回调外核对结果。"""
        events: list[str] = []

        def instrument(path: Path, **kwargs: Any) -> sqlite3.Connection:
            db = open_sqlite(path, **kwargs)
            writing = False

            def trace(sql: str) -> None:
                nonlocal writing
                sql = " ".join(sql.upper().split())
                writing |= sql == "BEGIN IMMEDIATE"
                if not writing or not sql.startswith(phase) or events:
                    return
                try:
                    with (
                        closing(open_sqlite(self.memory, timeout=0.04)) as other,
                        other,
                    ):
                        other.execute("BEGIN IMMEDIATE")
                        _execute(other, _OWNER, "off", None)
                    events.append("抢先撤回")
                except sqlite3.OperationalError as error:
                    events.append("占用" if "locked" in str(error) else str(error))

            if path == self.case.store.path:
                db.set_trace_callback(trace)
            return db

        with patch("papertrail.projects.open_sqlite", side_effect=instrument):
            yield
        self.assertEqual(events, ["占用"])
        with closing(open_sqlite(self.memory, timeout=0.04)) as available:
            available.execute("BEGIN IMMEDIATE")
        self.assertTrue(profile_snapshot(self.case.data, _OWNER)[1])

    def test_capture_and_reuse(self) -> None:
        """初次写入和重复确认都不能在资料撤回后成功返回受限记录。"""
        with self._compete():
            source = self._capture()
        with self._compete():
            self.assertEqual(source, self._capture())
        memory_command(self.case.data, _OWNER, "off")
        with self.assertRaisesRegex(ValueError, "授权"):
            self._capture()
        self.assertEqual(len(self.case.store.timeline(self.case.pid)), 2)

    def test_derived_transfer_and_reuse(self) -> None:
        """派生项本身无授权标记，也要沿实际输入固定来源授权。"""
        c = self.case
        with self._compete("INSERT INTO RESEARCH_ITEMS"):
            source = self._capture()
        command = self._transfer_command(source)
        with self._compete():
            first = lookup(c.store, _OWNER, command, ["p"])
        with self._compete():
            self.assertEqual(first, lookup(c.store, _OWNER, command, ["p"]))
        with c.store._transaction() as db:
            self.assertEqual(
                db.execute("SELECT count(*) FROM claim_links").fetchone()[0], 2
            )
        memory_command(c.data, _OWNER, "off")
        with self.assertRaises(ValueError):
            lookup(c.store, _OWNER, command, ["p"])
        self.assertEqual(len(c.store.timeline(c.pid)), 4)

    def test_revoke_between_precheck_and_reservation(self) -> None:
        """在两库之间插入真实撤回，撤回先提交时不能留下首版或输入关系。"""
        c = self.case
        before = c.dump()

        @contextmanager
        def revoke(data: Path) -> Iterator[None]:
            memory_command(data, _OWNER, "off")
            with hold_grants(data):
                yield

        with patch("papertrail.projects.hold_grants", revoke):
            with self.assertRaisesRegex(ValueError, "授权已变化"):
                self._capture()
        self.assertEqual(before, c.dump())
        self.assertFalse(profile_snapshot(c.data, _OWNER)[1])

    def test_link_edit_and_learning(self) -> None:
        """新关联、间接依赖项的修订和自评在事务结束前都须保持授权。"""
        c = self.case
        source = self._capture()
        with self._compete():
            c.cmd(f"link {c.decision} 1 支持 {source} 1 确认来源")
        with self._compete():
            c.cmd(f"revise {c.decision} 2 更正判断")
        with self._compete():
            c.cmd(f"learn mark {c.decision} 3 已掌握")
        with c.store._transaction() as db:
            self.assertFalse(sensitive_inputs(db, [(c.decision, 1)]))
            self.assertTrue(sensitive_inputs(db, [(c.decision, 3)]))

    def test_locked_grant_does_not_block_independent_answer(self) -> None:
        """同项目下普通收录独立完成，受限写入超时不落库，解锁后可重试。"""
        c = self.case
        with closing(open_sqlite(self.memory)) as other:
            other.execute("BEGIN IMMEDIATE")
            with self.assertRaisesRegex(ValueError, "授权"):
                self._capture()
            plain = _answer_state()
            plain["turn_id"] = "no-profile"
            capture_answer(c.store, _OWNER, plain, "finding", 1)
            self.assertEqual(len(c.store.timeline(c.pid)), 2)
        self._capture()
        self.assertEqual(len(c.store.timeline(c.pid)), 3)

    def test_reuse_hidden_revision(self) -> None:
        """公开首版去重时不得回传其他会话后来挂接受限来源的新版。"""
        c = self.case
        plain = _answer_state()
        item = capture_answer(c.store, "other-session", plain, "finding", 1)
        source = self._capture()
        c.cmd(f"link {item['id']} 1 限定 {source} 1 条件受限")
        c.cmd(f"revise {item['id']} 2 不公开的修订")
        with self.assertRaisesRegex(ValueError, "授权受限"):
            capture_answer(c.store, "other-session", plain, "finding", 1)

    def test_failure_before_commit_releases_lock(self) -> None:
        """实验性触发器中断项目写入，保留 SQLite 原始报错并确认回滚。"""
        c = self.case
        with c.store._transaction(write=True) as db:
            db.execute(
                """CREATE TRIGGER stop_snapshot BEFORE INSERT ON snapshot_access
                   BEGIN SELECT RAISE(ABORT, '模拟项目约束失败'); END"""
            )
        before = c.dump()
        with self.assertRaisesRegex(sqlite3.IntegrityError, "模拟项目约束失败"):
            self._capture()
        c.store = ProjectStore(c.store.path)
        self.assertEqual(before, c.dump())
        memory_command(c.data, _OWNER, "off")
        self.assertFalse(profile_snapshot(c.data, _OWNER)[1])
