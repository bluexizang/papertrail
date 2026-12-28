"""在合成索引和两个绑定会话间检查核查预览、影响传播与撤权。"""

from __future__ import annotations

import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import patch

from papertrail.project_lookup import lookup
from papertrail.project_source_audit import _inspect
from papertrail.projects import register_snapshot_access
from papertrail.storage import open_sqlite
from papertrail.user_memory import _execute, memory_command, profile_snapshot
from tests import test_project_source_audit as fixtures


class SourceAuditAccessTests(unittest.TestCase):
    """同一普通来源影响公开判断和另外两层受限判断。"""

    def setUp(self) -> None:
        """由真实摘录建立可见与不可见的并行下游链。"""
        self.case = case = fixtures.ProjectSourceAuditTests()
        self.addCleanup(case.doCleanups)
        case.setUp()
        self.store = case.store
        self.folder = case.library.parent
        self.memory = self.folder / "user_memory.sqlite3"
        self.source = case.source
        memory_command(self.folder, "a", "set 偏好 合成偏好")
        _, pending = memory_command(self.folder, "a", "use 偏好")
        memory_command(self.folder, "a", "confirm", pending)
        self.private = self.store.save_snapshot(
            case.pid,
            "a",
            "finding",
            "私有条件",
            dict(case.snapshot, turn_id="private", tool_call_id="synthetic"),
            profile_grants=profile_snapshot(self.folder, "a")[1],
        )["id"]
        case.cmd(f"link {case.first} 2 限定 {self.private} 1 私有理由")
        case.cmd(f"link {case.second} 2 支持 {case.first} 3 私有推导")
        self.shared = self.store.add(case.pid, "decision", "独立判断", "a")["id"]
        case.cmd(f"link {self.shared} 1 支持 {self.source} 1 公开理由")
        case.edit("训练时长已变更")
        self.command = f"audit-source {self.source}"

    def run_cmd(self, command: str, thread: str = "a") -> str:
        """使用终端的项目资料命令入口。"""
        return lookup(self.store, thread, command, ["p"])

    def confirm(self, text: str) -> str:
        """从实际预览复制确认行。"""
        line = text.splitlines()[-1]
        self.assertTrue(line.startswith("/project audit-source-save "))
        return line.removeprefix("/project ")

    def hidden(self, output: str) -> None:
        """不可展示的两层记录不透露标识、版本或正文。"""
        self.assertIn("受限判断已隐藏", output)
        for value in (
            self.case.first,
            self.case.second,
            self.private,
            "v3",
            "私有理由",
            "固定训练轮数",
            "旧条件不适用",
            "私有推导",
        ):
            self.assertNotIn(value, output)

    def unchanged(self) -> None:
        """确认失败不可留下部分停用。"""
        with self.store._transaction() as db:
            for table in ("source_invalidations", "retired_notes"):
                self.assertEqual(
                    db.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0
                )

    def test_public_source_reaches_hidden_descendants(self) -> None:
        """乙可停用普通来源，甲重开连接后能看到两层待复核判断。"""
        case = self.case
        with self.store._transaction() as db:
            register_snapshot_access(db, self.folder, "a")
            self.assertIsNone(db.execute("SELECT id FROM pending_claims").fetchone())
        preview = self.run_cmd("audit-source all", "b")
        self.hidden(preview)
        self.assertIn(self.shared, preview)
        with closing(open_sqlite(self.memory)) as other:
            other.execute("BEGIN IMMEDIATE")
            receipt = self.run_cmd(self.confirm(preview), "b")
        self.hidden(receipt)
        self.assertIn(self.shared, receipt)
        with self.store._transaction() as db:
            register_snapshot_access(db, self.folder, "a")
            self.assertEqual(
                {r[0] for r in db.execute("SELECT id FROM pending_claims")},
                {case.first, case.second, self.shared},
            )
            self.assertEqual(
                [r[0] for r in db.execute("SELECT item_id FROM source_invalidations")],
                [self.source],
            )

    def test_revoke_changes_public_preview(self) -> None:
        """即使来源和下游版本均未变，撤回显示权限后仍须重新预览。"""
        preview = self.run_cmd(self.command)
        self.assertIn(self.case.first, preview)
        self.assertIn(self.case.second, preview)
        memory_command(self.folder, "a", "off")
        with self.assertRaises(ValueError):
            self.run_cmd(self.confirm(preview))
        self.unchanged()
        new = self.run_cmd(self.command)
        self.hidden(new)
        self.hidden(self.run_cmd(self.confirm(new)))

    def revoke_after_read(self, *args: Any) -> tuple[list[str], str] | None:
        """先执行实际索引校验，再由独立连接完成撤权。"""
        result = _inspect(*args)
        memory_command(self.folder, "a", "off")
        return result

    def test_revoke_while_inspecting(self) -> None:
        """索引读取期间另一连接撤权，旧缓存不能用于批量写入。"""
        pending = self.confirm(self.run_cmd("audit-source all"))
        with patch(
            "papertrail.project_source_audit._inspect",
            side_effect=self.revoke_after_read,
        ):
            with self.assertRaises(ValueError):
                self.run_cmd(pending)
        self.unchanged()

    def test_preview_rechecks_before_return(self) -> None:
        """在核查普通来源的过程中撤权，不再返回旧的下游信息。"""

        with patch(
            "papertrail.project_source_audit._inspect",
            side_effect=self.revoke_after_read,
        ):
            with self.assertRaisesRegex(ValueError, "授权"):
                self.run_cmd(self.command)
        self.hidden(self.run_cmd(self.command))
        self.unchanged()

    def test_hidden_revision_still_invalidates_confirmation(self) -> None:
        """隐藏判断的版本仍参与确认码，不能因隐藏而跳过版本比较。"""
        pending = self.confirm(self.run_cmd(self.command, "b"))
        self.store.revise(self.case.pid, self.case.second, 3, "受限修订", "a")
        with self.assertRaises(ValueError):
            self.run_cmd(pending, "b")
        self.unchanged()
        output = self.run_cmd(self.command, "b")
        self.hidden(output)
        self.assertNotIn("v4", output)
        self.assertNotIn("受限修订", output)
        self.assertNotEqual(self.confirm(output), pending)

    def test_timeout_retry_and_no_partial_writes(self) -> None:
        """直接检查受限来源须等资料锁；第二笔写入失败时整批回滚。"""
        pending = self.confirm(self.run_cmd(f"audit-source {self.private}"))
        with closing(open_sqlite(self.memory)) as other:
            other.execute("BEGIN IMMEDIATE")
            with self.assertRaisesRegex(ValueError, "授权"):
                self.run_cmd(pending)
        self.unchanged()
        with self.store._transaction(write=True) as db:
            db.execute(
                "CREATE TRIGGER fault BEFORE INSERT ON source_invalidations "
                "BEGIN SELECT RAISE(ABORT, 'fault'); END"
            )
        with self.assertRaises(sqlite3.IntegrityError):
            self.run_cmd(pending)
        self.unchanged()
        with self.store._transaction(write=True) as db:
            db.execute("DROP TRIGGER fault")
        self.assertIn("已停用", self.run_cmd(pending))

    def test_keep_guard_until_commit(self) -> None:
        """受限信息只来自下游也必须持锁到项目实际提交。"""
        pending = self.confirm(self.run_cmd(self.command))
        events: list[str] = []

        def instrument(path: Path, **options: Any) -> sqlite3.Connection:
            """仅监测发生了停用写入的项目连接。"""
            db = open_sqlite(path, **options)
            inserted = False

            def observe(statement: str) -> None:
                """通过另一连接尝试提交实际授权撤回。"""
                nonlocal inserted
                sql = statement.strip().upper()
                if sql.startswith("INSERT INTO SOURCE_INVALIDATIONS"):
                    inserted = True
                if not inserted or sql != "COMMIT":
                    return
                try:
                    with (
                        closing(open_sqlite(self.memory, timeout=0.05)) as other,
                        other,
                    ):
                        other.execute("BEGIN IMMEDIATE")
                        _execute(other, "a", "off", None)
                    events.append("已撤回")
                except sqlite3.OperationalError as error:
                    events.append("已锁定" if "locked" in str(error) else str(error))

            if path == self.store.path:
                db.set_trace_callback(observe)
            return db

        with patch("papertrail.projects.open_sqlite", side_effect=instrument):
            self.assertIn("已停用", self.run_cmd(pending))
        self.assertEqual(events, ["已锁定"])
        memory_command(self.folder, "a", "off")
        self.assertFalse(profile_snapshot(self.folder, "a")[1])
