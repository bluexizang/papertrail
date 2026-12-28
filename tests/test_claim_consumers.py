"""项目材料消费的授权、失效、历史版本和导出竞态回归。"""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import patch

from papertrail import project_brief, project_weekly
from papertrail.desktop_project import _read_project
from papertrail.local_export import write_markdown
from papertrail.project_branches import fork
from papertrail.project_commands import project_command
from papertrail.projects import ProjectStore
from papertrail.user_memory import memory_command
from tests import test_project_explain as fixtures


class ClaimConsumerTests(unittest.TestCase):
    """在两个会话和独立分支上复核受限发现及下游决策。"""

    def setUp(self) -> None:
        """只在临时库通过真实用户资料确认和回答收录建立限定关系。"""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = ProjectStore(self.root / "projects.sqlite3")
        self.owner = "original-session"
        self.other = "other-session"
        self.pid = self.store.create("合成项目", thread_id=self.owner)["id"]
        self.store.bind(self.other, self.pid)
        self.key = self.store.add(self.pid, "decision", "PT_DECISION", self.owner)["id"]
        self.clean = self.store.add(self.pid, "goal", "PT_CLEAN", self.owner)["id"]
        fixture = fixtures.ProjectExplainTests()
        fixture.store, fixture.data, fixture.pid, fixture.decision = (
            self.store,
            self.root,
            self.pid,
            self.key,
        )
        self.source, _ = fixture.authorized_finding()
        self.exports = self.root / "exports"

    def cmd(self, command: str, thread: str | None = None) -> str:
        """执行真实项目派发入口，确认码完全沿用预览返回值。"""
        return project_command(
            self.store, thread or self.owner, command.removeprefix("/project ")
        )

    def revoke(self) -> None:
        """撤销原会话授权，不更改条目正文或修订版本。"""
        memory_command(self.root, self.owner, "off")

    def test_other_session_rejected_and_owner_recovers(self) -> None:
        """会话不同即使同绑项目也不能展开受限材料，自评和回复不能绕过。"""
        self.assertIn("仅限原会话", self.cmd("status", self.other))
        self.assertIn("PT_DECISION", self.cmd("defense " + self.key))
        self.cmd(f"learn mark {self.key} 2 已掌握")
        for request in [
            "defense " + self.key,
            "brief defense " + self.key,
            "brief meeting " + self.source,
            f"learn mark {self.key} 2 已掌握",
        ]:
            with self.subTest(request=request), self.assertRaises(ValueError):
                self.cmd(request, self.other)
        for request in ["weekly", "learn"]:
            text = self.cmd(request, self.other)
            self.assertIn("PT_CLEAN", text)
            self.assertNotIn("PT_DECISION", text)
            self.assertNotIn("验证集准确率提升", text)
        route = _read_project(self.store.path, self.other, 1, learning=True)
        self.assertEqual((route["total"], route["mastered"]), (1, 0))
        self.assertEqual(route["items"][0]["id"], self.clean)
        self.store = ProjectStore(self.store.path)
        self.assertIn("PT_DECISION", self.cmd("defense"))
        self.assertIn("已掌握 1/3", self.cmd("learn"))
        for command in ["weekly", "brief defense " + self.key]:
            preview = self.cmd(command)
            path = Path(self.cmd(preview.splitlines()[-1]).splitlines()[-1])
            self.assertIn("PT_DECISION", path.read_text(encoding="utf8"))

    def test_revoke_after_preview(self) -> None:
        """旧确认码失效，同值重新授权不应恢复原快照。"""
        commands = ["weekly", "brief defense " + self.key]
        previews = [self.cmd(command).splitlines()[-1] for command in commands]
        self.cmd("defense " + self.key)
        self.revoke()
        self.store = ProjectStore(self.store.path)
        for request in [*previews, "defense", f"learn mark {self.key} 2 已掌握"]:
            with self.subTest(request=request), self.assertRaises(ValueError):
                self.cmd(request)
        self.assertFalse(self.exports.exists())
        _, preview = memory_command(self.root, self.owner, "use 偏好")
        memory_command(self.root, self.owner, "confirm", preview)
        weekly = self.cmd("weekly")
        self.assertNotIn("PT_DECISION", weekly)
        self.assertIn("依据待复核", weekly)
        path = Path(self.cmd(weekly.splitlines()[-1]).splitlines()[-1])
        self.assertNotIn("PT_DECISION", path.read_text(encoding="utf8"))
        self.assertIn("PT_CLEAN", path.read_text(encoding="utf8"))
        self.assertNotIn("PT_DECISION", self.cmd("learn"))

    def test_detached_branch_and_retirement(self) -> None:
        """沿用原正文解除关系以及再派生分支都不能消除复核要求。"""
        self.cmd(f"link {self.key} 2 移除 {self.source} 1 重新核查")
        fork(
            self.store,
            "child",
            self.pid,
            len(self.store.timeline(self.pid)),
            "临时分支",
        )
        for thread in [self.owner, "child"]:
            with self.subTest(thread=thread):
                self.assertIn("待复核", self.cmd("pending", thread))
                self.assertNotIn("PT_DECISION", self.cmd("weekly", thread))
                self.assertNotIn("PT_DECISION", self.cmd("learn", thread))
        self.cmd(f"retire {self.key} 3 PT_REASON")
        weekly = self.cmd("weekly")
        self.assertIn("已停用", weekly)
        self.assertNotIn("PT_REASON", weekly)
        self.cmd(f"retire {self.clean} 1 PT_PUBLIC_REASON")
        self.assertNotIn("PT_CLEAN", self.cmd("learn"))
        self.assertIn("PT_PUBLIC_REASON", self.cmd("weekly"))
        with self.assertRaises(ValueError):
            self.cmd(f"learn mark {self.clean} 1 已掌握")

    def test_weekly_keeps_historical_version_and_live_authority(self) -> None:
        """下周解除关系不改变上周事实，历史版仍需按其原始来源核对授权。"""
        with self.store._transaction(write=True) as db:
            db.execute("UPDATE item_revisions SET created_at='2026-12-14 01:00:00'")
        before = self.cmd("weekly 2026-12-15")
        self.assertIn("PT_DECISION", before)
        self.cmd(f"link {self.key} 2 移除 {self.source} 1 重新核查")
        self.assertEqual(self.cmd("weekly 2026-12-15"), before)
        self.assertNotIn("PT_DECISION", self.cmd("weekly 2026-12-15", self.other))
        self.revoke()
        self.assertNotIn("PT_DECISION", self.cmd("weekly 2026-12-15"))
        with self.assertRaises(ValueError):
            self.cmd(before.splitlines()[-1])

    def test_revoke_during_confirmation(self) -> None:
        """在内存报告已生成而文件尚未写入的间隙撤权，应再次核验并停止。"""
        confirm = self.cmd("weekly").splitlines()[-1]
        original = project_weekly._report

        def revoke_after_report(*args: Any, **kwargs: Any) -> str:
            report = original(*args, **kwargs)
            self.revoke()
            return report

        with patch.object(project_weekly, "_report", side_effect=revoke_after_report):
            with self.assertRaisesRegex(ValueError, "授权"):
                self.cmd(confirm)
        self.assertFalse(self.exports.exists())

    def test_missing_profile_does_not_block_standalone_materials(self) -> None:
        """资料库未建立时，独立条目仍能正常学习和导出，读取不能创建资料库。"""
        data = self.root / "standalone"
        self.store = ProjectStore(data / "projects.sqlite3")
        project = self.store.create("独立", thread_id=self.owner)["id"]
        key = self.store.add(project, "goal", "PT_STANDALONE", self.owner)["id"]
        self.assertIn("PT_STANDALONE", self.cmd("learn"))
        for request in ["weekly", "brief meeting " + key]:
            preview = self.cmd(request)
            path = Path(self.cmd(preview.splitlines()[-1]).splitlines()[-1])
            self.assertIn("PT_STANDALONE", path.read_text(encoding="utf8"))
        self.assertFalse((data / "user_memory.sqlite3").exists())

    def test_locked_save_and_retry(self) -> None:
        """独立连接模拟并发写锁，确认超时不落盘，重试只在写入时阻止撤权。"""
        path = self.root / "user_memory.sqlite3"
        confirm = self.cmd("brief defense " + self.key).splitlines()[-1]
        with closing(sqlite3.connect(path, timeout=0)) as rival:
            rival.execute("BEGIN IMMEDIATE")
            with self.assertRaisesRegex(ValueError, "授权"):
                self.cmd(confirm)
            self.assertFalse(self.exports.exists())
            rival.rollback()

            def write(*args: Any) -> str:
                with self.assertRaisesRegex(sqlite3.OperationalError, "locked"):
                    rival.execute("BEGIN IMMEDIATE")
                return write_markdown(*args)

            with patch.object(project_brief, "write_markdown", side_effect=write):
                output = self.cmd(confirm)
            rival.execute("BEGIN IMMEDIATE")
            rival.rollback()
        target = Path(output.splitlines()[-1])
        self.assertIn("PT_DECISION", target.read_text(encoding="utf8"))
        self.revoke()
        with self.assertRaises(ValueError):
            self.cmd(confirm)
        self.assertIn("PT_DECISION", target.read_text(encoding="utf8"))
