"""用合成项目核对导出、版本时间线和当前影响范围。"""

from __future__ import annotations

import sqlite3
import unittest
from pathlib import Path
from unittest.mock import patch

from papertrail.project_branches import fork
from papertrail.project_commands import project_command
from papertrail.project_explain import session_restrictions
from tests import test_project_claims as claims
from tests import test_project_explain as explain


class ProjectHistoryVisibilityTests(unittest.TestCase):
    """验证只读展示一致，不将历史登记计入当前影响。"""

    def setUp(self) -> None:
        """建立两份支持、一条反例及关联的决策。"""
        self.case = claims.ClaimDependenciesTests()
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)
        self.case.chain()

    def test_retirement_relink_and_version_history(self) -> None:
        """停用绑定在具体版本，只有当前判断显示待复核。"""
        c = self.case
        c.cmd(f"retire {c.first} 1 原划分重复", "b")
        before = c.store.timeline(c.pid)
        for command in ("status", "export"):
            text = c.cmd(command)
            self.assertEqual(text.count("[待复核]"), 2)
            self.assertEqual(text.count("[已停用]"), 1)
            self.assertIn("PT_INDEPENDENT", text)
            self.assertNotIn("原划分重复", text)
        history = c.cmd(f"history {c.failure}")
        self.assertEqual(history.count("[待复核]"), 1)
        self.assertEqual(history.count("[历史版本]"), 3)
        for version in (2, 3, 4):
            self.assertIn(f"/project basis {c.failure} {version}", history)
        self.assertIn("停用原因：原划分重复", c.cmd(f"history {c.first}"))
        self.assertEqual(before, c.store.timeline(c.pid))
        c.cmd(f"revise {c.first} 1 新的划分")
        history = c.cmd(f"history {c.first}")
        self.assertIn("[历史版本] [已停用]", history)
        self.assertNotIn("[已停用]", history.split("[当前版本]")[1])
        latest = c.cmd("export")
        self.assertIn("新的划分", latest)
        self.assertNotIn("[已停用]", latest)
        self.assertNotIn("原划分少数类下降13点", latest)
        self.assertEqual(latest.count("[待复核]"), 2)
        c.cmd(f"link {c.failure} 4 支持 {c.first} 2 更正后复查")
        self.assertEqual(c.cmd("export").count("[待复核]"), 1)
        self.assertIn("原划分少数类下降13点", c.cmd(f"basis {c.failure} 4"))

    def test_removed_source_keeps_history_separate_from_live_diamond(self) -> None:
        """移除后只给旧登记入口，不能重复计数或撤销另一条支持。"""
        c = self.case
        right = c.add("decision", "右支")
        joint = c.add("decision", "汇合")
        c.cmd(f"link {right} 1 支持 {c.failure} 4 另一条路线")
        c.cmd(f"link {joint} 1 支持 {right} 2 右路")
        c.cmd(f"link {joint} 2 限定 {c.decision} 2 左路")
        with self.assertRaisesRegex(ValueError, "循环"):
            c.cmd(f"link {c.failure} 4 支持 {joint} 3 反向依赖")
        c.cmd(f"retire {c.first} 1 数据订正")
        self.assertEqual(c.cmd(f"impact {c.first}").count("[待复核]"), 4)
        self.assertIn("整个判断", c.cmd(f"impact {c.second}"))
        c.cmd(f"link {c.failure} 4 移除 {c.first} 1 不再沿用")
        removed = c.cmd(f"impact {c.first}")
        self.assertIn(f"/project basis {c.failure} 4", removed)
        self.assertIn(f"/project impact {c.failure}", removed)
        self.assertNotIn("[待复核]", removed)
        self.assertNotIn("不再沿用", removed)
        self.assertEqual(c.cmd(f"impact {c.failure}").count("[待复核]"), 3)
        self.assertEqual(c.cmd("export").count("[待复核]"), 3)
        basis = c.cmd(f"basis {c.failure}")
        self.assertIn(f"[支持] {c.second} v1 · 版本相符", basis)
        self.assertIn(f"[反驳] {c.counter} v1 · 版本相符", basis)
        c.cmd(f"link {c.failure} 5 支持 {c.second} 1 复核第二条")
        self.assertIn(f"/project basis {c.failure} 4", c.cmd(f"impact {c.first}"))
        with self.assertRaises(ValueError):
            c.cmd(f"history {c.foreign}")

    def test_branch_mapping_reports_local_retirement(self) -> None:
        """映射本身待确认时，也要提示分支内的来源停用状态。"""
        c = self.case
        c.cmd(f"retire {c.first} 1 本项目原因")
        child = fork(c.store, "kid", c.pid, len(c.store.timeline(c.pid)), "分支")
        copied = {r["text"]: r["id"] for r in c.store.items(child["id"])}
        key = copied["类别对齐损害尾类 PT_DEP_FAIL"]
        source = copied["原划分少数类下降13点"]
        basis = c.cmd(f"basis {key}", "kid")
        self.assertIn("跨分支待确认，映射来源已停用", basis)
        self.assertIn(f"/project history {source}", basis)
        self.assertNotIn(c.first, basis)
        self.assertNotIn("本项目原因", c.cmd(f"history {source}", "kid"))
        c.cmd(f"link {key} 1 移除 {source} 1 分支决定", "kid")
        self.assertIn("[待复核]", c.cmd(f"history {key}", "kid"))
        self.assertIn("来源已停用", c.cmd(f"basis {c.failure}"))

    def test_writer_commits_during_export(self) -> None:
        """读事务中另一个连接修订来源，本次仍须展示旧正文和旧状态。"""
        c = self.case
        c.cmd(f"retire {c.first} 1 旧版已停用")

        def concurrent_write(
            db: sqlite3.Connection, data: Path, project: str, thread: str
        ) -> set[str]:
            """故意在授权核对和读取条目之间提交新版。"""
            restricted = session_restrictions(db, data, project, thread)
            c.store.revise(project, c.first, 1, "并发新版", "b")
            return restricted

        with patch("papertrail.project_claims.session_restrictions", concurrent_write):
            first = c.cmd("export")
        self.assertIn("原划分少数类下降13点", first)
        self.assertIn("[已停用]", first)
        self.assertNotIn("并发新版", first)
        second = c.cmd("export")
        self.assertIn("并发新版", second)
        self.assertNotIn("[已停用]", second)

    def test_session_limited_content_hidden(self) -> None:
        """受授权限制的条目在其他会话只显示本项目编号及限制。"""
        c = explain.ProjectExplainTests()
        c.setUp()
        self.addCleanup(c.doCleanups)
        source, grant = c.authorized_finding()
        c.cmd(f"revise {c.decision} 2 PT_REVISED")
        for request in (
            "status",
            "export",
            f"history {c.decision}",
            f"history {source}",
        ):
            text = project_command(c.store, "other-session", request)
            self.assertIn("[仅限原会话]", text)
            for secret in ("PT_", grant, "original-session"):
                self.assertNotIn(secret, text)
        old = c.cmd(f"basis {c.decision} 2", "other-session")
        self.assertIn("仅限原会话", old)
        self.assertNotIn("PT_REASON", old)
        self.assertIn("PT_REVISED", c.cmd("export"))
