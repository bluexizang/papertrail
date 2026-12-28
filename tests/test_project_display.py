"""用同一项目两个会话检查终端历史、当前手记与来源核对。"""

from __future__ import annotations

import sqlite3
import unittest
from contextlib import closing

from papertrail.project_branches import fork
from papertrail.project_capture import capture_answer
from papertrail.project_commands import prepare_question
from papertrail.project_display import blocked_versions
from papertrail.project_source_audit import source_audit_command
from papertrail.projects import ProjectStore, register_snapshot_access
from papertrail.user_memory import memory_command
from tests import test_project_explain as examples
from tests.test_project_capture import _answer_state

_OWNER = "original-session"
_OTHER = "other-session"
_PROTECTED = ("PT_DERIVED", "PT_LINK", "PT_REASON", "验证集准确率提升", "p:1")


class ProjectDisplayTests(unittest.TestCase):
    """合成的冻结发现、两层判断与独立手记共用真实项目库。"""

    def setUp(self) -> None:
        """构造独立会话，只有原会话同意使用偏好。"""
        c = self.case = examples.ProjectExplainTests()
        c.setUp()
        self.addCleanup(c.doCleanups)
        self.source, self.grant = c.authorized_finding()
        c.cmd(f"revise {c.decision} 2 PT_DERIVED")
        self.downstream = c.add("failure", "独立原因")
        c.cmd(f"link {self.downstream} 1 支持 {c.decision} 3 PT_LINK")
        c.cmd(f"revise {self.downstream} 2 PT_DERIVED_2")
        self.public = c.add("goal", "PT_SHARED")
        self.stop = len(c.store.timeline(c.pid))
        with closing(sqlite3.connect(c.data / "library.sqlite3")) as db, db:
            db.execute("CREATE TABLE passages(paper_id TEXT,chunk_id TEXT,text TEXT)")

    def _check_hidden(self, thread: str) -> None:
        c = self.case
        for command in (
            "status",
            "overview",
            "export",
            "timeline",
            f"at {self.stop}",
            "pending",
            f"impact {self.source}",
            f"history {self.source}",
            f"history {c.decision}",
            f"history {self.downstream}",
            f"basis {c.decision} 2",
            f"basis {self.downstream} 3",
            "check all",
        ):
            with self.subTest(thread=thread, command=command):
                text = c.cmd(command, thread)
                for secret in (*_PROTECTED, self.grant):
                    self.assertNotIn(secret, text)
                if command in {"status", "overview", "export", "timeline"}:
                    self.assertIn("PT_SHARED", text)
        for command in ("source", "check"):
            with self.subTest(thread=thread, command=command):
                with self.assertRaisesRegex(ValueError, "授权|受限"):
                    c.cmd(f"{command} {self.source}", thread)

    def test_no_profile_transfer(self) -> None:
        """同项目另一会话的浏览、来源核查和批量核对均不继承授权。"""
        c = self.case
        before = c.dump()
        self._check_hidden(_OTHER)
        self.assertEqual(before, c.dump())
        self.assertIn("PT_DERIVED_2", c.cmd("overview"))
        self.assertIn("PT_LINK", c.cmd(f"basis {self.downstream} 3"))
        self.assertIn("p:1", c.cmd(f"source {self.source}"))
        self.assertIn("p:1", c.cmd("check all"))
        self.assertIn("PT_DERIVED", c.cmd(f"at {self.stop}"))
        self.assertIn("PT_DERIVED_2", c.cmd("timeline"))
        self.assertEqual(before, c.dump())

    def test_revocation_and_reauthorization(self) -> None:
        """撤回并再次确认同一个值后，旧正文、旧理由和旧证据都不能恢复。"""
        c = self.case
        original = c.store.snapshot(c.pid, self.source)
        memory_command(c.data, _OWNER, "off")
        c.store = ProjectStore(c.store.path)
        for thread in (_OTHER, _OWNER):
            self._check_hidden(thread)
            self.assertIn("授权", c.cmd("pending", thread))
        _, preview = memory_command(c.data, _OWNER, "use 偏好")
        memory_command(c.data, _OWNER, "confirm", preview)
        self._check_hidden(_OWNER)
        self.assertEqual(original, c.store.snapshot(c.pid, self.source))

    def test_no_cross_session_mutation(self) -> None:
        """不能通过追加修订、关联、停用或新的核查确认来操作他人受限记录。"""
        c = self.case
        plain = c.add("decision", "普通判断")
        before = c.dump()
        for command in (
            f"revise {self.source} 1 其他内容",
            f"revise {c.decision} 3 新的手记",
            f"link {plain} 1 支持 {self.source} 1 不得越权",
            f"link {c.decision} 3 移除 {self.source} 1 不能绕过",
            f"retire {c.decision} 3 不能操作",
        ):
            with self.subTest(command=command):
                with self.assertRaises(ValueError):
                    c.cmd(command, _OTHER)
        self.assertEqual(c.dump(), before)

    def test_hidden_retirement_reason(self) -> None:
        """手记停用原因与出现该原因的具体版本使用相同的可见条件。"""
        c = self.case
        c.cmd(f"retire {c.decision} 3 PT_REASON_PRIVATE")
        c.cmd(f"retire {self.public} 1 PT_REASON_SHARED")
        self.assertIn("PT_REASON_PRIVATE", c.cmd("retired"))
        for command in (f"history {c.decision}", "retired"):
            self.assertNotIn("PT_REASON_PRIVATE", c.cmd(command, _OTHER))
        memory_command(c.data, _OWNER, "off")
        for thread in (_OWNER, _OTHER):
            self.assertNotIn("PT_REASON_PRIVATE", c.cmd("retired", thread))
            self.assertIn("PT_REASON_SHARED", c.cmd("retired", thread))

    def test_audit_revoked_between_preview_and_confirmation(self) -> None:
        """真实索引缺失一段原文。用户撤权后旧核查码失效。"""
        c = self.case
        result = source_audit_command(c.store, _OWNER, "audit-source", "all", ["p"])
        self.assertIn("p:1", result)
        command = result.splitlines()[-1].removeprefix("/project ")
        action, token = command.split(maxsplit=1)
        self.assertEqual(action, "audit-source-save")
        before = c.dump()
        with self.assertRaises(ValueError):
            source_audit_command(c.store, _OTHER, "audit-source", "all", ["p"])
        memory_command(c.data, _OWNER, "off")
        with self.assertRaises(ValueError):
            source_audit_command(c.store, _OWNER, action, token, ["p"])
        self.assertEqual(c.dump(), before)

    def test_independent_rewrite_keeps_old_versions_restricted(self) -> None:
        """解除关系后独立重写可以展示，不能由此展开旧版或曾绑定的理由。"""
        c = self.case
        c.cmd(f"link {c.decision} 3 移除 {self.source} 1 PT_LINK_OLD")
        c.cmd(f"revise {c.decision} 4 PT_INDEPENDENT")
        for command in (f"history {c.decision}", "timeline", "status"):
            with self.subTest(command=command):
                text = c.cmd(command, _OTHER)
                self.assertIn("PT_INDEPENDENT", text)
                self.assertNotIn("PT_DERIVED", text)
        self.assertNotIn("PT_LINK_OLD", c.cmd(f"basis {c.decision} 4", _OTHER))
        self.assertEqual(c.store.timeline(c.pid)[-1]["sequence"], self.stop + 2)

    def test_earlier_copies_check_original_version(self) -> None:
        """模拟旧库把间接依赖的首版标为无需授权，连续两次分叉仍须隐藏。"""
        c = self.case
        state = _answer_state()
        state["question"] = prepare_question(c.store, _OWNER, f"{c.decision} 继续")
        key = capture_answer(c.store, _OWNER, state, "hypothesis", 1)["id"]
        c.store.revise(c.pid, key, 1, "PT_DERIVED_HYPOTHESIS", _OWNER)
        project = c.pid
        for thread in ("branch-one", "branch-two"):
            project = fork(
                c.store, thread, project, len(c.store.timeline(project)), thread
            )["id"]
            copied = next(
                row["id"]
                for row in c.store.items(project)
                if row["kind"] == "hypothesis"
            )
            with c.store._transaction(write=True) as db:
                db.execute(
                    "INSERT OR REPLACE INTO snapshot_access VALUES(?, '[]')",
                    (copied,),
                )
            before = c.dump()
            with c.store._transaction() as db:
                register_snapshot_access(db, c.data, thread)
                hidden = blocked_versions(db, project)
                self.assertIn((copied, 1), hidden)
                self.assertIn((copied, 2), hidden)
                self.assertNotIn((key, 1), hidden)
            self.assertNotIn("训练时长可能影响", c.cmd("timeline", thread))
            with self.assertRaisesRegex(ValueError, "授权受限"):
                c.cmd(f"source {copied}", thread)
            self.assertEqual(before, c.dump())
