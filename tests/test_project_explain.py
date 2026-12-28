"""在隔离项目中验证来源诊断和实际引用资格一致。"""

from __future__ import annotations

import re
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from papertrail.config import ROOT
from papertrail.project_branches import fork
from papertrail.project_capture import capture_answer
from papertrail.project_commands import prepare_question, project_command
from papertrail.project_visibility import profile_request
from papertrail.projects import ProjectStore
from papertrail.user_memory import memory_command
from tests.test_project_capture import _answer_state


class ProjectExplainTests(unittest.TestCase):
    """只走本机命令、合成手记和冻结快照，全程禁止外联。"""

    def setUp(self) -> None:
        """建两个绑定会话和一个无关项目。"""
        offline = patch("socket.socket.connect", side_effect=AssertionError("禁止外联"))
        offline.start()
        self.addCleanup(offline.stop)
        temp = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name)
        self.store = ProjectStore(self.data / "projects.sqlite3")
        self.pid = self.store.create("课题", thread_id="original-session")["id"]
        self.store.bind("other-session", self.pid)
        other = self.store.create("另一个项目", thread_id="elsewhere")["id"]
        self.foreign = self.store.add(other, "goal", "PT_FOREIGN", "elsewhere")["id"]
        self.decision = self.add("decision", "PT_DECISION")

    def add(self, kind: str, text: str) -> str:
        """建立当前项目中的本地记录。"""
        return self.store.add(self.pid, kind, text, "original-session")["id"]

    def cmd(self, request: str, thread: str = "original-session") -> str:
        """通过终端使用的命令派发入口执行。"""
        return project_command(self.store, thread, request)

    def dump(self) -> str:
        """比较项目库逻辑内容，排除诊断副作用。"""
        with self.store._transaction() as db:
            return "\n".join(db.iterdump())

    def authorized_finding(self) -> tuple[str, str]:
        """模拟一轮显式授权的已交付发现，不调用模型。"""
        thread = "original-session"
        memory_command(self.data, thread, "set 偏好 PT_PROFILE")
        _, preview = memory_command(self.data, thread, "use 偏好")
        memory_command(self.data, thread, "confirm", preview)
        _, pins = profile_request(self.data, thread)
        state = _answer_state()
        state["messages"] = [
            {"type": "ai", "data": {"response_metadata": {"note_sources": pins}}}
        ]
        key = capture_answer(self.store, thread, state, "finding", 1)["id"]
        self.cmd(f"link {self.decision} 1 限定 {key} 1 PT_REASON")
        return key, pins[0].split()[-1]

    def test_normal_note_and_input_budget(self) -> None:
        """核对单条挂载的真实容量，转义后的超长输入不可发送。"""
        text = self.cmd(f"explain {self.decision}")
        self.assertIn("本会话可预览引用", text)
        self.assertNotIn("PT_DECISION", text)
        capacity = int(re.search(r"最多 (\d+) 个字符", text)[1])
        prompt = prepare_question(
            self.store, "original-session", f"{self.decision} " + "题" * capacity
        )
        self.assertEqual(len(prompt), 8000)
        key = self.add("goal", '"' * 4500)
        self.assertIn("超出输入上限", self.cmd(f"explain {key}"))
        with self.assertRaises(ValueError):
            prepare_question(self.store, "original-session", f"{key} 问题")

    def test_revision_chain_and_retired_source(self) -> None:
        """只展开受影响路径，省略正文、理由和有效旁支。"""
        root = self.add("experiment", "PT_RUN")
        unrelated = self.add("experiment", "PT_UNRELATED")
        middle = self.add("failure", "PT_FAILURE")
        self.cmd(f"link {middle} 1 支持 {root} 1 PT_REASON")
        self.cmd(f"link {middle} 2 支持 {unrelated} 1 PT_OTHER")
        self.cmd(f"link {self.decision} 1 限定 {middle} 3 PT_CHAIN")
        self.cmd(f"revise {root} 1 PT_NEW", "other-session")
        before = self.dump()
        text = self.cmd(f"explain {self.decision}")
        self.assertEqual(before, self.dump())
        self.assertIn(f"{self.decision} v2 → {middle} v3", text)
        self.assertIn(f"{middle} v3 → {root} v1 · 来源已修订（当前 v2）", text)
        for secret in ("PT_", unrelated, self.foreign, "original-session"):
            self.assertNotIn(secret, text)
        self.cmd(f"link {middle} 3 支持 {root} 2 复核")
        self.cmd(f"link {self.decision} 2 限定 {middle} 4 核准")
        self.cmd(f"retire {root} 2 PT_REASON")
        self.assertIn("来源已停用", self.cmd(f"explain {self.decision}"))
        self.assertIn("本版本已停用", self.cmd(f"explain {root}"))

    def test_original_consent_revocation_and_local_restrictions(self) -> None:
        """同一快照分清原会话有效、其他会话受限与撤回后失效。"""
        key, grant = self.authorized_finding()
        self.assertIn("可预览引用", self.cmd(f"explain {self.decision}"))
        self.assertIn("不能直接作为", self.cmd(f"explain {key}"))
        before = self.dump()
        for request in (
            "pending",
            f"basis {self.decision}",
            f"explain {self.decision}",
        ):
            text = self.cmd(request, "other-session")
            self.assertIn("仅限原会话", text)
            for secret in ("PT_", grant, "original-session", self.foreign):
                self.assertNotIn(secret, text)
        self.assertEqual(before, self.dump())
        with self.assertRaises(ValueError):
            prepare_question(self.store, "other-session", f"{self.decision} 继续")
        memory_command(self.data, "original-session", "off")
        for thread in ("original-session", "other-session"):
            text = self.cmd(f"explain {self.decision}", thread)
            self.assertIn("资料授权已变化或不可用", text)
            self.assertNotIn("仅限原会话", text)
            self.assertNotIn(grant, text)
            self.assertNotIn("PT_", text)
            with self.assertRaises(ValueError):
                prepare_question(self.store, thread, f"{self.decision} 继续")

    def test_immutable_capture_source_and_review_update(self) -> None:
        """复核变更和首版输入更正分别给出可执行的指引。"""
        root = self.add("experiment", "PT_ROOT")
        state = _answer_state()
        state["question"] = prepare_question(
            self.store, "original-session", f"{root} 分析"
        )
        key = capture_answer(self.store, "original-session", state, "finding", 1)["id"]
        self.cmd(f"link {self.decision} 1 支持 {key} 1 PT_REASON")
        result = self.cmd(f"review {key} 1 证据不足 PT_REVIEW")
        self.cmd(result.splitlines()[-1].removeprefix("/project "))
        text = self.cmd(f"explain {self.decision}")
        self.assertIn(f"/project reviews {key}", text)
        self.cmd(f"revise {root} 1 PT_CORRECTION")
        text = self.cmd(f"explain {self.decision}")
        self.assertIn(f"{key} v1 → {root} v1", text)
        self.assertIn("首版输入不可替换", text)
        self.assertNotIn("PT_", text)

    def test_legacy_snapshot_and_fork(self) -> None:
        """旧版缺失来源标记与分支拷贝均只展示本项目编号。"""
        key, _ = self.authorized_finding()
        branch = fork(
            self.store, "branch", self.pid, len(self.store.timeline(self.pid)), "新分支"
        )
        entries = {row["kind"]: row["id"] for row in self.store.items(branch["id"])}
        result = self.cmd(f"explain {entries['decision']}", "branch")
        self.assertIn("跨分支待确认", result)
        self.assertIn("跨分支副本", result)
        self.assertIn(entries["finding"], result)
        for secret in (key, self.decision, "PT_", "original-session"):
            self.assertNotIn(secret, result)
        with self.store._transaction(write=True) as db:
            db.execute("DELETE FROM snapshot_access WHERE item_id=?", (key,))
        self.assertIn("旧版或跨分支输入无法核验", self.cmd(f"explain {self.decision}"))

    def test_detached_and_rechecked(self) -> None:
        """解除模型来源时给出修订入口，原样重写仍拦截，恢复依据后可引用。"""
        key, _ = self.authorized_finding()
        output = self.cmd(f"link {self.decision} 2 移除 {key} 1 PT_REMOVE")
        for result in (
            output,
            self.cmd(f"basis {self.decision}"),
            self.cmd(f"explain {self.decision}"),
        ):
            self.assertIn(f"/project revise {self.decision} 3", result)
            self.assertIn("原样重写仍会拦截", result)
        self.cmd(f"revise {self.decision} 3 PT_DECISION")
        result = self.cmd(f"explain {self.decision}")
        self.assertIn("仍沿用原判断", result)
        self.assertNotIn("PT_", result)
        self.cmd(f"link {self.decision} 4 支持 {key} 1 核对后恢复")
        self.assertIn("可预览引用", self.cmd(f"explain {self.decision}"))
        self.cmd(f"link {self.decision} 5 移除 {key} 1 重新判断")
        self.cmd(f"revise {self.decision} 6 独立核验后调整了决策")
        self.assertIn("可预览引用", self.cmd(f"explain {self.decision}"))

    def test_scope_errors(self) -> None:
        """未知、跨项目、未绑定或附加参数均拒绝。"""
        for request in ("explain", f"explain {self.foreign}", "explain x y"):
            with self.assertRaises(ValueError) as caught:
                self.cmd(request)
            self.assertNotIn(self.foreign, str(caught.exception))
        with self.assertRaises(ValueError):
            self.cmd(f"explain {self.decision}", "unbound")

    def test_bounded_cycle_and_many_inputs(self) -> None:
        """直接构造旧库异常环和大量并行依据，避免递归失控与无限输出。"""
        leaf = self.add("decision", "PT_LEAF")

        def edge(db: sqlite3.Connection, target: str, source: str, copied: int) -> None:
            """模拟旧版关系表的异常写入。"""
            db.execute(
                "INSERT INTO claim_links VALUES(?,?,1,?,1,'限定','私有',0,?)",
                (self.pid, target, source, copied),
            )

        with self.store._transaction(write=True) as db:
            edge(db, self.decision, leaf, 1)
            edge(db, leaf, self.decision, 0)
        result = self.cmd(f"explain {self.decision}")
        self.assertEqual(result.count(" → "), 2)
        with self.store._transaction(write=True) as db:
            for _ in range(54):
                row = self.store._insert_item(
                    db, self.pid, "goal", "PT_HIDDEN", "original-session"
                )
                edge(db, self.decision, row["id"], 1)
        text = self.cmd(f"explain {self.decision}")
        self.assertIn("路径已截断", text)
        self.assertEqual(text.count(" → "), 48)
        self.assertNotIn("PT_HIDDEN", text)
