"""验证撤销人工关系时，原正文不能借此丢掉模型输入的使用限制。"""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import patch

from langchain_core.messages import AIMessage

from papertrail.config import ROOT
from papertrail.project_branches import fork, merge
from papertrail.project_capture import capture_answer
from papertrail.project_claims import claim_command
from papertrail.project_memory import note_prompt
from papertrail.project_visibility import (
    profile_request,
    visible_messages,
    visible_notes,
)
from papertrail.projects import ProjectStore
from papertrail.user_memory import memory_command
from tests import test_project_memory as memory
from tests.test_harness import ScriptedModel
from tests.test_project_capture import _answer_state

_BODY = "因召回下降13点而停止对齐 PT_LINK_13"
_REVIEWED = "重新核对后下降3点，继续小范围实验 PT_LINK_03"


class DetachedClaimTests(unittest.TestCase):
    """创建跨会话判断与多级依赖，全部操作均在临时项目中进行。"""

    def setUp(self) -> None:
        """原手记通过真实项目预览交给已校验的结构化回答。"""
        temp = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "projects.sqlite3"
        self.store = ProjectStore(self.path)
        self.project = self.store.create("甲", thread_id="a")["id"]
        self.store.bind("b", self.project)
        self.original = self.add("下降13点", "failure")
        state = _answer_state()
        state["question"] = self.ask(self.original)
        self.source = capture_answer(self.store, "a", state, "finding", 1)["id"]
        self.decision = self.add(_BODY)
        self.cmd(f"link {self.decision} 1 支持 {self.source} 1 复查依据")

    def add(self, text: str, kind: str = "decision") -> str:
        """返回新手记编号。"""
        return self.store.add(self.project, kind, text, "a")["id"]

    def cmd(self, line: str, thread: str = "a") -> str:
        """通过产品命令处理关系，避免直接写入测试元数据。"""
        action, _, fields = line.partition(" ")
        return claim_command(self.store, thread, action, fields)

    def ask(self, key: str, thread: str = "a") -> str:
        """显式挂载单一条目。"""
        return note_prompt(self.store, thread, "如何继续", key=key)

    def blocked(self, keys: Iterable[str], thread: str = "a") -> None:
        """失效记录既要在本地可见，也要禁止向模型挂载。"""
        pending = self.cmd("pending", thread)
        for key in keys:
            self.assertIn(key, pending)
            with self.assertRaises(ValueError):
                self.ask(key, thread)

    def detach(self) -> str:
        """解除判断与模型发现之间的人工关系。"""
        return self.cmd(f"link {self.decision} 2 移除 {self.source} 1 原依据需更正")

    def test_old_body_cannot_be_reactivated_by_removal_or_same_text(self) -> None:
        """解除关系、重启、原样重写、改后还原均不使旧正文重新可用。"""
        self.assertIn(_BODY, self.ask(self.decision, "b"))
        self.store.revise(self.project, self.original, 1, "下降3点", "b")
        self.blocked([self.decision])
        self.detach()
        self.store = ProjectStore(self.path)
        self.blocked([self.decision], "b")
        self.store.revise(self.project, self.decision, 3, _BODY, "a")
        self.blocked([self.decision])
        self.store.revise(self.project, self.decision, 4, _REVIEWED, "a")
        self.assertIn(_REVIEWED, self.ask(self.decision, "b"))
        self.store.revise(self.project, self.decision, 5, _BODY, "a")
        self.blocked([self.decision])
        self.assertIn(self.source, self.cmd(f"basis {self.decision} 2"))
        self.assertEqual(len(self.store.history(self.project, self.decision)), 6)

    def test_dropping_indirect_or_rebinding_a_sanitized_parent(self) -> None:
        """第二层不能借上游改字或改绑新版本绕过旧正文核对。"""
        child = self.add("照旧执行原决策")
        another = self.add("预算独立判断")
        self.cmd(f"link {child} 1 限定 {self.decision} 2 以决策为准")
        self.detach()
        self.blocked([self.decision, child])
        self.store.revise(self.project, self.decision, 3, _REVIEWED, "a")
        self.cmd(f"link {child} 2 支持 {self.decision} 4 同意修订")
        self.blocked([child])
        self.cmd(f"link {child} 3 移除 {self.decision} 4 再核实")
        self.cmd(f"link {child} 4 支持 {another} 1 另一依据")
        self.blocked([child])
        self.assertIn("预算独立判断", self.ask(another))
        self.store.revise(self.project, child, 5, "重新核准后执行", "b")
        self.assertIn("重新核准后执行", self.ask(child))

    def test_same_text_in_other_items_and_plain_experiment_are_unaffected(self) -> None:
        """边界是同条目受限来源，不对全库相同字串做黑名单。"""
        same = self.add(_BODY)
        self.cmd(f"link {same} 1 支持 {self.original} 1 按手写结果")
        self.cmd(f"link {same} 2 移除 {self.original} 1 核准后解除")
        self.detach()
        self.blocked([self.decision])
        self.assertIn(_BODY, self.ask(same))
        self.cmd(f"link {self.decision} 3 支持 {self.source} 1 恢复原有约束")
        self.assertIn(_BODY, self.ask(self.decision))
        self.store.revise(self.project, self.original, 1, "修订", "b")
        self.blocked([self.decision])
        self.assertIn(_BODY, self.ask(same))

    def test_removed_before_revoke_never_transfers_profile(self) -> None:
        """先解除关联后撤销个人资料时，另一会话仍不能看到旧正文。"""
        memory_command(self.path.parent, "a", "set 偏好 PT_PROFILE")
        _, preview = memory_command(self.path.parent, "a", "use 偏好")
        memory_command(self.path.parent, "a", "confirm", preview)
        state = _answer_state()
        state["turn_id"] = "second"
        state["messages"] = [
            {
                "type": "ai",
                "data": {
                    "response_metadata": {
                        "note_sources": profile_request(self.path.parent, "a")[1]
                    }
                },
            }
        ]
        personal = capture_answer(self.store, "a", state, "hypothesis", 1)["id"]
        choice = self.add("PT_PERSONAL")
        self.cmd(f"link {choice} 1 反驳 {personal} 1 考虑过资料")
        self.assertIn("PT_PERSONAL", self.ask(choice))
        self.cmd(f"link {choice} 2 移除 {personal} 1 已结束")
        self.blocked([choice], "b")
        memory_command(self.path.parent, "a", "off")
        self.blocked([choice])
        self.assertIn(_BODY, self.ask(self.decision))

    def test_fork_and_merge_preserve_detached_restriction(self) -> None:
        """复制时只带复核标记，子分支无法靠重复修改恢复相同正文。"""
        self.detach()
        branch = fork(
            self.store,
            "child",
            self.project,
            len(self.store.timeline(self.project)),
            "甲副本",
        )["id"]
        item = next(i for i in self.store.items(branch) if i["text"] == _BODY)
        self.blocked([item["id"]], "child")
        self.store.revise(branch, item["id"], 1, _BODY, "child")
        self.blocked([item["id"]], "child")
        result = merge(self.store, "a", branch)
        merge(self.store, "a", branch, result["token"])
        self.blocked([self.decision])
        self.store.revise(branch, item["id"], 2, _REVIEWED, "child")
        self.assertIn(_REVIEWED, self.ask(item["id"], "child"))

    def test_legacy_read_only_check_before_project_startup(self) -> None:
        """旧库未迁移时，直接对话与工作笔记也不能沿用已解除来源的原正文。"""
        self.detach()
        question = self.ask(self.original)
        import json

        head, line, tail = question.split("\n")
        row = json.loads(line)
        row.update(条目=self.decision, 版本=3, 类型="决策", 正文=_BODY)
        question = "\n".join([head, json.dumps(row, ensure_ascii=False), tail])
        first = {"type": "human", "data": {"content": question}}
        last = {"type": "human", "data": {"content": self.ask(self.original)}}
        with closing(sqlite3.connect(self.path)) as db, db:
            for name in (
                "pending_claims",
                "detached_claims",
                "detached_claim_revisions",
            ):
                db.execute("DROP VIEW IF EXISTS " + name)
            db.execute("DROP TABLE IF EXISTS detached_claim_copies")
            db.execute(
                "CREATE VIEW pending_claims AS "
                "SELECT project_id,item_id AS id FROM blocked_snapshots"
            )
        self.assertEqual(visible_messages(self.path, "a", [first, last]), [last])
        self.assertEqual(
            visible_notes(
                self.path, "a", {"messages": [first], "notes": {"a": "隐私"}}
            ),
            {},
        )
        with closing(sqlite3.connect(self.path)) as db:
            self.assertFalse(
                db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='detached_claims'"
                ).fetchone()
            )
        self.store = ProjectStore(self.path)
        self.blocked([self.decision])


class DetachedDispatchTests(unittest.IsolatedAsyncioTestCase):
    """通过实际终端循环确认挂载失败后只发送独立问题。"""

    async def test_attempt_to_send_after_unlink(self) -> None:
        """用记录模型检查有效请求内容，禁止外联。"""
        case = memory.ProjectMemoryTests()
        with patch.object(case, "addCleanup", self.addCleanup):
            case.setUp()
        state: dict[str, Any] = _answer_state()
        state["question"] = note_prompt(case.store, "new", memory._QUERY, key=case.key)
        saved = capture_answer(case.store, "new", state, "hypothesis", 1)["id"]
        decision = case.store.add(case.pid, "decision", _BODY, "new")["id"]
        claim_command(case.store, "new", "link", f"{decision} 1 支持 {saved} 1 引用")
        case.store.revise(case.pid, case.key, 1, memory._FIXED, "old")
        claim_command(case.store, "new", "link", f"{decision} 2 移除 {saved} 1 放弃")
        model = ScriptedModel(AIMessage(content="有效回答"), AIMessage(content="后续"))
        with (
            patch("socket.socket.connect", side_effect=AssertionError("禁止外联")),
            patch("papertrail.project_recall.semantic_scores", return_value=None),
        ):
            async with case._offline(model):
                await case._chat(
                    [f"/project ask {decision} 如何继续", "/project send", "请解释字体"]
                )
        self.assertNotIn("PT_LINK_13", str(model.requests))
        self.assertEqual(len(model.requests), 1)
        self.assertIn("请解释字体", str(model.requests[0]))
