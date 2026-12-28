"""通过本地终端与临时项目库复现回答采纳前后的来源失效。"""

from __future__ import annotations

import json
import unittest
from typing import Any
from unittest.mock import patch

from langchain_core.messages import AIMessage

from papertrail.project_branches import fork
from papertrail.project_capture import capture_answer
from papertrail.project_commands import prepare_question, project_command
from papertrail.project_memory import note_prompt
from papertrail.project_visibility import profile_request
from papertrail.projects import ProjectStore
from papertrail.runtime import run_question
from papertrail.sessions import SessionStore
from papertrail.user_memory import memory_command
from tests import test_project_memory as memory
from tests.test_harness import ScriptedModel, action
from tests.test_project_capture import _answer_state


class CaptureFreshnessTests(unittest.IsolatedAsyncioTestCase):
    """使用临时会话、脚本模型和合成手记，不读取用户资料。"""

    def setUp(self) -> None:
        """创建两个会话共用的本地项目，关闭外联与语义排序。"""
        self.case = memory.ProjectMemoryTests()
        with patch.object(self.case, "addCleanup", self.addCleanup):
            self.case.setUp()
        self.store = self.case.store
        self.pid = self.case.pid
        self.key = self.case.key
        self.data = self.case.settings.data_dir
        self.sessions = SessionStore(self.data)
        for guard in (
            patch("socket.socket.connect", side_effect=AssertionError("禁止外联")),
            patch("papertrail.project_recall.semantic_scores", return_value=None),
        ):
            guard.start()
            self.addCleanup(guard.stop)

    def cmd(self, text: str, thread: str = "new") -> str:
        """走与终端相同的项目命令派发。"""
        if text.startswith("ask "):
            return prepare_question(self.store, thread, text.removeprefix("ask "))
        return project_command(self.store, thread, text, self.sessions)

    async def deliver(self, *, follow: bool = False) -> None:
        """先确认项目手记，根据用例选择在原轮或下一轮交付结构化假设。"""
        steps = [memory._QUERY, "/project send"]
        replies = []
        if follow:
            steps.append("继续上面的分析，给我一个可检验的假设")
            replies.append(AIMessage(content="已理解原始判断"))
        replies.append(
            action(
                "respond",
                message="新假设",
                hypotheses=[
                    dict(
                        idea="下降13个百分点 PT_STALE_001",
                        basis=[],
                        experiment="重新实验",
                        failure_condition="无增益",
                    )
                ],
            )
        )
        model = ScriptedModel(*replies)
        async with self.case._offline(model):
            await self.case._chat(steps)
        self.assertEqual(len(model.requests), len(replies))
        self.assertIn("PT_FAIL_81", str(model.requests[0]))
        self.assertIn("PT_STALE_001", self.cmd("candidates"))

    async def test_change_before_capture(self) -> None:
        """复现先交付、别处更正、重启后仍可采纳旧假设的问题。"""
        await self.deliver()
        self.store.revise(self.pid, self.key, 1, memory._FIXED, "old")
        self.store = ProjectStore(self.store.path)
        for operation in ("candidates", "save 假设 1"):
            with self.assertRaisesRegex(ValueError, "项目手记"):
                self.cmd(operation)
        self.assertNotIn("PT_STALE_001", self.cmd("export"))

    async def test_derived_decision_and_branch(self) -> None:
        """中间轮仅携带来源版本，保存后修订、移除、分支均不能清空原依赖。"""
        await self.deliver(follow=True)
        self.cmd("save 假设 1")
        self.cmd("save 假设 1")
        (saved,) = [i for i in self.store.items(self.pid) if i["kind"] == "hypothesis"]
        item = saved["id"]
        self.assertNotIn("PT_FAIL_81", json.dumps(self.store.snapshot(self.pid, item)))
        self.assertIn(self.key, self.cmd(f"basis {item}"))
        decision = self.store.add(self.pid, "decision", "PT_DEC_STALE", "old")["id"]
        self.cmd(f"link {decision} 1 支持 {item} 1 根据假设做判断")
        self.assertIn("PT_DEC_STALE", self.cmd(f"ask {decision} 如何继续"))
        self.cmd(f"revise {self.key} 1 更正", "old")
        self.cmd(f"revise {item} 1 人工修订一")
        self.cmd(f"revise {item} 2 人工修订二")
        self.store = ProjectStore(self.store.path)
        for rel in ("移除", "支持"):
            with self.assertRaisesRegex(ValueError, "首版输入"):
                self.cmd(f"link {item} 3 {rel} {self.key} 1 忽略")
        pending = self.cmd("pending")
        self.assertIn(item, pending)
        self.assertIn(decision, pending)
        with self.assertRaises(ValueError):
            self.cmd(f"ask {decision} 如何继续")
        model = ScriptedModel(AIMessage(content="换个角度分析"))
        async with self.case._offline(model):
            await self.case._chat(
                [f"/project ask {decision} 如何继续", "/project send", "继续提问"]
            )
        self.assertEqual(len(model.requests), 1)
        for marker in ("PT_FAIL_81", "PT_STALE_001", "PT_DEC_STALE"):
            self.assertNotIn(marker, str(model.requests[0]))
        child = fork(
            self.store, "child", self.pid, len(self.store.timeline(self.pid)), "副线"
        )
        self.assertEqual(self.cmd("pending", "child").count("[待复核]"), 2)
        records = {i["kind"]: i for i in self.store.items(child["id"])}
        with self.assertRaisesRegex(ValueError, "首版输入"):
            self.cmd(
                f"link {records['hypothesis']['id']} 2 移除 "
                f"{records['failure']['id']} 1 取消",
                "child",
            )

    def test_retirement_during_save_rolls_back(self) -> None:
        """强制插入校验后、写事务前的停用，不留下半条快照。"""
        state = _answer_state()
        state["question"] = note_prompt(
            self.store, "new", memory._QUERY, automatic=True
        )
        save = self.store.save_snapshot
        before = self.store.timeline(self.pid)

        def retire_first(*args: Any, **kwargs: Any) -> dict[str, Any]:
            """模拟另一窗口抢先提交停用。"""
            self.cmd(f"retire {self.key} 1 旧划分", "old")
            return save(*args, **kwargs)

        with patch.object(self.store, "save_snapshot", side_effect=retire_first):
            with self.assertRaisesRegex(ValueError, "停用"):
                capture_answer(self.store, "new", state, "finding", 1)
        self.assertEqual(before, self.store.timeline(self.pid))

    def test_profile_grant_does_not_transfer(self) -> None:
        """用户授权按会话隔离，撤回再授予相同字段不能重新激活旧快照。"""
        memory_command(self.data, "new", "set 偏好 PT_PROFILE_RAW")
        _, preview = memory_command(self.data, "new", "use 偏好")
        memory_command(self.data, "new", "confirm", preview)
        state = _answer_state()
        state["messages"] = [
            {
                "type": "ai",
                "data": {
                    "response_metadata": {
                        "note_sources": profile_request(self.data, "new")[1]
                    }
                },
            }
        ]
        key = capture_answer(self.store, "new", state, "finding", 1)["id"]
        decision = self.store.add(self.pid, "decision", "PT_PRIVATE", "new")["id"]
        self.cmd(f"link {decision} 1 支持 {key} 1 参考")
        self.assertIn("PT_PRIVATE", self.cmd(f"ask {decision} 看看"))
        with self.assertRaises(ValueError):
            self.cmd(f"ask {decision} 看看", "old")
        with self.store._transaction() as db:
            self.assertNotIn("PT_PROFILE_RAW", "\n".join(db.iterdump()))
        self.cmd(f"revise {key} 1 人工修订 PT_PRIVATE_REVISION")
        fork(self.store, "branch", self.pid, len(self.store.timeline(self.pid)), "副线")
        branch = self.cmd("pending", "branch")
        self.assertIn("有修订记录", branch)
        self.assertIn("授权受限", branch)
        self.assertNotIn("PT_PRIVATE_REVISION", branch)
        memory_command(self.data, "new", "off")
        _, preview = memory_command(self.data, "new", "use 偏好")
        memory_command(self.data, "new", "confirm", preview)
        self.assertIn(key, self.cmd("pending"))
        self.assertIn(decision, self.cmd("pending"))
        with self.assertRaisesRegex(ValueError, "授权"):
            capture_answer(self.store, "new", state, "hypothesis", 1)

    async def test_old_snapshot_without_inputs_is_read_only(self) -> None:
        """模拟尚无输入追踪表的旧库，保留历史供定位，停止作为当前依据。"""
        key = capture_answer(self.store, "new", _answer_state(), "finding", 1)["id"]
        original = self.store.snapshot(self.pid, key)
        decision = self.store.add(self.pid, "decision", "PT_OLD_DEC", "old")["id"]
        self.cmd(f"link {decision} 1 支持 {key} 1 依据")
        model = ScriptedModel(
            AIMessage(content="PT_OLD_REPLY"), AIMessage(content="安全回答")
        )
        independent = prepare_question(self.store, "new", f"{self.key} 分析另一个问题")
        async with self.case._offline(model):
            await self.case._chat(
                [f"/project ask {decision} 如何继续", "/project send"]
            )
        self.assertIn("PT_OLD_DEC", str(model.requests[0]))
        with self.store._transaction(write=True) as db:
            db.execute("DROP VIEW pending_claims")
            db.execute("DROP VIEW blocked_snapshots")
            db.execute("DROP TABLE snapshot_access")
            db.execute(
                "CREATE VIEW pending_claims AS "
                "SELECT project_id,id FROM research_items WHERE 0"
            )
        async with self.case._offline(model):
            await run_question(self.case.settings, independent, thread_id="new")
        self.assertEqual(len(model.requests), 2)
        self.assertNotIn("PT_OLD_DEC", str(model.requests[-1]))
        self.assertNotIn("PT_OLD_REPLY", str(model.requests[-1]))
        self.assertIn("PT_FAIL_81", str(model.requests[-1]))
        with self.store._transaction() as db:
            self.assertIsNone(
                db.execute(
                    "SELECT sql FROM sqlite_master WHERE name='snapshot_access'"
                ).fetchone()
            )
        self.store = ProjectStore(self.store.path)
        self.assertIn(key, self.cmd("pending"))
        self.assertEqual(original, self.store.snapshot(self.pid, key))
        with self.assertRaisesRegex(ValueError, "无法核验"):
            self.cmd(f"revise {key} 1 恢复")
