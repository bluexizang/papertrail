"""跨轮改写工作视图时，修改者和原文的授权都必须仍然有效。"""

from __future__ import annotations

import unittest
from typing import Any
from unittest.mock import patch

from langchain_core.messages import AIMessage

from papertrail.context_control import ContextAction, apply_context_action
from papertrail.sessions import SessionStore
from papertrail.user_memory import memory_command
from tests import test_project_memory as memory
from tests.test_harness import ScriptedModel, action


class RevokedViewTests(unittest.IsolatedAsyncioTestCase):
    """真实终端、临时会话、离线响应，仅使用合成项目数据。"""

    def setUp(self) -> None:
        """复用跨会话手记夹具，所有本地状态仅保存在临时目录。"""
        self.case = memory.ProjectMemoryTests()
        with patch.object(self.case, "addCleanup", self.addCleanup):
            self.case.setUp()
        self.store = SessionStore(self.case.settings.data_dir)
        self.target = "neutral"
        self.marker = "PT_REVOKED_VIEW"

    async def _prepare(self, operation: str) -> None:
        """先写入普通回答，下一轮挂载手记并改写旧回答。"""
        case = self.case
        model = ScriptedModel(
            AIMessage(content="普通文本", id=self.target),
            action(
                "manage_context",
                action=operation,
                target_ids=[self.target],
                text=f"PT_FAIL_81 补充 {self.marker}",
            ),
            AIMessage(content="PT_OLD"),
        )
        async with case._offline(model):
            await case._chat(["简述研究框架"])
            await case._chat([memory._QUERY, "/project send"])
        self.assertEqual(len(model.requests), 3)
        self.assertIn("PT_FAIL_81", str(model.requests[1]))
        self.assertIn(
            self.marker,
            str(next(m.content for m in model.requests[2] if m.id == self.target)),
        )

    async def test_rewrite_then_revise(self) -> None:
        """更正后请求仍能看到普通回答，不能看到依赖被更正手记的改写。"""
        await self._prepare("rewrite")
        case = self.case
        case.store.revise(case.pid, case.key, 1, memory._FIXED, "old")
        model = ScriptedModel(AIMessage(content="新问题"))
        async with case._offline(model):
            await case._chat(["继续讨论研究框架"])
        self.assertEqual(len(model.requests), 1)
        self.assertIn("普通文本", str(model.requests[0]))
        for marker in (self.marker, "PT_FAIL_81", "PT_FIX_82", "PT_OLD"):
            self.assertNotIn(marker, str(model.requests[0]))

    async def test_regrant_does_not_revive_edit(self) -> None:
        """相同字段重新授权时可见当前资料，旧授权下的派生改写不得复活。"""
        case = self.case
        memory_command(case.settings.data_dir, "old", "set 偏好 简短 PT_STYLE")
        model = ScriptedModel(
            AIMessage(content="普通文本", id=self.target),
            action(
                "manage_context",
                action="rewrite",
                target_ids=[self.target],
                text=self.marker,
            ),
            AIMessage(content="已改写"),
            AIMessage(content="关闭"),
            AIMessage(content="重新启用"),
        )
        async with case._offline(model):
            await case._chat(["简述研究框架"])
            grant = ["/memory use 偏好", "/memory confirm"]
            await case._chat([*grant, "调整回答风格"])
            await case._chat(["/memory off", "继续讨论研究框架"])
            await case._chat([*grant, "再次讨论研究框架"])
        self.assertEqual(len(model.requests), 5)
        self.assertIn(self.marker, str(model.requests[2]))
        self.assertNotIn("PT_STYLE", str(model.requests[3]))
        self.assertIn("PT_STYLE", str(model.requests[4]))
        for request in model.requests[3:]:
            self.assertIn("普通文本", str(request))
            self.assertNotIn(self.marker, str(request))

    async def test_compact_discard_rollback_after_retirement(self) -> None:
        """废弃、回滚、重复压缩及查看事件均不能恢复停用的旧版本。"""
        await self._prepare("compact")
        case = self.case
        state = self.store.acquire("new", "owner")

        def apply(operation: str, **args: Any) -> dict[str, Any]:
            """使用检查点原始消息和生产工具的版本过滤。"""
            command = ContextAction(action=operation, target_ids=[self.target], **args)
            return apply_context_action(state, command, self.store, "new")

        self.assertIn(self.marker, str(apply("inspect")))
        active = apply("history")
        self.assertIn(self.marker, str(active))
        self.assertNotIn("sources", str(active))
        apply("discard")
        self.store.save("new", "owner", state, release=True)
        memory.project_command(case.store, "old", f"retire {case.key} 1 误记")
        async with case._offline(ScriptedModel(AIMessage(content="新问题"))):
            await case._chat(["继续讨论研究框架"])
        state = self.store.acquire("new", "owner")
        self.addCleanup(self.store.save, "new", "owner", state, release=True)
        history = apply("history")
        self.assertGreaterEqual(len(history["events"]), 2)
        self.assertNotIn(self.marker, str(history))
        apply("rollback", event_id=history["events"][0]["event_id"])
        self.assertNotIn(self.marker, str(apply("inspect")))
        self.assertIn("普通文本", str(apply("recall")))
        apply("compact", text="新摘要")
        self.assertIn("新摘要", str(apply("inspect")))
        self.assertNotIn(self.marker, str(apply("inspect")))
        apply("restore")
        self.assertIn("普通文本", str(apply("inspect")))
        state["context_views"][self.target] = "无来源旧版视图 " + self.marker
        self.assertNotIn(self.marker, str(apply("inspect")))
