"""在交付前撤回用户偏好，及历史目标标识的精确来源验证。"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage

from papertrail.runtime import run_question
from papertrail.sessions import SessionStore
from papertrail.tools import ToolExecutor
from papertrail.user_memory import memory_command
from tests import test_user_memory as memory
from tests.test_harness import ScriptedModel, action


class CurrentAccessTests(unittest.IsolatedAsyncioTestCase):
    """执行真实图和会话库，使用本地脚本替代模型。"""

    def setUp(self) -> None:
        self.case = memory.UserMemoryTests()
        with patch.object(self.case, "addCleanup", self.addCleanup):
            self.case.setUp()
        self.sessions = SessionStore(self.case.data)
        memory_command(self.case.data, "a", "set 偏好 PT_OWNER")
        self.case._grant("b", "偏好")

    async def test_profile_changed_during_verify(self) -> None:
        """校验返回前的授权变动也应阻止交付，随后新问题仍可用。"""
        original = ToolExecutor.verify_response

        def revoke(executor: ToolExecutor, *args: object) -> dict:
            result = original(executor, *args)
            memory_command(self.case.data, "b", "off")
            return result

        model = ScriptedModel(
            action("respond", message="不应交付的 PT_DRAFT"),
            AIMessage(content="下一题"),
        )
        async with self.case._offline(model):
            with (
                patch.object(ToolExecutor, "verify_response", revoke),
                self.assertRaisesRegex(ValueError, "授权"),
            ):
                await run_question(self.case.settings, "给出结果", thread_id="b")
            state = self.sessions.get("b")
            self.assertEqual(state["status"], "failed")
            self.assertNotIn("PT_DRAFT", str(state["result"]))
            with self.assertRaisesRegex(ValueError, "授权"):
                await run_question(self.case.settings, None, thread_id="b")
            self.assertEqual(len(model.requests), 1)
            await run_question(self.case.settings, "另起一题", thread_id="b")
            self.assertNotIn("PT_DRAFT", str(model.requests[-1]))
            self.assertNotIn("PT_OWNER", str(model.requests[-1]))

    async def test_only_actual_message_id_creates_a_dependency(self) -> None:
        """仅在引用原消息时跟踪来源，参数中的同名字符串不应误伤。"""
        target = 'trace"item\\part'
        model = ScriptedModel(AIMessage(content='这里提及 "unrelated"', id=target))
        async with self.case._offline(model):
            await run_question(self.case.settings, "问答", thread_id="b")
        scope = self.sessions.get("b")["scope_id"]
        for key, present in ((target, True), ("unrelated", False)):
            pins = self.sessions.recalled_sources("b", scope, [key], by_turn=False)
            self.assertEqual(bool(pins), present)
        memory_command(self.case.data, "b", "off")
        self.sessions.check_archived_context("b", scope, "unrelated")
        with self.assertRaisesRegex(ValueError, "手记"):
            self.sessions.check_archived_context("b", scope, target)
