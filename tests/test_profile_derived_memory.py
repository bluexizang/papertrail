"""以实际 LangGraph 模型请求检查个人资料撤回后的派生上下文。"""

from __future__ import annotations

import unittest
from dataclasses import replace
from unittest.mock import patch

from langchain_core.messages import AIMessage

from papertrail.runtime import run_question
from papertrail.sessions import SessionStore
from papertrail.user_memory import authorized_profile, memory_command
from tests import test_user_memory as memory
from tests.test_harness import ScriptedModel, action


class ProfileDerivedTests(unittest.IsolatedAsyncioTestCase):
    """临时合成资料、终端、脚本模型与真实会话归档。"""

    def setUp(self) -> None:
        """只创建独立合成库，绝不连接外部服务。"""
        self.case = memory.UserMemoryTests()
        with patch.object(self.case, "addCleanup", self.addCleanup):
            self.case.setUp()
        self.sessions = SessionStore(self.case.data)
        memory_command(self.case.data, "a", "set 偏好 简短 PT_STYLE")
        memory_command(self.case.data, "a", "set 方向 PT_HIDDEN")

    async def test_off_and_regrant(self) -> None:
        """同一字段重新授权后只允许新注入，旧回答与笔记不可复活。"""
        case = self.case
        model = ScriptedModel(
            AIMessage(content="PT_PRIOR"),
            AIMessage(content="复述 PT_STYLE PT_ECHO"),
            action("update_research_notes", confirmed=["PT_STYLE PT_NOTES"]),
            AIMessage(content="PT_SAVED"),
            action("recall_conversation", query="说说我的偏好"),
            AIMessage(content="PT_RECALLED"),
            action("read_research_notes"),
            action("recall_conversation", query="说说我的偏好"),
            AIMessage(content="PT_AFTER"),
            AIMessage(content="新授权"),
            AIMessage(content="其他会话"),
        )
        async with case._offline(model):
            await case._chat("b", "普通问题")
            await case._chat("b", "/memory use 偏好", "/memory confirm", "说说我的偏好")
            await case._chat("b", "记下它")
            await case._chat("b", "查记录")
            self.assertIn("PT_ECHO", str(model.requests[2]))
            self.assertIn("PT_ECHO", str(model.requests[5][-2].content))
            self.assertIn("PT_NOTES", str(model.requests[5][-1].content))
            await case._chat("b", "/memory off", "查查笔记和历史")
            self.assertEqual(authorized_profile(case.data, "b"), {})
            scope = self.sessions.get("b")["scope_id"]
            await case._chat("b", "/memory use 偏好", "/memory confirm", "怎么回答")
            await case._chat("c", "不同会话")
        self.assertEqual(len(model.requests), 11)
        for request in model.requests[6:9]:
            self.assertNotIn("PT_STYLE", str(request))
            self.assertIn("PT_PRIOR", str(request))
        self.assertIn("PT_STYLE", str(model.requests[9][-1].content))
        self.assertIn("PT_AFTER", str(model.requests[9]))
        self.assertNotIn("PT_STYLE", str(model.requests[10]))
        self.assertNotIn("PT_HIDDEN", str(model.requests))
        for marker in ("PT_ECHO", "PT_NOTES", "PT_SAVED", "PT_RECALLED"):
            self.assertNotIn(marker, str(model.requests[6:]))
            self.assertNotIn(marker, str(self.sessions.context_history("b")))
            self.assertEqual(self.sessions.recall("b", scope, marker), [])
        self.assertIn("PT_ECHO", str(self.sessions.history("b")))
        self.assertIn("PT_NOTES", str(self.sessions.get("b")["notes"]))

    async def test_revised_after_eviction(self) -> None:
        """淘汰后先验证摘要可见，再更正并阻止摘要及按消息回读。"""
        case = self.case
        case.settings = replace(case.settings, max_context_characters=20000)
        case._grant("b", "偏好")
        model = ScriptedModel(
            AIMessage(content="PT_STYLE PT_DIGEST", id="profile-echo"),
            AIMessage(content="长" * 21000),
            AIMessage(content="仍授权"),
            action("manage_context", action="recall", target_ids=["profile-echo"]),
            AIMessage(content="已修订"),
        )
        async with case._offline(model):
            await case._chat("b", "风格", "占满窗口")
            self.assertNotIn("PT_DIGEST", str(self.sessions.get("b")["messages"]))
            await case._chat("b", "查看摘要")
            self.assertIn("PT_DIGEST", str(model.requests[2][-1].content))
            memory_command(case.data, "a", "revise 偏好 1 PT_NEW")
            await case._chat("b", "找原文")
        self.assertEqual(len(model.requests), 5)
        for marker in ("PT_STYLE", "PT_DIGEST", "PT_NEW"):
            self.assertNotIn(marker, str(model.requests[3:]))
        self.assertIn("PT_DIGEST", str(self.sessions.history("b")))

    async def test_resume_after_forget(self) -> None:
        """工具回执形成后中断，删除字段必须阻止恢复重送。"""
        case = self.case
        case._grant("b", "偏好")
        model = ScriptedModel(
            action("update_research_notes", confirmed=["PT_STYLE"]),
            ConnectionError("离线故障"),
            AIMessage(content="重新提问"),
        )
        async with case._offline(model):
            with self.assertRaises(ConnectionError):
                await run_question(case.settings, "记录偏好", thread_id="b")
            memory_command(case.data, "a", "forget 偏好 1")
            with self.assertRaisesRegex(ValueError, "重新提问"):
                await run_question(case.settings, None, thread_id="b")
            self.assertEqual(len(model.requests), 2)
            await run_question(case.settings, "新问题", thread_id="b")
        self.assertEqual(len(model.requests), 3)
        self.assertNotIn("PT_STYLE", str(model.requests[-1]))
