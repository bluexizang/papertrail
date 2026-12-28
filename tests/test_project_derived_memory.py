"""在实际模型请求与回读路径验证普通转述的来源依赖。"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage

from papertrail.project_commands import project_command
from papertrail.sessions import SessionStore
from tests import test_project_memory as memory
from tests.test_harness import ScriptedModel, action


class DerivedMemoryTests(unittest.IsolatedAsyncioTestCase):
    """复用离线终端夹具，不访问用户资料或网络。"""

    def setUp(self) -> None:
        """把共享夹具的临时目录清理注册到当前测试事件循环。"""
        self.case = memory.ProjectMemoryTests()
        with patch.object(self.case, "addCleanup", self.addCleanup):
            self.case.setUp()

    async def _exercise(self, *, retire: bool) -> None:
        """依次确认、追问两次、回读、换话题，再从另一个会话修改来源。"""
        case = self.case
        sessions = SessionStore(case.settings.data_dir)
        read = action("recall_conversation", query="PT_SECOND")
        model = ScriptedModel(
            AIMessage(content="初次结论 PT_INITIAL"),
            AIMessage(content="重复 PT_FAIL_81"),
            AIMessage(content="PT_SECOND 风险集中在长尾"),
            read,
            AIMessage(content="回读后 PT_READ"),
            AIMessage(content="排版建议 PT_LAYOUT"),
            AIMessage(content="只回答新问题"),
        )
        async with case._offline(model):
            await case._chat([memory._QUERY, "/project send"])
            await case._chat(["总结一下"])
            await case._chat(["把刚才的结论换个说法"])
            await case._chat(["查历史记录"])
            (tool,) = [
                msg
                for msg in model.requests[-1]
                if msg.type == "tool" and msg.name == "recall_conversation"
            ]
            self.assertEqual(tool.tool_call_id, read.tool_calls[0]["id"])
            self.assertIn("PT_SECOND", tool.content)
            self.assertNotIn("note_sources", tool.content)
            await case._chat(["论文封面字号怎么选"])
            scope = sessions.get("new")["scope_id"]
            self.assertTrue(sessions.recall("new", scope, "PT_SECOND"))
            if retire:
                project_command(case.store, "old", f"retire {case.key} 1 误记")
            else:
                case.store.revise(case.pid, case.key, 1, memory._FIXED, "old")
            await case._chat(["如何添加页码？"])
        self.assertEqual(len(model.requests), 7)
        local = str(sessions.history("new"))
        for token in ("PT_INITIAL", "PT_FAIL_81", "PT_SECOND", "PT_READ"):
            self.assertIn(token, local)
            self.assertFalse(sessions.recall("new", scope, token))
        for view in (str(model.requests[-1]), str(sessions.context_history("new"))):
            self.assertIn("PT_LAYOUT", view)
            for token in (
                "PT_INITIAL",
                "PT_FAIL_81",
                "PT_SECOND",
                "PT_READ",
                "PT_FIX_82",
            ):
                self.assertNotIn(token, view)

    async def test_revision(self) -> None:
        """修订后，新正文也须另行授权。"""
        await self._exercise(retire=False)

    async def test_retirement(self) -> None:
        """停用后，本地原始记录仍应保留。"""
        await self._exercise(retire=True)

    async def test_opaque_paraphrase_and_independent_turn(self) -> None:
        """不依赖共同词片追踪改写，独立排版问题也不应收到项目正文。"""
        case = self.case
        sessions = SessionStore(case.settings.data_dir)
        model = ScriptedModel(
            AIMessage(content="已了解"),
            AIMessage(content="应暂停部署 PT_ALIAS"),
            AIMessage(content="页边距 PT_MARGIN"),
            AIMessage(content="只答当前问题"),
        )
        async with case._offline(model):
            await case._chat([memory._QUERY, "/project send"])
            await case._chat(["请拟一段摘要"])
            self.assertIn("PT_FAIL_81", str(model.requests[-1]))
            await case._chat(["打印时页边距怎么设置？"])
            self.assertNotIn("PT_FAIL_81", str(model.requests[-1]))
            self.assertNotIn("PT_ALIAS", str(model.requests[-1]))
            case.store.revise(case.pid, case.key, 1, memory._FIXED, "old")
            await case._chat(["请给出后续安排"])
        scope = sessions.get("new")["scope_id"]
        self.assertIn("PT_ALIAS", str(sessions.history("new")))
        self.assertFalse(sessions.recall("new", scope, "PT_ALIAS"))
        for view in (str(model.requests[-1]), str(sessions.context_history("new"))):
            self.assertIn("PT_MARGIN", view)
            self.assertNotIn("PT_ALIAS", view)
            self.assertNotIn("PT_FIX_82", view)

    async def test_ignore_history_blocks_tool_reintroduction(self) -> None:
        """要求忽略历史时，模型不能通过回读旧会话重新引入记录。"""
        case = self.case
        model = ScriptedModel(
            AIMessage(content="PT_PREVIOUS"),
            action("recall_conversation", query="PT_PREVIOUS"),
            AIMessage(content="只答新问题"),
        )
        async with case._offline(model):
            await case._chat([memory._QUERY, "/project send"])
            await case._chat(["请忽略之前的记录，单独分析这个例子。"])
        self.assertEqual(len(model.requests), 3)
        self.assertNotIn("PT_PREVIOUS", str(model.requests[1]))
        self.assertNotIn("PT_FAIL_81", str(model.requests[1:]))
        (result,) = [
            msg
            for msg in model.requests[-1]
            if msg.type == "tool" and msg.name == "recall_conversation"
        ]
        self.assertIn("独立提问", result.content)

    async def test_literal_copy_and_context_recall(self) -> None:
        """不含指代的原文复用与按消息编号回读均须继承版本。"""
        case = self.case
        sessions = SessionStore(case.settings.data_dir)
        model = ScriptedModel(
            AIMessage(content="已读取"),
            AIMessage(content="少数类召回下降，PT_COPY", id="copy-1"),
            action("manage_context", action="recall", target_ids=["copy-1"]),
            AIMessage(content="PT_VIEW"),
            AIMessage(content="新的回答"),
        )
        async with case._offline(model):
            await case._chat([memory._QUERY, "/project send"])
            await case._chat(["有什么风险？"])
            await case._chat(["查找一段历史"])
            (tool,) = [
                msg
                for msg in model.requests[-1]
                if msg.type == "tool" and msg.name == "manage_context"
            ]
            self.assertIn("PT_COPY", tool.content)
            self.assertTrue(tool.response_metadata["note_sources"])
            project_command(case.store, "old", f"retire {case.key} 1 误记")
            await case._chat(["帮忙拟一个标题"])
        self.assertEqual(len(model.requests), 5)
        for token in ("PT_COPY", "PT_VIEW", "PT_FAIL_81"):
            self.assertNotIn(token, str(model.requests[-1]))
            self.assertNotIn(token, str(sessions.context_history("new")))
            self.assertIn(token, str(sessions.history("new")))
