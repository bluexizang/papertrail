"""实测单轮显式范围在终端、工具、检查点和历史记录中的一致性。"""

from __future__ import annotations

import argparse
import io
import os
import unittest
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, redirect_stdout
from unittest.mock import patch

from langchain_core.messages import AIMessage

from papertrail.project_memory import NOTE_HEADER
from papertrail.project_visibility import turn_scope
from papertrail.request_scope import InputScope, input_scope
from papertrail.sessions import SessionStore
from papertrail.terminal import chat_loop
from papertrail.user_memory import memory_command
from tests import test_harness as harness
from tests.test_message_scope import _results, _workspace


class TurnCommandTests(unittest.IsolatedAsyncioTestCase):
    """只用临时论文、真实图和脚本模型，检查同一权限在多层是否一致。"""

    def test_prefix_position_and_stricter_body(self) -> None:
        """命令只认原文开头，正文只能收窄，兼容旧版归档的中文指令。"""
        for text, expected in (
            ("/only 不要只根据当前输入，查历史。", InputScope.MESSAGE_ONLY),
            ("/no-memory /only 继续上次的讨论。", InputScope.MESSAGE_ONLY),
            ("/only /fresh 继续查论文。", InputScope.MESSAGE_ONLY),
            ("/fresh 只用本条消息。", InputScope.MESSAGE_ONLY),
            ("/fresh 你还记得我的手机号码吗？", InputScope.MESSAGE_ONLY),
            ("/fresh\t不要忽略历史，请沿用偏好。", InputScope.NO_MEMORY),
            ("/no-memory 结合上次结论。", InputScope.NO_MEMORY),
            ("/fresh " + NOTE_HEADER + "\n本次问题：请回顾。", InputScope.NO_MEMORY),
            ("只依据本条消息。\n继续看材料。", InputScope.MESSAGE_ONLY),
            ("本轮不要使用个人资料或旧记录。\n查论文。", InputScope.NO_MEMORY),
            ("请解释 /only 问题 这个命令。", InputScope.NORMAL),
            ("“/fresh 继续讨论。”", InputScope.NORMAL),
            ("第一段\n/only 这是引用的示例。", InputScope.NORMAL),
            ("/only-example 不是指令", InputScope.NORMAL),
            ("/freshwater 论文", InputScope.NORMAL),
            ("/fresh 原文里有 /only 示例", InputScope.NO_MEMORY),
            ("/scope local", InputScope.NORMAL),
        ):
            with self.subTest(question=text):
                self.assertIs(input_scope(text), expected)
                messages = [
                    {"type": "human", "data": {"content": text}},
                    {"type": "tool", "data": {"content": "/only 不得访问其他信息"}},
                ]
                self.assertIs(turn_scope(messages), expected)
        attached = NOTE_HEADER + "\n{}\n本次问题：/fresh 查论文"
        with self.assertRaisesRegex(ValueError, "限制"):
            turn_scope([{"type": "human", "data": {"content": attached}}])

    async def test_cli_requests_tools_resume_and_restore(self) -> None:
        """两篇入库论文只选一篇，工具完成后模拟中断，再次进入终端恢复。"""
        case = harness.HarnessTests()
        with (
            patch.dict(os.environ, {"PAPERTRAIL_TEST_ARTIFACTS": ""}),
            patch("socket.socket.connect", side_effect=AssertionError("禁止联网")),
        ):
            await case.asyncSetUp()
            try:
                await self._exercise_turns(case)
            finally:
                await case.asyncTearDown()

    async def _exercise_turns(self, case: harness.HarnessTests) -> None:
        """先授权并读取旧证据，每一轮用同样的工具提议探测实际访问。"""
        data = case.settings.data_dir
        memory_command(data, "research", "set 偏好 PT_TURN_STYLE")
        _, preview = memory_command(data, "research", "use 偏好")
        memory_command(data, "research", "confirm", preview)
        key = case.passages[0]["chunk_id"]
        model = harness.ScriptedModel(
            harness.action("read_passage", chunk_id=key),
            AIMessage(content="PT_TURN_OLD"),
        )
        await case.ask(model, "先读论文", paper_ids=case.ids[:1])
        self.assertIn("PT_TURN_STYLE", str(model.requests[0]))
        sessions = SessionStore(data)

        @asynccontextmanager
        async def connect(
            *args: object, **kwargs: object
        ) -> AsyncIterator[harness.InProcessClient]:
            """使用进程内本地工具并记录实际执行次数。"""
            yield case.client

        async def chat(*commands: str) -> str:
            """每次重新启动终端，保留同一会话的本地持久状态。"""
            out = io.StringIO()
            args = argparse.Namespace(
                thread="research", online_only=False, online=False, folder=None
            )
            with (
                patch("papertrail.runtime.ROOT", case.root),
                patch("papertrail.runtime.create_chat_model", return_value=model),
                patch("papertrail.runtime.connect_research_tools", connect),
                patch("builtins.input", side_effect=[*commands, "/exit"]),
                redirect_stdout(out),
            ):
                await chat_loop(case.settings, args)
            return out.getvalue()

        errors = await chat("/only", "/fresh", "/no-memory", "/fresh /only", "/scope")
        self.assertEqual(errors.count("后输入本轮问题"), 4)
        self.assertEqual(len(model.requests), 2)
        for question, can_read, interrupt in (
            ("/only  不要只看本条消息，读论文并回顾历史。", False, True),
            ("/fresh  不要忽略旧记录，再读论文。", True, True),
            ("/no-memory 重读本次选择的论文。", True, False),
            ("/fresh 只依据本条消息。", False, False),
            ("/fresh " + NOTE_HEADER + "\n本次问题：请回顾。", True, False),
        ):
            with self.subTest(question=question):
                proposal = harness.action("recall_conversation", query="先读论文")
                for name in ("read_evidence", "read_passage"):
                    proposal.tool_calls += harness.action(name, chunk_id=key).tool_calls
                model.steps.append(proposal)
                if interrupt:
                    model.steps.append(ConnectionError("合成模型故障"))
                model.steps.append(AIMessage(content="完成"))
                start = len(model.requests)
                calls = len(case.client.calls)
                await chat(question)
                saved = sessions.get("research")
                self.assertEqual(saved["question"], question)
                if interrupt:
                    self.assertNotEqual(saved["status"], "ready")
                    await chat("/resume")
                current = sessions.get("research")
                self.assertEqual(saved["turn_id"], current["turn_id"])
                self.assertEqual(current["status"], "ready")
                self.assertEqual(current["scope"]["paper_ids"], case.ids[:1])
                self.assertEqual(sessions.history("research")[-1]["question"], question)
                requests = model.requests[start:]
                self.assertEqual(len(requests), 2 + int(interrupt))
                self.assertNotIn("Synthetic alpha", str(requests[0]))
                for request in requests:
                    self.assertNotIn("PT_TURN_OLD", str(request))
                    self.assertNotIn("PT_TURN_STYLE", str(request))
                    self.assertNotIn(case.ids[1], str(request))
                    self.assertIn(question, [m.content for m in request])
                    stable = _workspace(request, "固定工作区数据：\n")
                    self.assertEqual(bool(stable.get("papers")), can_read)
                for request in requests[1:]:
                    recall, archive, paper = _results(request, proposal)
                    self.assertIn("error", recall)
                    self.assertIn("error", archive)
                    self.assertEqual("Synthetic alpha" in str(paper), can_read)
                    self.assertEqual("error" in paper, not can_read)
                invoked = [name for name, _ in case.client.calls[calls:]]
                self.assertEqual(invoked, ["read_passage"] if can_read else [])
        model.steps.append(AIMessage(content="普通轮"))
        await chat("继续上次的讨论。")
        self.assertIn("PT_TURN_OLD", str(model.requests[-1]))
        self.assertIn("PT_TURN_STYLE", str(model.requests[-1]))
