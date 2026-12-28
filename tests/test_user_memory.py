"""单用户本地资料的选择性授权、更正、失效及真实模型输入边界。"""

from __future__ import annotations

import argparse
import io
import tempfile
import unittest
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage

from papertrail.config import ROOT, Settings
from papertrail.runtime import run_question
from papertrail.sessions import SessionStore
from papertrail.terminal import chat_loop
from papertrail.user_memory import ProfilePreview, authorized_profile, memory_command
from tests import test_harness as harness


class UserMemoryTests(unittest.IsolatedAsyncioTestCase):
    """使用不同会话、同一临时工作区，禁止连接模型和外部服务。"""

    def setUp(self) -> None:
        """建立每个用例隔离的本地存储。"""
        temp = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.settings = Settings(data_dir=self.data)

    def _grant(self, thread: str, fields: str) -> ProfilePreview:
        """模拟预览、紧邻确认并重新读取已保存授权。"""
        _, preview = memory_command(self.data, thread, "use " + fields)
        self.assertIsNotNone(preview)
        memory_command(self.data, thread, "confirm", preview)
        return preview

    def test_reopen_correct_and_forget(self) -> None:
        """修订只使对应字段的旧授权失效，撤销与重建不能复活既有授权。"""
        self.assertEqual(authorized_profile(self.data, "a"), {})
        self.assertFalse((self.data / "user_memory.sqlite3").exists())
        memory_command(self.data, "a", "set 偏好 先给出结论")
        memory_command(self.data, "a", "set 水平 理解线性代数")
        self.assertIn("先给出结论", memory_command(self.data, "b", "")[0])
        self.assertEqual(authorized_profile(self.data, "b"), {})
        self._grant("b", "偏好 水平")
        self._grant("c", "偏好")
        self.assertEqual(authorized_profile(self.data, "a"), {})
        self.assertEqual(authorized_profile(self.data, "c"), {"偏好": "先给出结论"})
        memory_command(self.data, "a", "revise 偏好 1 从输入维度讲起")
        self.assertEqual(authorized_profile(self.data, "b"), {"水平": "理解线性代数"})
        self.assertEqual(authorized_profile(self.data, "c"), {})
        self._grant("b", "偏好")
        self.assertEqual(authorized_profile(self.data, "b"), {"偏好": "从输入维度讲起"})
        memory_command(self.data, "a", "forget 偏好 v3")
        memory_command(self.data, "a", "set 偏好 先给出结论")
        self.assertNotIn("从输入维度讲起", memory_command(self.data, "a", "")[0])
        self.assertEqual(authorized_profile(self.data, "b"), {})
        self.assertEqual(authorized_profile(self.data, "c"), {})

    def test_concurrent_revocation_and_invalid_commands(self) -> None:
        """陈旧预览、越会话确认、重复确认、无效修订都不能再授权。"""
        memory_command(self.data, "a", "set 方向 隔离课题")
        _, pending = memory_command(self.data, "b", "use 方向")
        memory_command(self.data, "b", "off")
        for thread in ("b", "c"):
            with self.assertRaises(ValueError):
                memory_command(self.data, thread, "confirm", pending)
        replay = self._grant("b", "方向")
        for command in (
            "confirm",
            "set 方向 重复",
            "use 方向 方向",
            "use 全部",
            "forget 方向 9",
            "revise 方向 1 " + "a" * 401,
            "revise 方向 1 错误\n正文",
        ):
            with self.subTest(command=command), self.assertRaises(ValueError):
                memory_command(self.data, "b", command, replay)
        self.assertEqual(authorized_profile(self.data, "b"), {"方向": "隔离课题"})
        _, pending = memory_command(self.data, "b", "use 方向")
        memory_command(self.data, "a", "revise 方向 1 已更正")
        with self.assertRaises(ValueError):
            memory_command(self.data, "b", "confirm", pending)
        self.assertEqual(authorized_profile(self.data, "b"), {})

    async def _chat(self, thread: str, *commands: str) -> None:
        """重开终端，接收用户输入并在结束时退出。"""
        args = argparse.Namespace(
            thread=thread, online=False, online_only=False, folder=None
        )
        with (
            patch("builtins.input", side_effect=[*commands, "/exit"]),
            redirect_stdout(io.StringIO()),
        ):
            await chat_loop(self.settings, args)

    @asynccontextmanager
    async def _offline(self, model: harness.ScriptedModel) -> AsyncIterator[None]:
        """运行真实图，拦截外部请求。"""

        @asynccontextmanager
        async def connect(
            *args: object, **kwargs: object
        ) -> AsyncIterator[harness.InProcessClient]:
            """使用本地工具清单。"""
            yield harness.InProcessClient(self.settings)

        with (
            patch("papertrail.runtime.ROOT", self.root),
            patch("papertrail.runtime.create_chat_model", return_value=model),
            patch("papertrail.runtime.connect_research_tools", connect),
        ):
            yield

    async def test_cli_only_selected_fields_in_actual_requests(self) -> None:
        """重开会话检查真实模型入参、动态状态、取消和撤回。"""
        model = harness.ScriptedModel(
            *(AIMessage(content="离线模拟") for _ in range(5))
        )
        async with self._offline(model):
            await self._chat(
                "a", "/memory set 偏好 简短 PT_STYLE", "/memory set 方向 PT_PRIVATE"
            )
            await self._chat(
                "b", "/memory use 偏好", "/memory", "/memory confirm", "第一次"
            )
            self.assertNotIn("PT_STYLE", str(model.requests[-1]))
            await self._chat("b", "/memory use 偏好", "/memory confirm", "第二次")
            await self._chat("b", "重新打开会话")
            await self._chat("c", "不同会话")
            await self._chat("b", "/memory off", "撤回后再问")
        self.assertEqual(len(model.requests), 5)
        for index, request in enumerate(model.requests):
            self.assertEqual("PT_STYLE" in str(request), index in {1, 2})
            self.assertNotIn("PT_PRIVATE", str(request))
        self.assertIn("user_profile", str(model.requests[1][-1]))
        self.assertNotIn("PT_STYLE", str(SessionStore(self.data).get("b")))

    async def test_resume_does_not_replay_corrected_profile(self) -> None:
        """请求失败后用户更正，恢复必须重新读取授权，不能补发任一版本。"""
        memory_command(self.data, "a", "set 水平 PT_LEVEL")
        self._grant("b", "水平")
        model = harness.ScriptedModel(
            ConnectionError("合成中断"), AIMessage(content="恢复")
        )
        async with self._offline(model):
            with self.assertRaises(ConnectionError):
                await run_question(self.settings, "研究问题", thread_id="b")
            memory_command(self.data, "a", "revise 水平 1 PT_CHANGED")
            await run_question(self.settings, None, thread_id="b")
        self.assertEqual(len(model.requests), 2)
        self.assertIn("PT_LEVEL", str(model.requests[0]))
        self.assertNotIn("PT_LEVEL", str(model.requests[1]))
        self.assertNotIn("PT_CHANGED", str(model.requests[1]))
