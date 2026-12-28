"""在真实终端循环检查范围预判的输入、输出与副作用。"""

from __future__ import annotations

import argparse
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from papertrail.config import ROOT, Settings
from papertrail.projects import ProjectStore
from papertrail.sessions import SessionStore
from papertrail.terminal import chat_loop
from papertrail.user_memory import memory_command, profile_snapshot


class AccessPreviewTests(unittest.IsolatedAsyncioTestCase):
    """只用隔离的会话、项目和本机授权，模型及网络一律不可访问。"""

    def setUp(self) -> None:
        """建立空工作区，所有预览都应留在控制台。"""
        temp = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name) / "data"
        self.settings = Settings(data_dir=self.data)

    async def chat(self, *commands: str) -> list[str]:
        """逐次提取命令执行后的界面，分离启动时已有的会话概览。"""
        args = argparse.Namespace(
            thread="trial", online_only=False, online=False, folder=None
        )
        out = io.StringIO()
        screens: list[str] = []
        lines = iter((*commands, "/exit"))

        def read_line(prompt: str) -> str:
            """只替换输入设备，保留实际命令分派与 Rich 输出。"""
            screens.append("".join(out.getvalue().split()))
            out.seek(0)
            out.truncate()
            return next(lines)

        with (
            patch("builtins.input", read_line),
            patch("socket.socket.connect", side_effect=AssertionError("禁止联网")),
            patch("papertrail.runtime.run_question", side_effect=AssertionError) as run,
            patch(
                "papertrail.terminal.note_prompt", side_effect=AssertionError
            ) as recall,
            patch("papertrail.terminal.lookup", side_effect=AssertionError) as lookup,
            patch(
                "papertrail.terminal.PaperLibrary", side_effect=AssertionError
            ) as library,
            redirect_stdout(out),
        ):
            self.assertEqual(await chat_loop(self.settings, args), 0)
        for operation in (run, recall, lookup, library):
            operation.assert_not_called()
        self.assertEqual(len(screens), len(commands) + 1)
        self.assertIsNone(SessionStore(self.data).get("trial"))
        return screens[1:]

    async def test_scope_and_precedence(self) -> None:
        """裸问题、显式命令、命令组合及更窄正文均依照实际分类。"""
        screens = await self.chat(
            "/access 继续上次的复盘 PT_ACCESS_17",
            "/access /fresh\t重新阅读论文 PT_ACCESS_17",
            "/access /only 继续上次的复盘 PT_ACCESS_17",
            "/access /fresh 只用本条消息 PT_ACCESS_17",
            "/access /no-memory /only 回顾资料 PT_ACCESS_17",
            "/access 不用历史，读这篇文章 PT_ACCESS_17",
            "/access 请解释 /only 命令 PT_ACCESS_17",
        )
        self.assertIn("即使没有手记提醒，也可能带入旧对话", screens[0].replace("│", ""))
        for screen, heading in zip(
            screens,
            (
                "沿用已有授权",
                "排除历史",
                "仅用本条",
                "仅用本条",
                "仅用本条",
                "排除历史",
                "沿用已有授权",
            ),
            strict=True,
        ):
            with self.subTest(heading=heading):
                self.assertIn("仅本机", screen)
                self.assertIn(heading + "。", screen.split("自然表达")[0])
                self.assertIn("可能漏检或误判", screen)
                self.assertIn("/only不等于离线", screen)
                self.assertIn("未发送问题", screen)
                self.assertNotIn("PT_ACCESS_17", screen)
        self.assertIn("受任务类型", screens[0])
        self.assertIn("可按当前来源设置重新查证", screens[1])
        self.assertIn("不允许工具取证", screens[2])
        for name in ("user_memory", "projects", "library"):
            self.assertFalse((self.data / f"{name}.sqlite3").exists())

    async def test_invalid_or_nested_commands(self) -> None:
        """空问题和管理命令不给范围结论，绝不递归执行或回显参数。"""
        screens = await self.chat(
            "/access",
            "/access /fresh /only",
            "/access /freshwater PT_DENIED",
            "/access /memory set 偏好 PT_DENIED",
            "/access /access PT_DENIED",
        )
        for screen in screens:
            self.assertIn("请用/access", screen)
            self.assertNotIn("PT_DENIED", screen)
            self.assertNotIn("沿用已有授权", screen)
        self.assertFalse((self.data / "user_memory.sqlite3").exists())

    async def test_no_lookup_with_existing_project(self) -> None:
        """已有相关手记和授权时，不自动召回、不追加授权、不显示私有内容。"""
        store = ProjectStore(self.data / "projects.sqlite3")
        pid = store.create("合成", thread_id="other")["id"]
        store.add(pid, "failure", "类别对齐 PT_NOTE_99", "other")
        store.bind("trial", pid)
        memory_command(self.data, "trial", "set 偏好 PT_PROFILE_96")
        _, pending = memory_command(self.data, "trial", "use 偏好")
        memory_command(self.data, "trial", "confirm", pending)
        before = profile_snapshot(self.data, "trial")
        with patch("papertrail.terminal.memory_command", side_effect=AssertionError):
            [screen] = await self.chat("/access 我们之前为什么放弃类别对齐？PT_RAW_11")
        self.assertIn("沿用已有授权", screen)
        for text in ("PT_NOTE_99", "PT_PROFILE_96", "PT_RAW_11", "类别对齐"):
            self.assertNotIn(text, screen)
        self.assertEqual(profile_snapshot(self.data, "trial"), before)

    async def test_intervening_command_cancels_pending_previews(self) -> None:
        """未确认的手记与资料预览都不能在预判之后继续确认。"""
        store = ProjectStore(self.data / "projects.sqlite3")
        pid = store.create("合成", thread_id="trial")["id"]
        key = store.add(pid, "progress", "PT_NOTE_40", "trial")["id"]
        memory_command(self.data, "trial", "set 偏好 PT_PROFILE_41")
        screens = await self.chat(
            f"/project ask {key} 继续分析",
            "/access /only 问题",
            "/project send",
            "/memory use 偏好",
            "/access /fresh",
            "/memory confirm",
        )
        self.assertIn("PT_NOTE_40", screens[0])
        self.assertIn("PT_PROFILE_41", screens[3])
        for offset in (1, 4):
            self.assertIn("预览已取消", screens[offset])
            self.assertNotIn("PT_", screens[offset])
            self.assertIn("预览无效", screens[offset + 1])
        self.assertEqual(profile_snapshot(self.data, "trial"), ({}, []))
