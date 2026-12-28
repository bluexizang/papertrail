"""会话匹配结果不应成为手记候选，切换尝试应取消原有预览。"""

from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage

from papertrail.sessions import SessionStore
from tests import test_project_note_selection as selection
from tests.test_harness import ScriptedModel

_CHOOSE = "/project choose 类别对齐"
_PICK = "/project pick 1"
_SEND = "/project send"
_ACCESS = "/access 请分析"
_CANCEL = "上一条待确认的预览已取消"


class TerminalSessionNoteTests(unittest.IsolatedAsyncioTestCase):
    """在真实终端内交替操作会话列表、候选手记和待发消息。"""

    def setUp(self) -> None:
        """复用隔离项目及终端驱动，准备两个前缀相同的可切换会话。"""
        self.driver = selection.NoteSelectionTests()
        with patch.object(self.driver, "addCleanup", self.addCleanup):
            self.driver.setUp()
        self.chat = self.driver.chat
        self.sessions = SessionStore(self.driver.case.settings.data_dir)
        for key in ("other", "oth-b"):
            self.sessions.acquire(key, "seed")
            self.sessions.save(key, "seed", {"turn_id": "turn-" + key}, release=True)
        self.switches = {
            "other": "会话：other",
            "1": "会话：" + self.sessions.list_sessions()[0]["id"],
            "oth": "会话不存在或前缀不唯一",
            "missing": "会话不存在或前缀不唯一",
        }

    async def test_session_matches_are_not_note_choices(self) -> None:
        """切换成功或失败后，下一条本地命令都能安全处理并继续输入。"""
        with patch("papertrail.runtime.run_question", new_callable=AsyncMock) as run:
            for key, expected in self.switches.items():
                for command in ("/project peek 1", _PICK, "/project more", _ACCESS):
                    with self.subTest(key=key, command=command):
                        switch, reply, tail = await self.chat(
                            "/use " + key, command, "/sessions"
                        )
                        self.assertIn(expected, switch)
                        self.assertIn("本地会话", tail)
                        if command == _ACCESS:
                            self.assertIn("当轮范围预判", reply)
                            self.assertNotIn(_CANCEL, reply)
                        else:
                            self.assertIn("请先用/projectchoose", reply)
                        self.assertNotIn("PTSEL", reply)
            run.assert_not_called()

    async def test_switch_attempt_discards_menu_and_preview(self) -> None:
        """跨会话或匹配失败后，旧编号和已选择的预览均不可沿用。"""
        with patch("papertrail.runtime.run_question", new_callable=AsyncMock) as run:
            for key in self.switches:
                switch = "/use " + key
                with self.subTest(key=key, state="候选"):
                    choices, _, reply = await self.chat(_CHOOSE, switch, _PICK)
                    self.driver.listed(choices, 3)
                    self.assertIn("请先用/projectchoose", reply)
                with self.subTest(key=key, state="预览"):
                    _, preview, _, reply = await self.chat(
                        _CHOOSE, _PICK, switch, _SEND
                    )
                    self.driver.listed(preview, 1)
                    self.assertIn("预览无效", reply)
            _, access = await self.chat(_CHOOSE, _ACCESS)
            self.assertIn(_CANCEL, access)
            run.assert_not_called()

    async def test_reselect_in_destination_project(self) -> None:
        """切换后重新挑选并确认，执行图只向脚本模型提交目标项目手记。"""
        model = ScriptedModel(AIMessage(content="收到"))
        async with self.driver.case._offline(model):
            _, old, _, choices, preview, _ = await self.chat(
                _CHOOSE, _PICK, "/use other", _CHOOSE, _PICK, _SEND
            )
        self.driver.listed(old, 1)
        self.assertEqual(len(model.requests), 1)
        sent = str(model.requests[0])
        for text in (choices, preview, sent):
            self.assertIn("PT_OTHER_81", text)
            self.assertNotIn("PTSEL", text)
        self.assertIn("PT_OTHER_81", self.sessions.get("other")["question"])
        self.assertIsNone(self.sessions.get("new"))
