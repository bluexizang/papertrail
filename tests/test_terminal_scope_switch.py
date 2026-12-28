"""用临时 SQLite 和真实终端核对会话切换时下一条请求的完整范围。"""

from __future__ import annotations

import argparse
import io
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

from papertrail.config import Settings
from papertrail.sessions import SessionStore
from papertrail.terminal import chat_loop
from tests.test_terminal import state_for


class TerminalScopeSwitchTests(unittest.IsolatedAsyncioTestCase):
    """切换时任何一项读取失败，都不能把两个会话的字段拼成一次请求。"""

    def setUp(self) -> None:
        """两份旧格式单库快照分别使用独立资料范围和相反的思考偏好。"""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.settings = Settings(data_dir=Path(temporary.name), deepseek_thinking=False)
        store = SessionStore(self.settings.data_dir)
        for key, mode in (("a", "combined"), ("b", "local")):
            state = state_for("合成历史", "turn-" + key)
            state["scope_id"] = "scope-" + key
            state["scope"] = {
                "source_mode": mode,
                "paper_ids": [key * 24],
                "folder_id": key * 23 + "1",
                "knowledge_base_id": key * 23 + "2",
            }
            state["auto_papers"] = False
            store.acquire(key, "seed")
            store.save(key, "seed", state, release=True)
            store.set_preference(key, "deepseek_thinking", key == "a")

    async def _exercise(self, command: str, method: str) -> None:
        """只让目标会话第一次读取失败，之后可正常切换并提交。"""
        original = getattr(SessionStore, method)
        failed: list[str] = []

        def read(store: SessionStore, identifier: str, *args: Any) -> Any:
            if identifier != "a" and not failed:
                failed.append(identifier)
                raise sqlite3.OperationalError("合成切换读取失败")
            return original(store, identifier, *args)

        args = argparse.Namespace(
            thread="a", online_only=False, online=False, folder=None
        )
        commands = [command, "失败后提问", "/use b", "成功后提问", "/exit"]
        run = AsyncMock(return_value={"result": {"markdown": "合成回答"}})
        with (
            patch.object(SessionStore, method, read),
            patch("builtins.input", side_effect=commands),
            patch("papertrail.runtime.run_question", run),
            redirect_stdout(io.StringIO()) as screen,
        ):
            self.assertEqual(await chat_loop(self.settings, args), 0)
        self.assertEqual(len(failed), 1)
        if command == "/new":
            self.assertNotIn(failed[0], {"a", "b"})
        else:
            self.assertEqual(failed[0], "b")
        calls = run.await_args_list
        self.assertEqual([call.args[1] for call in calls], ["失败后提问", "成功后提问"])
        for call in calls:
            key = "a" if call.args[1] == "失败后提问" else "b"
            request = call.kwargs
            bases = request.get(
                "knowledge_base_ids", [request.get("knowledge_base_id")]
            )
            self.assertEqual(
                (
                    request["thread_id"],
                    request["source_mode"],
                    request["paper_ids"],
                    request["folder_id"],
                    bases,
                    call.args[0].deepseek_thinking,
                ),
                (
                    key,
                    "combined" if key == "a" else "local",
                    [key * 24],
                    key * 23 + "1",
                    [key * 23 + "2"],
                    key == "a",
                ),
            )
        self.assertIn("当前会话仍为a", "".join(screen.getvalue().split()))

    async def test_use_read_failure(self) -> None:
        """恢复已有会话时，状态或偏好读取失败不能改变下一次派发。"""
        for method in ("get", "preferences", "history"):
            with self.subTest(method=method):
                await self._exercise("/use b", method)

    async def test_new_read_failure(self) -> None:
        """新建会话时也要在所有读取成功后才切换。"""
        for method in ("get", "preferences", "history"):
            with self.subTest(method=method):
                await self._exercise("/new", method)
