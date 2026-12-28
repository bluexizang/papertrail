"""按屏幕编号恢复会话，核对历史、前缀和未发过消息的项目绑定。"""

from __future__ import annotations

import re
import unittest
from unittest.mock import AsyncMock, patch

from papertrail.sessions import SessionStore
from tests import test_project_note_selection as selection


class SessionLookupTests(unittest.IsolatedAsyncioTestCase):
    """用两个独立连接在展示与选择之间改变会话的活跃顺序。"""

    def setUp(self) -> None:
        """复用真实终端输入驱动，所有状态都位于临时目录。"""
        self.driver = selection.NoteSelectionTests()
        with patch.object(self.driver, "addCleanup", self.addCleanup):
            self.driver.setUp()
        self.chat = self.driver.chat
        self.sessions = SessionStore(self.driver.case.settings.data_dir)
        guard = patch("papertrail.runtime.run_question", new_callable=AsyncMock)
        self.run = guard.start()
        self.addCleanup(guard.stop)
        self.addCleanup(self.run.assert_not_called)

    def seed(self, *identifiers: str) -> None:
        """每个会话保存一个可恢复的轮次，最后保存的排在首位。"""
        for key in identifiers:
            self.sessions.acquire(key, "seed")
            self.sessions.save(key, "seed", {"turn_id": "t-" + key}, release=True)

    async def test_number_uses_displayed_order_until_refresh(self) -> None:
        """其他窗口更新会话后，已经显示的序号仍指向原来的会话。"""
        self.seed("first", "second")

        def update(screen: str) -> str:
            """模拟另一个窗口调整旧会话的思考偏好。"""
            self.assertLess(screen.index("second"), screen.index("first"))
            later = self.sessions.list_sessions()[0]["updated"] + 1
            with patch("papertrail.sessions.time.time", return_value=later):
                self.sessions.set_preference("first", "deepseek_thinking", False)
            self.assertEqual(self.sessions.list_sessions()[0]["id"], "first")
            return "/use 1"

        _, chosen, _, refreshed = await self.chat(
            "/sessions", update, "/sessions", "/use 1"
        )
        self.assertIn("会话：second", chosen)
        self.assertIn("会话：first", refreshed)

    async def test_older_sessions_and_hidden_prefix_collision(self) -> None:
        """完整 ID、唯一前缀与第二页序号均能找回三十条以外的会话。"""
        self.seed("demo-old", "early-task", *(f"recent-{i}" for i in range(29)))
        self.seed("demo-new")
        direct, unique, overlap, page, selected, out = await self.chat(
            "/use demo-old",
            "/use early-",
            "/use demo-",
            "/sessions 2",
            "/use 2",
            "/use 3",
        )
        self.assertIn("会话：demo-old", direct)
        self.assertIn("会话：early-task", unique)
        self.assertIn("前缀不唯一", overlap)
        self.assertNotIn("会话：demo-new", overlap)
        self.assertIn("demo-old", page)
        self.assertNotIn("demo-new", page)
        self.assertIn("会话：demo-old", selected)
        self.assertIn("序号", out)
        self.assertNotIn("会话：", out)

    async def test_exact_id_and_literal_prefix(self) -> None:
        """先查完整 ID，区分大小写和下划线，不把通配符当作会话范围。"""
        self.seed("run", "run-x", "Run_x", "run_more", "runAmore")
        for key, expected in (("run", "run"), ("Run", "Run_x"), ("run_", "run_more")):
            with self.subTest(key=key):
                (screen,) = await self.chat("/use " + key)
                self.assertEqual(
                    re.findall(r"会话：([a-zA-Z0-9_-]+)", screen), [expected]
                )
        for key in ("run*", "run%", "run?", "run[", "id:run_", "x" * 65):
            with self.subTest(key=key):
                failure, tail = await self.chat("/use " + key, "/sessions")
                self.assertNotIn("会话：", failure)
                self.assertIn("本地会话", tail)

    async def test_numeric_id_and_invalid_page(self) -> None:
        """纯数字 ID 可显式区分，越界页不会把上一页编号改指其他会话。"""
        self.seed("1", "first")
        _, one, numeric = await self.chat("/sessions", "/use 1", "/use id:1")
        self.assertIn("会话：first", one)
        self.assertIn("会话：1", numeric)
        for page in ("0", "-1", "bad", "1 2", "9" * 64, "3"):
            with self.subTest(page=page):
                _, error, selected = await self.chat(
                    "/sessions", "/sessions " + page, "/use 1"
                )
                self.assertIn("页", error)
                self.assertIn("会话：first", selected)

    async def test_exact_bound_session_without_a_turn(self) -> None:
        """只做项目绑定的会话按完整编号重开，未发过消息也不伪造问答。"""
        self.assertIsNone(self.sessions.get("old"))
        switched, overview = await self.chat("/use old", "/project overview")
        self.assertIn("会话：old", switched)
        self.assertIn(self.driver.case.pid, overview)
        self.assertIsNone(self.sessions.get("old"))

    async def test_brackets_in_saved_titles_remain_text(self) -> None:
        """问题中的参考文献标记必须按原样列出，不解析为终端格式。"""
        for index, title in enumerate(("[attention]", "[/ref]")):
            key = f"bracket-{index}"
            self.sessions.acquire(key, "seed")
            self.sessions.save(
                key, "seed", {"turn_id": "t-" + key, "question": title}, release=True
            )
        listing, chosen = await self.chat("/sessions", "/use 1")
        self.assertIn("[attention]", listing)
        self.assertIn("[/ref]", listing)
        self.assertIn("会话：bracket-1", chosen)
