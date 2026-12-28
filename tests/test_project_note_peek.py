"""在真实终端隔离检查长手记的本机查看、改选与失效。"""

from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage

from papertrail.project_commands import project_command
from tests import test_project_note_selection as selection
from tests.test_harness import ScriptedModel

_CHOOSE = "/project choose 波段配准"
_PEEK = "/project peek "
_PICK = "/project pick "
_SEND = "/project send"


class NotePeekTests(unittest.IsolatedAsyncioTestCase):
    """复用隔离终端驱动，不继承并重复执行原选择测试。"""

    def setUp(self) -> None:
        """用六条可区分首尾的长手记构建两屏候选。"""
        self.driver = selection.NoteSelectionTests()
        with patch.object(self.driver, "addCleanup", self.addCleanup):
            self.driver.setUp()
        self.chat = self.driver.chat
        c = self.driver.case
        self.notes: dict[str, str] = {}
        for i in range(6):
            body = f"PTHEAD{i}波段配准" + "测" * 350 + f"仅限室内PTTAIL{i}"
            key = c.store.add(c.pid, "failure", body, "old")["id"]
            self.notes[key] = body

    def listed(self, screen: str, count: int) -> list[str]:
        """按屏幕中实际出现的编号确定顺序，避免依赖存储顺序。"""
        keys = sorted((k for k in self.notes if k in screen), key=screen.index)
        self.assertEqual(len(keys), count, screen[:400])
        self.assertNotIn("PTHEAD", screen)
        self.assertNotIn("PTTAIL", screen)
        return keys

    async def test_compare_expand_and_send_different_note(self) -> None:
        """查看后保留原序号，两次对照后只发送最后另选的一条。"""
        model = ScriptedModel(AIMessage(content="已收到"))
        async with self.driver.case._offline(model):
            first, a, b, more, third, picked, _ = await self.chat(
                _CHOOSE,
                _PEEK + "3，1",
                _PEEK + "2",
                "/project more",
                _PEEK + "6 1 4",
                _PICK + "5",
                _SEND,
            )
        initial = self.listed(first, 3)
        self.assertIn("PTTAIL", a)
        keys = self.listed(more, 6)
        self.assertEqual(keys[:3], initial)
        for screen, order in ((a, [3, 1]), (b, [2]), (third, [6, 1, 4])):
            screen = screen.replace("│", "")
            self.assertEqual(screen.count("PTHEAD"), len(order))
            for n in order:
                key = keys[n - 1]
                row = f'{n}.[失败]{key}v1"{self.notes[key]}"'
                self.assertIn(row, screen)
                screen = screen.partition(row)[2]
        self.assertEqual(picked.count("PTHEAD"), 1)
        self.assertIn(self.notes[keys[4]], picked.replace("│", ""))
        self.assertEqual(len(model.requests), 1)
        sent = str(model.requests[0])
        self.assertIn(self.notes[keys[4]], sent)
        for key in set(keys) - {keys[4]}:
            self.assertNotIn(key, sent)
            self.assertNotIn(self.notes[key][:7], sent)
            self.assertNotIn(self.notes[key][-7:], sent)

    async def test_local_comparison_exceeds_prompt_limit(self) -> None:
        """两篇长记录合计超八千字也能本机对照，另选短记录才进入请求。"""
        c = self.driver.case
        bodies = ["蓝光散射" + ch * 4200 + f"PTEND{ch}" for ch in "甲乙"]
        short = "蓝光散射PTSHORT"
        ids = [
            c.store.add(c.pid, "failure", text, "old")["id"]
            for text in [*bodies, short]
        ]
        order: list[str] = []

        def compare(screen: str) -> str:
            """按终端序号找两条长记录，不假定按长度排序。"""
            order.extend(sorted(ids, key=screen.index))
            return _PEEK + ",".join(str(order.index(k) + 1) for k in ids[:2])

        def pick(screen: str) -> str:
            """核对两条全文均可见，再按原编号选择短记录。"""
            for body in bodies:
                self.assertIn(body, screen.replace("│", ""))
            return _PICK + str(order.index(ids[2]) + 1)

        model = ScriptedModel(AIMessage(content="收到"))
        async with c._offline(model):
            await self.chat("/project choose 蓝光散射", compare, pick, _SEND)
        self.assertEqual(len(model.requests), 1)
        sent = str(model.requests[0])
        self.assertIn(short, sent)
        for marker in (*ids[:2], "甲甲甲", "乙乙乙", "PTEND"):
            self.assertNotIn(marker, sent)

    async def test_peek_cannot_confirm_or_reuse_preview(self) -> None:
        """查看不创建发送资格，预览和其他命令也不能沿用候选。"""
        with patch("papertrail.runtime.run_question", new_callable=AsyncMock) as run:
            shown = await self.chat(_CHOOSE, _PEEK + "1", _SEND)
            self.assertIn("PTTAIL", shown[1])
            for interrupt in ("/help", _PICK + "1"):
                screens = await self.chat(
                    _CHOOSE, _PEEK + "1", interrupt, _PEEK + "1", _SEND
                )
                self.assertNotIn("PTHEAD", screens[-2])
            run.assert_not_awaited()

    async def test_invalid_positions_never_show_partial_text(self) -> None:
        """越界、重复、超数和格式错误均不可先展示合法部分。"""
        with patch("papertrail.runtime.run_question", new_callable=AsyncMock) as run:
            for value in ("1,4", "2,2", "1,,3", "1,2,3,4"):
                with self.subTest(value=value):
                    start = (
                        [_CHOOSE, "/project more"] if value == "1,2,3,4" else [_CHOOSE]
                    )
                    screens = await self.chat(*start, _PEEK + value, _SEND)
                    self.assertNotIn("PTHEAD", screens[-2])
            run.assert_not_awaited()

    async def test_changed_unrequested_entry_cancels_entire_list(self) -> None:
        """第六条变更后，第一条也不能再次查看或按旧编号发送。"""
        c = self.driver.case

        def change(screen: str) -> str:
            """从另一会话修订当前未请求的末项。"""
            key = self.listed(screen, 6)[5]
            c.store.revise(c.pid, key, 1, "波段配准PTREVISED", "old")
            return _PEEK + "1"

        with patch("papertrail.runtime.run_question", new_callable=AsyncMock) as run:
            screens = await self.chat(
                _CHOOSE, "/project more", change, _PICK + "1", _SEND
            )
            self.assertNotIn("PTHEAD", "".join(screens[2:]))
            self.assertNotIn("PTREVISED", "".join(screens[2:]))
            run.assert_not_awaited()

    async def test_retirement_between_two_peeks(self) -> None:
        """首轮可见的条目被停用后，不能从上次查看缓存重放。"""
        c = self.driver.case
        selected = ""

        def remember(screen: str) -> str:
            """记下本次候选列表首项。"""
            nonlocal selected
            selected = self.listed(screen, 3)[0]
            return _PEEK + "1"

        def retire(screen: str) -> str:
            """已显示原文后由作者停用相同版本。"""
            self.assertIn("PTTAIL", screen)
            project_command(c.store, "old", f"retire {selected} 1 停用")
            return _PEEK + "1"

        with patch("papertrail.runtime.run_question", new_callable=AsyncMock) as run:
            screens = await self.chat(_CHOOSE, remember, retire, _PICK + "2", _SEND)
            self.assertNotIn("PTHEAD", "".join(screens[2:]))
            run.assert_not_awaited()
