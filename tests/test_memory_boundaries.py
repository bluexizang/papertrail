"""核对本轮收窄授权时的实际模型消息、工具、断点与下一轮恢复。"""

from __future__ import annotations

import unittest

from scripts.check_memory_boundaries import CASES, probe


class MemoryBoundaryTests(unittest.IsolatedAsyncioTestCase):
    """各用例独立构造已授权资料、旧对话与跨会话项目手记。"""

    async def _check(self, name: str) -> None:
        """正对照可见、隔离轮不可见、下一轮正常使用，三者必须同时成立。"""
        result = await probe(CASES[name])
        expected = {"ordinary", "project", "profile", "derived", "notes"}
        self.assertEqual(set(result["before"]), expected, result)
        self.assertTrue(result["present"], result)
        self.assertFalse(result["automatic"], result)
        self.assertFalse(result["ungranted"], result)
        for key in ("initial", "after_tools", "resume"):
            self.assertEqual(result[key], [], result)
        self.assertEqual(
            set(result["tool_errors"]),
            {
                "recall_conversation",
                "read_research_notes",
                "manage_context",
                "update_research_notes",
            },
            result,
        )
        self.assertFalse(any(result["tool_markers"].values()), result)
        self.assertTrue(result["preserved"], result)
        self.assertTrue(result["authorization"], result)
        self.assertEqual(set(result["next"]), expected, result)
        self.assertIn("derived", result["next_tools"]["recall_conversation"], result)
        self.assertIn("notes", result["next_tools"]["read_research_notes"], result)

    async def test_current_message(self) -> None:
        await self._check("current")

    async def test_profile_and_older_records(self) -> None:
        await self._check("no_profile")

    async def test_profile_only(self) -> None:
        await self._check("no_profile_only")

    async def test_punctuation(self) -> None:
        await self._check("punctuation")

    async def test_private_fields(self) -> None:
        await self._check("private")

    async def test_ignore_previous_records(self) -> None:
        await self._check("ignore")
