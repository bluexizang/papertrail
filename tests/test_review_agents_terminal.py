"""以实际 TXT、项目与终端命令核对复核、回读和授权切换。"""

from __future__ import annotations

import argparse
import asyncio
import io
import re
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from papertrail.config import Settings
from papertrail.knowledge_bases import KnowledgeBaseRegistry
from papertrail.library import PaperLibrary
from papertrail.terminal import chat_loop


class ReviewAgentsTerminalTests(unittest.TestCase):
    """模拟键盘，保留实际路由、索引、LangGraph 角色与项目库。"""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.settings = Settings(data_dir=root / "cli")
        source = root / "候选 摘要.txt"
        source.write_text(
            "Cobalt precision increased by 4 points on the fixed split.\n"
            "However Cobalt failed at night. Limitations remain.",
            encoding="utf8",
        )
        with closing(PaperLibrary(self.settings)) as library:
            self.paper = library.ingest(source, keyword_only=True)["paper_id"]
        registry = KnowledgeBaseRegistry(self.settings.data_dir)
        self.visible = registry.create("当前项目")["id"]
        registry.add_papers(self.visible, [self.paper])
        self.empty = registry.create("空范围")["id"]
        self.review = (
            f"/project review-agents team {self.paper} What's Cobalt precision?"
        )

    def cli(self, *commands: str, thread: str = "r") -> str:
        """每次重建终端状态，不调用外部模型。"""
        args = argparse.Namespace(
            thread=thread, online=False, online_only=False, folder=None
        )
        output = io.StringIO()
        with (
            patch("builtins.input", side_effect=[*commands, "/exit"]),
            patch("papertrail.runtime.run_question") as model,
            redirect_stdout(output),
        ):
            asyncio.run(chat_loop(self.settings, args))
        model.assert_not_called()
        return output.getvalue()

    def test_review_resume_read_and_change_scope(self) -> None:
        text = self.cli("/project create 复核", f"/kb use {self.visible}", self.review)
        self.assertIn("What's Cobalt precision?", text)
        self.assertIn("completed", text)
        self.assertIn("本机规则 · team", text)
        self.assertIn("跨角色重叠", text)
        self.assertIn("预算 · 检索", text)
        commands = re.findall(r"(?m)^/project review-agents resume [0-9a-f]{24}$", text)
        self.assertEqual(len(commands), 1, text)
        resume = commands[0]
        back = re.findall(r"(?m)^/project study open \S+$", text)[0]
        self.assertIn(resume, self.cli("/project review-agents"))
        self.assertIn("Cobalt precision increased", self.cli(back))
        with patch("papertrail.project_review_agents.EvidenceRanker") as rank:
            self.assertIn(back, self.cli(resume))
            rank.assert_not_called()
        for switch, expected in (
            ("/scope online", "仅限在线"),
            (f"/kb use {self.empty}", "范围"),
        ):
            with self.subTest(switch=switch):
                with patch("papertrail.project_lookup._read") as read:
                    denied = self.cli(switch, resume, back, self.review)
                    read.assert_not_called()
                self.assertIn(expected, denied)
                self.assertNotIn("Cobalt", denied)
                self.assertNotIn(resume, denied)
        other = self.cli("/project create 另一项目", resume, thread="other")
        self.assertNotIn("Cobalt", other)
        self.assertIn("不属于当前项目", other)

    def test_simple_question_and_unbound(self) -> None:
        self.assertIn("绑定研究项目", self.cli(self.review))
        query = f"/project review-agents single {self.paper} How many Cobalt points?"
        result = self.cli("/project create 简单题", query)
        self.assertIn("本机规则 · single", result)
        self.assertIn("阅读角色", result)
        self.assertNotIn("反证角色", result)
