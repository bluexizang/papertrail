"""用临时文献验证主动反证的授权、原文定位和误报控制。"""

from __future__ import annotations

import argparse
import asyncio
import io
import re
import shlex
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from papertrail.config import Settings
from papertrail.knowledge_bases import KnowledgeBaseRegistry
from papertrail.project_challenge import challenge_command
from papertrail.project_reading import reading_command
from papertrail.projects import ProjectStore
from papertrail.terminal import chat_loop


class ChallengeTests(unittest.TestCase):
    """不使用现存研究数据。"""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.store = ProjectStore(root / "projects.sqlite3")
        self.store.create("测试", thread_id="a")
        self.path = root / "library.sqlite3"
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript("""
                CREATE TABLE papers(paper_id TEXT PRIMARY KEY,title TEXT);
                CREATE TABLE passages(chunk_id TEXT PRIMARY KEY,paper_id TEXT,
                                      page INTEGER,text TEXT);
                INSERT INTO papers VALUES('p','论文'),('other','外篇');
                INSERT INTO passages VALUES('o','other',1,'私密对比学习准确率下降。');
                INSERT INTO passages VALUES('first','p',1,'无关原文。');
            """)

    def ask(
        self, text: str, claim: str = "对比学习首次在所有划分下稳定提升性能"
    ) -> str:
        """仅授权主论文，第二段放入当前样例。"""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO passages VALUES('second','p',5,?)", (text,)
            )
        return challenge_command(self.store, "a", ["challenge", claim], ["p"])

    def test_coordinates(self) -> None:
        """逐个用精读命令重开带偏移的原文。"""
        quote = "在噪声 0.5 时，对比学习精度下降。"
        result = self.ask("前言🔦。  " + quote)
        self.assertIn("页 5 · second", result)
        self.assertIn("【反例】1 条", result)
        command = re.search(r"(?m)^/project (study .+)$", result)
        self.assertIsNotNone(command)
        args = shlex.split(command[1])
        self.assertEqual(args[2], "2")
        self.assertIn(quote, reading_command(self.store, "a", args, ["p"]))
        self.assertNotIn("私密", result)

    def test_terminal_scope_and_reopen(self) -> None:
        """终端切换知识库后只给获准的反例，复制命令重读并验证在线拒绝。"""
        quote = "在噪声 0.5 时，对比学习精度下降。"
        self.ask(quote)
        root = self.store.path.parent
        registry = KnowledgeBaseRegistry(root)
        key = registry.create("已授权")["id"]
        registry.add_papers(key, ["p"])
        command = "/project challenge 对比学习在所有划分下稳定提升性能"
        steps = iter(
            [f"/kb use {key}", command, "reopen", "/scope online", command, "/exit"]
        )
        output = io.StringIO()

        def answer(_: str) -> str:
            value = next(steps)
            if value == "reopen":
                found = re.search(r"(?m)^/project study p .+$", output.getvalue())
                self.assertIsNotNone(found, output.getvalue())
                assert found is not None
                return found[0]
            return value

        args = argparse.Namespace(
            thread="a", online=False, online_only=False, folder=None
        )
        with (
            patch("builtins.input", side_effect=answer),
            patch("papertrail.runtime.run_question") as run,
            redirect_stdout(output),
        ):
            asyncio.run(chat_loop(Settings(data_dir=root), args))
        run.assert_not_called()
        result = output.getvalue()
        self.assertNotIn("私密", result)
        self.assertIn("批判精读", result)
        self.assertGreaterEqual(result.count(quote), 2)
        self.assertIn("不能补查本地论文", result)

    def test_alias(self) -> None:
        """只给一个机制名，另一种语言的近似机制可回读。"""
        result = self.ask(
            "We use a momentum teacher for adaptation.", "均值教师可提高分类精度"
        )
        self.assertIn("【异名近似机制】1 条", result)
        self.assertIn("momentum teacher", result)

    def test_controls(self) -> None:
        """独立校验同词、等预算、否定、非同单位及跨句噪声。"""
        for text in (
            "对比学习训练 100 轮，基线也训练 100 轮。",
            "对比学习训练 100 步，基线训练 10 轮。",
            "对比学习未使用目标域标签训练。",
            "对比学习训练后目标域标签仅用于测试。",
            "对比学习使用源域验证集选模，最终报告测试集精度。",
            "对比学习未根据测试集选模。",
            "我们没有采用 InfoNCE 训练。",
            "We never used InfoNCE.",
            "对比学习是否未提升？",
            "对比学习并非没有增益。",
            "去掉对比学习后性能下降。",
            "Without contrastive learning, accuracy dropped.",
            "对比学习用于图像分类。文本识别方法性能下降。",
            "对比结果表明网络性能下降。",
        ):
            with self.subTest(text=text):
                self.assertNotIn("/project study", self.ask(text))

    def test_specific_signals(self) -> None:
        """验证独立风险与各自证伪要求。"""
        for text, kind in (
            ("对比学习使用了20个目标域标签训练。", "标签或选模泄漏"),
            ("对比学习根据测试准确率选择最佳模型。", "标签或选模泄漏"),
            ("对比学习采用不同划分与基线比较。", "预算或划分不一致"),
            ("对比学习训练 80 轮，基线 10 轮。", "预算或划分不一致"),
            ("只用标准增强即可与对比学习持平。", "更简单解释"),
            ("Contrastive learning did not improve on dataset B.", "反例"),
        ):
            with self.subTest(text=text):
                result = self.ask(text)
                self.assertIn(f"【{kind}】1 条", result)
                self.assertIn(text, result)
                self.assertIn("推翻条件", result)

    def test_unknown(self) -> None:
        """无法识别的主题和空结果都保留未知。"""
        self.assertIn(
            "不能证明首创", self.ask("对比学习性能下降。", "我的模型效果最好")
        )
        self.assertIn("未找到", self.ask("无信息。"))
        self.assertIn(
            "【反例】1 条",
            self.ask(
                "AquaNet failed to improve on split B.", "AquaNet boosts performance"
            ),
        )

    def test_scope(self) -> None:
        """未绑定、空范围和无限定三者行为分开。"""
        args = ["challenge", "对比学习"]
        with self.assertRaisesRegex(ValueError, "绑定"):
            challenge_command(self.store, "b", args, None)
        self.assertIn("私密", challenge_command(self.store, "a", args, None))
        self.assertNotIn(
            "私密", challenge_command(self.store, "a", args, ["p' OR 1=1 --"])
        )
        self.path.rename(self.path.with_suffix(".moved"))
        self.assertIn("未找到", challenge_command(self.store, "a", args, []))
        with self.assertRaisesRegex(ValueError, "不可读"):
            challenge_command(self.store, "a", args, None)
        self.assertFalse(self.path.exists())

    def test_malformed(self) -> None:
        """控制字符与过长输入拒绝渲染。"""
        with self.assertRaisesRegex(ValueError, "异常"):
            self.ask("对比学习精度下降。\x1b[2J")
        with self.assertRaisesRegex(ValueError, "用法"):
            self.ask("无关", "a" * 2001)
