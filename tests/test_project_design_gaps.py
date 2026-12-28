"""在授权临时库中核对研究设计矩阵的证据边界。"""

from __future__ import annotations

import re
import shlex
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from papertrail.project_gaps import design_gaps_command
from papertrail.project_lookup import SCOPED_ACTIONS, lookup
from papertrail.project_reading import reading_command
from papertrail.projects import ProjectStore


class DesignGapsTests(unittest.TestCase):
    """每个方法独立建库，保留一篇未授权和一篇缺文。"""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.store = ProjectStore(root / "projects.sqlite3")
        self.store.create("设计", thread_id="t")
        self.path = root / "library.sqlite3"
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript("""
                CREATE TABLE papers(paper_id TEXT PRIMARY KEY,title TEXT);
                CREATE TABLE passages(chunk_id TEXT PRIMARY KEY,paper_id TEXT,
                                      page INTEGER,text TEXT);
                INSERT INTO papers VALUES('a','甲'),('b','乙'),
                                         ('c','缺文'),('x','外篇');
                INSERT INTO passages VALUES('x1','x',1,'我们在私密 D2 上测试 M2。');
            """)

    def put(self, paper: str, *texts: str) -> None:
        """写入指定合成段落。"""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executemany(
                "INSERT OR REPLACE INTO passages VALUES(?,?,?,?)",
                [(f"{paper}{n}", paper, n, text) for n, text in enumerate(texts, 1)],
            )

    def ask(self, *axes: str, scope: str = "a") -> str:
        """默认只授权论文甲。"""
        return design_gaps_command(self.store, "t", ["design-gaps", *axes], list(scope))

    def test_grid(self) -> None:
        """四格分别有正文、附录、仅提及和本地未见。"""
        self.put(
            "a",
            "我们在 D1 上测试 M1。",
            "D1 可能适用 M2，尚未测试。",
            "Appendix A",
            "We evaluated M1 on D2.",
        )
        self.assertIn("design-gaps", SCOPED_ACTIONS)
        result = lookup(self.store, "t", "design-gaps D1,D2 M1,M2", ["a"])
        self.assertNotIn("私密", result)
        self.assertIn("4 格", result)
        for marker in (
            "【正文实验候选】",
            "【附录实验候选】",
            "【同段提及】",
            "本地未见",
        ):
            self.assertEqual(result.count(marker), 1, result)
        self.assertIn("外部检索未执行", result)
        self.assertNotIn("私密", result)
        self.assertIn("设计条件未齐", result)

    def test_five_axes_and_reopen(self) -> None:
        """按五轴及别名限制原句，同时回读标题和正文。"""
        quote = "我们在 D1 上评估 M1，采用有监督训练 50 轮并加入噪声。"
        self.put("a", "前言。\n附录 A\n  " + quote)
        result = self.ask("D1", "MX|M1", "有监督", "50 轮", "噪声")
        self.assertIn("三项均有线索", result)
        commands = re.findall(r"(?m)^/project (study .+)$", result)
        self.assertEqual(len(commands), 2, result)
        for command, expected in zip(commands, (quote, "附录 A"), strict=True):
            self.assertIn(
                expected, reading_command(self.store, "t", shlex.split(command), ["a"])
            )
        self.assertIn("未知，证据不足", self.ask("D1", "M1", "任意", "20 轮"))

    def test_appendix_boundary(self) -> None:
        """不同论文不继承标题，引用附录不触发标题切换，重复研究按篇计。"""
        self.put("a", "我们在 D1 上测试 M1。", "附录 B", "我们在 D1 上测试 M1。")
        self.put("b", "细节见附录 A。", "我们在 D1 上测试 M1。")
        result = self.ask("D1", "M1", scope="ab")
        self.assertIn("实验候选 2 篇（正文 2，附录 1）", result)
        self.assertIn("少量工作", result)
        self.assertIn("【正文实验候选】b", result)
        self.assertNotIn("【附录实验候选】b", result)

    def test_controls(self) -> None:
        """防止跨句、否定、跨对照和未来时误报。"""
        for text in (
            "我们没有在 D1 上训练 M1。",
            "我们在 D1 上测试 M2，在 D2 上测试 M1。",
            "我们在 D1 上测试 M2。M1 为早期模型。",
            "We will evaluate M1 on D1.",
            "Previous work evaluated M1 on D1.",
            "我们在 D1 上测试 M1 吗？",
        ):
            with self.subTest(text=text):
                self.put("a", text)
                result = self.ask("D1", "M1")
                self.assertIn("【同段提及】", result)
                self.assertNotIn("【正文实验候选】", result)

    def test_conditions(self) -> None:
        """半监督不能误配为有监督，数值不能取子串。"""
        self.put("a", "我们在 D1 上测试 M1，在 D2 上测试 M2 并训练 60 轮。")
        self.assertIn("成本 未知", self.ask("D1", "M1"))
        self.put(
            "a",
            "We trained M1 on D1 for 150 epochs with semi-supervised labels and noise.",
        )
        self.assertIn(
            "监督 semi-supervised · 成本 150 epochs · 鲁棒性 noise",
            self.ask("D1", "M1"),
        )
        for term in ("supervised", "50 epochs", "M10"):
            self.assertIn("未知，证据不足", self.ask("D1", "M1", term))

    def test_missing(self) -> None:
        """缺文与词表覆盖不足不可称为本地未见。"""
        self.put("a", "D1", "M1")
        self.assertIn("本地未见", self.ask("D1", "M1"))
        for scope in ("ac", "c", ""):
            result = self.ask("D1", "M1", scope=scope)
            self.assertNotIn("本地未见", result)
            self.assertIn("未知", result)

    def test_access(self) -> None:
        """未绑定、缺库、空范围和无限制读取分开处理。"""
        args = ["design-gaps", "D2", "M2"]
        with self.assertRaisesRegex(ValueError, "绑定"):
            design_gaps_command(self.store, "unknown", args, None)
        self.assertIn("私密", design_gaps_command(self.store, "t", args, None))
        self.assertNotIn(
            "私密", design_gaps_command(self.store, "t", args, ["x' OR 1=1 --"])
        )
        self.path.rename(self.path.with_suffix(".moved"))
        self.assertIn("未知", self.ask("D1", "M1", scope=""))
        with self.assertRaisesRegex(ValueError, "不可读"):
            self.ask("D1", "M1")
        self.assertFalse(self.path.exists())

    def test_invalid(self) -> None:
        """限制格数、同义词重复和异常转义。"""
        for axes in (("D|M", "M"), ("D,,A", "M"), ("D1,D2,D3,D4,D5", "M1,M2,M3,M4,M5")):
            with self.assertRaises(ValueError):
                self.ask(*axes)
        self.put("a", "D1 M1\x1b[2J")
        with self.assertRaisesRegex(ValueError, "异常"):
            self.ask("D1", "M1")
