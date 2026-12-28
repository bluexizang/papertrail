"""检查精读线索始终锚定用户选中的那一次出现。"""

from __future__ import annotations

import re
import sqlite3
import unittest
from contextlib import closing

from papertrail.projects import ProjectStore
from tests import test_project_reading as reading


class ReadingSelectionTests(unittest.TestCase):
    """临时索引同时包含重复词、相邻段和一篇未授权论文。"""

    def setUp(self) -> None:
        """复用原精读测试的项目和命令分词。"""
        self.fixture = reading.ReadingTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.read = self.fixture.read

    def index(self, *texts: str) -> None:
        """按页序替换授权篇，保留无权访问的外篇。"""
        with closing(sqlite3.connect(self.fixture.library)) as db, db:
            db.execute("DELETE FROM passages WHERE paper_id='p'")
            db.executemany(
                "INSERT INTO passages VALUES (?, 'p', ?, ?)",
                [(f"p{i}", i, text) for i, text in enumerate(texts, 1)],
            )

    def cue(self, output: str, label: str = "训练参数") -> str:
        """只检查目的线索，直接原文或相邻上下文不能代替命中。"""
        match = re.search(rf"(?m)^{label} · .+\n│ (.+)$", output)
        self.assertIsNotNone(match, output)
        assert match is not None
        return match[1]

    def test_select_either_occurrence(self) -> None:
        """同段两个模型的相同关键词分别回读，首选句应随选区改变。"""
        self.index("Model A uses seed 7. Model B uses seed 42.")
        choices = re.findall(
            r"(?m)^/project study open \S+$", self.read("study p 1 复现 seed")
        )
        self.assertEqual(len(choices), 2)
        for code, span, expected in zip(
            choices,
            ("[13,17)", "[34,38)"),
            ("Model A uses seed 7.", "Model B uses seed 42."),
            strict=True,
        ):
            output = self.read(code)
            self.assertIn(f"{span}\n│ seed", output)
            self.assertEqual(self.cue(output).strip(), expected)
            self.assertEqual(self.fixture.back(output), code)

    def test_reopen_and_switch_purpose(self) -> None:
        """相同中文短语在不同语境下切换目的，重开仍能回到最初坐标。"""
        text = "甲模型的损失权重为 1，学习率 0.1。🧭乙模型的损失权重为 2，学习率 0.2。"
        self.index(text)
        start = text.rindex("权重")
        original = self.read(f"study p 1 方法 {start}:{start + 2}")
        self.assertIn("乙模型", self.cue(original, "目标"))
        code = self.fixture.back(original)
        self.fixture.store = ProjectStore(self.fixture.store.path)
        changed = self.read(code + " 复现 上下文")
        self.assertIn("学习率 0.2", self.cue(changed))
        self.assertEqual(self.read(self.fixture.back(changed)), original)
        with self.assertRaisesRegex(ValueError, "变化"):
            self.read(code, "b")
        self.index(text + "改版")
        with self.assertRaisesRegex(ValueError, "变化"):
            self.read(code)

    def test_cross_sentence_selection(self) -> None:
        """跨句选中前句尾与后句参数，优先实际选中的关键词。"""
        text = "A uses seed 7. B uses seed 42."
        self.index(text)
        start = text.index("7")
        self.assertEqual(
            self.cue(self.read(f"study p 1 复现 {start}:{len(text)}")).strip(),
            "B uses seed 42.",
        )

    def test_long_sentence_preview(self) -> None:
        """同句两处参数相距超过预览宽度，窗口仍须显示第二处。"""
        text = "A uses seed 7, " + "details " * 60 + "while B uses seed 42."
        self.index(text)
        start = text.rindex("seed")
        output = self.read(f"study p 1 复现 {start}:{start + 4}")
        self.assertIn("B uses seed 42", self.cue(output))
        self.assertNotIn("seed 7", self.cue(output))

    def test_half_open_boundary(self) -> None:
        """贴着选区左端的前一个关键词不能抢占已选中的下一个关键词。"""
        text = "A uses seed 7. B uses seed 42."
        self.index(text)
        begin = text.index("seed") + len("seed")
        stop = text.rindex("seed") + 1
        output = self.read(f"study p 1 复现 {begin}:{stop}")
        self.assertEqual(self.cue(output).strip(), "B uses seed 42.")

    def test_nearest_parameter_in_same_sentence(self) -> None:
        """选中数值而非关键词时，长句预览应定位更近的参数。"""
        text = "A uses seed 7, " + "other details " * 36 + "and B uses seed 42."
        self.index(text)
        output = self.read("study p 1 复现 42")
        self.assertIn("B uses seed 42", self.cue(output))

    def test_neighbor_fallback(self) -> None:
        """本句无目的词时继续优先找含原词的句子，然后比较片段距离。"""
        self.index(
            "Model B uses seed 42.",
            "A uses seed 7.",
            "Model B.",
            "Dataset D.",
            "Dataset E.",
        )
        output = self.read("study p 3 复现 0:7")
        self.assertIn("seed 42", self.cue(output))
        self.assertIn("Dataset D", self.cue(output, "数据与划分"))
        self.assertNotIn("外篇", output)
