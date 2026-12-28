"""合成论文验证跨领域检索范围、变量映射和未知回退。"""

from __future__ import annotations

import re
import shlex
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from papertrail.project_analogy import analogy_command
from papertrail.project_lookup import SCOPED_ACTIONS, lookup
from papertrail.project_reading import reading_command
from papertrail.projects import ProjectStore


class AnalogyTests(unittest.TestCase):
    """使用临时库，只向产品提供排除领域和目标问题。"""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.store = ProjectStore(root / "projects.sqlite3")
        self.store.create("迁移", thread_id="t")
        self.path = root / "library.sqlite3"
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript("""
                CREATE TABLE papers(paper_id TEXT PRIMARY KEY,title TEXT);
                CREATE TABLE passages(chunk_id TEXT PRIMARY KEY,paper_id TEXT,
                                      page INTEGER,text TEXT);
            """)
            db.executemany(
                "INSERT INTO papers VALUES(?,?)",
                [
                    ("a", "Remote sensing classification"),
                    ("b", "Satellite imagery and machine translation"),
                    ("c", "A new algorithm"),
                    ("d", "Speech classification"),
                    ("e", "Clinical diagnosis"),
                ],
            )
            db.executemany(
                "INSERT INTO passages VALUES(?,?,?,?)",
                [
                    ("c1", "a", 2, "我们采用自训练处理遥感样本。"),
                    ("c2", "b", 1, "We apply self-training to multiple tasks."),
                    ("c3", "c", 1, "We apply self-training to the proposed network."),
                    ("c4", "d", 2, "前言。"),
                    (
                        "c5",
                        "d",
                        4,
                        "音频。  We use self-training with confidence thresholds.",
                    ),
                    ("c6", "e", 6, "受限。我们采用数据增强改善分类精度。"),
                ],
            )

    def ask(self, problem: str = "高光谱分类标注样本有限", domain: str = "遥感") -> str:
        """允许四篇，其中一篇明确属于外领域。"""
        return analogy_command(
            self.store, "t", ["analogy", domain, problem], list("abcd")
        )

    def update(self, text: str) -> None:
        """仅调整语音论文的方法摘录。"""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE passages SET text=? WHERE chunk_id='c5'", (text,))

    def test_lookup_route(self) -> None:
        """含空格的普通问题必须沿用终端的范围过滤。"""
        self.assertIn("analogy", SCOPED_ACTIONS)
        request = "analogy 遥感 高光谱分类 标注样本有限"
        result = lookup(self.store, "t", request, list("abcd"))
        self.assertIn("confidence thresholds", result)
        self.assertNotIn("受限", result)
        self.assertNotIn(
            "confidence thresholds", lookup(self.store, "t", request, ["a"])
        )

    def test_mapping_and_reopen(self) -> None:
        """严格回读正确片段，区分原文和待验证映射。"""
        result = self.ask()
        for marker in (
            "语音",
            "自训练",
            "训练区域",
            "失效条件",
            "最小验证",
            "页 4",
            "c5",
        ):
            self.assertIn(marker, result)
        self.assertNotIn("数据增强", result)
        self.assertIn("仅命中方法词", result)
        command = re.search(r"(?m)^/project (study .+)$", result)
        self.assertIsNotNone(command)
        args = shlex.split(command[1])
        self.assertEqual(args[:4], ["study", "d", "2", "方法"])
        self.assertIn(
            "We use self-training with confidence thresholds.",
            reading_command(self.store, "t", args, ["d"]),
        )

    def test_fail_closed_domains(self) -> None:
        """未知领域、混合题名、不明题名不能作为跨域依据。"""
        self.assertIn("未知", self.ask(domain="遥感,语音"))
        self.assertIn("未知", self.ask("语音识别少样本分类"))
        with self.assertRaisesRegex(ValueError, "排除领域"):
            self.ask(domain="遥感,未知领域")
        self.update("We use self-training for remote sensing.")
        self.assertIn("未知", self.ask())

    def test_scope(self) -> None:
        """区分未限定、空授权和错误绑定。"""
        args = ["analogy", "遥感", "低资源识别"]
        self.assertIn("数据增强", analogy_command(self.store, "t", args, None))
        self.assertIn("未知", analogy_command(self.store, "t", args, ["d' OR 1=1 --"]))
        with self.assertRaisesRegex(ValueError, "绑定"):
            analogy_command(self.store, "other", args, None)
        self.path.rename(self.path.with_suffix(".moved"))
        self.assertIn("未知", analogy_command(self.store, "t", args, []))
        with self.assertRaisesRegex(ValueError, "不可读"):
            analogy_command(self.store, "t", args, None)
        self.assertFalse(self.path.exists())

    def test_no_automatic_few_shot_match(self) -> None:
        """避免少样本规则空分支误匹配所有问题。"""
        self.update("We employ data augmentation for audio signals.")
        for problem in ("高光谱类别不平衡", "长距离依赖", "暂时不明", "domain shift"):
            with self.subTest(problem=problem):
                self.assertIn("未知", self.ask(problem))
        self.assertIn("数据增强", self.ask("few-shot classification"))
        self.update("We employ data augmentation for few-shot audio classification.")
        self.assertIn("同句命中问题词与方法词", self.ask())

    def test_noise(self) -> None:
        """独立控制否定、引述、疑问和未实施的方法。"""
        for text in (
            "We do not use self-training.",
            "We propose a method without data augmentation.",
            "Other authors proposed self-training for audio.",
            "We use data augmentation in future work.",
            "我们提出分类器，未使用数据增强。",
            "我们采用数据增强吗？",
        ):
            with self.subTest(text=text):
                self.update(text)
                self.assertIn("未知", self.ask())

    def test_other_mechanisms(self) -> None:
        """逐个核对方法、对应的高光谱变量和失效条件。"""
        for problem, method, variable in (
            ("长距离依赖", "自注意力", "波段"),
            ("长尾分类", "加权交叉熵", "训练像元数"),
            ("跨域分类", "梯度反转", "场景编号"),
        ):
            self.update(f"本文采用{method}优化语音识别模型。")
            result = self.ask("高光谱" + problem)
            for item in (method, variable, "失效条件", "最小验证"):
                self.assertIn(item, result)

    def test_invalid(self) -> None:
        """异常文本和过长输入不渲染。"""
        self.update("我们采用数据增强。\x1b[2J")
        with self.assertRaisesRegex(ValueError, "异常"):
            self.ask()
        with self.assertRaisesRegex(ValueError, "用法"):
            self.ask("a" * 2001)
