"""以逐篇授权的临时文库重放比较方向、训练预算与否定范围。"""

from __future__ import annotations

import re
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from papertrail.project_lookup import lookup
from papertrail.projects import ProjectStore

_CLAIM = "challenge 类别原型在所有数据集上均能公平地提高分类精度。"
_BUDGET = "预算或划分不一致"
_LEAK = "标签或选模泄漏"
_FAIL = "反例"


class ChallengeAttributionTests(unittest.TestCase):
    """验证实际命令能回读完整原句，不能从其他论文补上缺失条件。"""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory(dir=".runtime")
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.store = ProjectStore(root / "projects.sqlite3")
        self.store.create("独立反证", thread_id="t")
        self.path = root / "library.sqlite3"
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript("""
                CREATE TABLE papers(paper_id TEXT PRIMARY KEY,title TEXT);
                CREATE TABLE passages(chunk_id TEXT PRIMARY KEY,paper_id TEXT,
                                      page INTEGER,text TEXT);
                INSERT INTO papers VALUES('p','论文'),('other','未授权');
                INSERT INTO passages VALUES('secret','other',1,'类别原型准确率下降。');
            """)

    def probe(self, sentence: str, kind: str, expected: bool) -> None:
        """按类别核对真实候选，避免把“未知”标题当成命中。"""
        full = "引言。  " + sentence
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT OR REPLACE INTO passages VALUES('c','p',7,?)", (full,))
        reply = lookup(self.store, "t", _CLAIM, ["p"])
        self.assertNotIn("secret", reply)
        self.assertIn(f"【{kind}】" + ("1 条候选" if expected else "未知"), reply)
        for command in re.findall(r"^/project (study .+)$", reply, re.M):
            start, end = map(int, command.split()[-1].split(":"))
            self.assertEqual(full[start:end], sentence)
            self.assertIn(sentence, lookup(self.store, "t", command, ["p"]))

    def test_parallel_budgets(self) -> None:
        """两种语言及对照在前时均能按单位比较。"""
        for sentence in (
            "类别原型和基线分别训练了 120 轮和 30 轮。",
            "基线与类别原型分别训练了30和120步。",
            "Class centroids and the baseline were trained for 120 and 30 epochs, "
            "respectively.",
            "The baseline and class centroids ran for 30 steps and 120 steps "
            "respectively.",
        ):
            with self.subTest(sentence=sentence):
                self.probe(sentence, _BUDGET, True)

    def test_budget_units_and_subjects(self) -> None:
        """混合单位、缺少明确对应、其他对象及相同训练量不推导差异。"""
        for sentence in (
            "类别原型和基线分别训练了 30 轮和 30 轮。",
            "类别原型和基线分别训练了 120 步和 30 轮。",
            "类别原型与基线训练了 120 轮和 30 轮。",
            "类别原型报告中，甲和基线分别训练了 120 轮和 30 轮。",
            "Class centroids and the baseline ran for 20 steps and 30 epochs, "
            "respectively.",
            "Class centroids and the baseline ran for 20 and 20 epochs, respectively.",
        ):
            with self.subTest(sentence=sentence):
                self.probe(sentence, _BUDGET, False)

    def test_direction(self) -> None:
        """明确的准确率比较保留原文，不能倒置主客体。"""
        for sentence in (
            "类别原型在 B 组的准确率仅为 81%，低于基线的 84%。",
            "类别原型在 B 组的准确率低于基线。",
            "Class centroids performed worse than the baseline on split B.",
            "类别原型未能超过普通线性模型。",
        ):
            with self.subTest(sentence=sentence):
                self.probe(sentence, _FAIL, True)
        for sentence in (
            "基线未能超过类别原型。",
            "基线的准确率低于类别原型。",
            "The baseline did not outperform class centroids.",
            "Class centroids did not perform worse than the baseline.",
            "类别原型的损失低于基线。",
            "类别原型的训练成本低于基线。",
            "类别原型的准确率不低于基线。",
            "移除类别原型后，准确率低于基线。",
            "类别原型在 B 组的准确率未下降。",
        ):
            with self.subTest(sentence=sentence):
                self.probe(sentence, _FAIL, False)

    def test_denial_scope(self) -> None:
        """未使用目标标签不自动否定后续独立谓词。"""
        for sentence, kind in (
            ("类别原型没有使用目标标签，但训练 120 轮，基线仅训练 30 轮。", _BUDGET),
            ("类别原型不使用目标域标签，但根据测试集准确率调参。", _LEAK),
            ("类别原型未使用目标域标签，但在 B 上准确率下降。", _FAIL),
            (
                "Class centroids did not use target labels, "
                "but performed worse than the baseline.",
                _FAIL,
            ),
        ):
            with self.subTest(sentence=sentence):
                self.probe(sentence, kind, True)
        for sentence in (
            "类别原型不使用目标域标签，也未根据测试集调参。",
            "类别原型不使用目标域标签，但基线根据测试集调参。",
            "类别原型未根据测试集选模。",
            "类别原型未使用目标域标签，但根据源域验证集调参。",
        ):
            with self.subTest(sentence=sentence):
                self.probe(sentence, _LEAK, False)
