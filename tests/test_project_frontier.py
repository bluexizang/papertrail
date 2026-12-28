"""检查研究问题覆盖统计、实际回读和范围边界。"""

import sqlite3
import unittest
from contextlib import closing

from papertrail.project_lookup import lookup
from tests import test_project_lookup as fixtures


class FrontierTests(unittest.TestCase):
    """临时索引包含跨篇、跨段和同段三类组合。"""

    def setUp(self) -> None:
        """复用两篇文献和按页排序的测试索引。"""
        fixture = fixtures.ProjectLookupTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.fixture = fixture
        self.store = fixture.store
        self.pid = fixture.pid
        item = self.store.add(self.pid, "question", "训练条件是否一致", "a")
        self.command = "frontier " + item["id"] + " "

    def test_categories_and_readback(self) -> None:
        """按篇去重，重放每条原文命令，并验证只读。"""
        self.fixture._seed()
        before = self.store.timeline(self.pid)
        result = lookup(self.store, "a", self.command + "epochs seeds|种子", None)
        self.assertIn("可检索文本 · 2 篇 · 7 段", result)
        self.assertIn("同段共现 · 1 篇", result)
        self.assertIn("仅命中部分概念 · 1 篇", result)
        self.assertIn("概念 1 · epochs · 2 篇", result)
        self.assertIn("[p3] /project read p 3", result)
        self.assertIn(fixtures._HIT, lookup(self.store, "a", "read p 3", ["p"]))
        self.assertEqual(before, self.store.timeline(self.pid))

    def test_split_and_scope(self) -> None:
        """同篇分段不能混作同段，未授权论文不进入统计和示例。"""
        self.fixture._seed()
        result = lookup(self.store, "a", self.command + "前段 后段", ["p", "missing"])
        self.assertIn("同段共现 · 0 篇", result)
        self.assertIn("同篇分段 · 1 篇", result)
        self.assertIn("另有 1 篇", result)
        self.assertIn("[p2] /project read p 2", result)
        self.assertIn("[p4] /project read p 4", result)
        self.assertNotIn("[q", result)
        empty = lookup(self.store, "a", self.command + "前段 后段", [])
        self.assertIn("没有可读片段", empty)

    def test_missing_combinations(self) -> None:
        """区分词汇不足、分散出现和新增共现。"""
        self.fixture._seed()
        cmd = self.command + "前段 外篇"
        limited = lookup(self.store, "a", cmd, ["p"])
        self.assertIn("概念覆盖不足", limited)
        self.assertNotIn("待核查的组合", limited)
        report = lookup(self.store, "a", cmd, None)
        self.assertIn("待核查的组合", report)
        self.assertIn("不能证明研究空白", report)
        with closing(sqlite3.connect(self.fixture.library)) as db, db:
            db.execute("UPDATE passages SET text='前段和外篇' WHERE chunk_id='p2'")
        self.assertIn("已有同篇候选", lookup(self.store, "a", cmd, None))

    def test_invalid_inputs_and_missing_index(self) -> None:
        """拒绝空词、重复别名、错误条目和缺失索引。"""
        other = self.store.add(self.pid, "decision", "固定划分", "a")
        for arg in ("A", "A|B b", "A| B", "A B C D E", "A B"):
            with self.subTest(arg=arg), self.assertRaises(ValueError):
                lookup(self.store, "a", self.command + arg, None)
        self.assertFalse(self.fixture.library.exists())
        with self.assertRaisesRegex(ValueError, "研究问题"):
            lookup(self.store, "a", f"frontier {other['id']} A B", None)
