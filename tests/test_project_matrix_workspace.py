"""用本机最小索引复核逐格缓存、版本确认、原文变化与权限收窄。"""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from papertrail import project_matrix_auto as extractor
from papertrail.project_lookup import lookup
from papertrail.projects import ProjectStore


class MatrixWorkspaceTests(unittest.TestCase):
    """所有原始材料均为临时合成数据。"""

    def setUp(self) -> None:
        """准备常规论文、条件冲突和未报告值。"""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.path = root / "library.sqlite3"
        self.store = ProjectStore(root / "projects.sqlite3")
        self.pid = self.store.create("课题甲", thread_id="one")["id"]
        self.store.bind("two", self.pid)
        self.store.create("课题乙", thread_id="other")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript(
                """
                CREATE TABLE papers(paper_id TEXT PRIMARY KEY, title TEXT);
                CREATE TABLE passages(
                    chunk_id TEXT, paper_id TEXT, page INT, text TEXT
                );
                INSERT INTO papers VALUES ('p','样例甲'),('q','样例乙'),('r','样例丙');
                INSERT INTO passages VALUES
                  ('c1','p',2,'使用随机划分。训练 20 轮。OA 为 91%。'),
                  ('c2','q',3,'固定划分。训练 50 轮。另一个设置训练 80 轮。'),
                  ('c3','r',5,'只讨论数据。');
                """
            )
        self.edit = 'matrix-edit p 训练轮数 1 "训练 20 轮" "二十轮" "补一条人工说明"'

    def cli(
        self, command: str, thread: str = "one", allowed: list[str] | None = None
    ) -> str:
        """重新打开项目库，验证命令不依赖进程内状态。"""
        return lookup(ProjectStore(self.store.path), thread, command, allowed)

    def confirm(self, preview: str) -> str:
        """只使用刚刚实际预览的确认码。"""
        return preview.splitlines()[-1].removeprefix("/project ")

    def test_incremental_columns_and_failed_cache(self) -> None:
        """列顺序不会触发重算，坏缓存只重算对应格，其他项目没有复用权。"""
        first = self.cli("matrix-auto 训练轮数 数据划分")
        self.assertIn("重算 3 篇 6 格", first)
        self.assertIn("—〔冲突〕", first)
        self.assertIn("—〔未提取〕", first)
        self.assertNotIn("第一名", first)
        with patch.object(
            extractor, "extract_fields", wraps=extractor.extract_fields
        ) as spy:
            self.assertIn("复用 6 格", self.cli("matrix-auto 数据划分 训练轮数"))
            spy.assert_not_called()
            self.assertIn(
                "重算 3 篇 3 格", self.cli("matrix-auto 数据划分 训练轮数 OA")
            )
            self.assertEqual([c.args[1] for c in spy.call_args_list], [["OA"]] * 3)
        with self.store._transaction(write=True) as db:
            db.execute(
                "UPDATE matrix_cache SET result='bad' WHERE paper_id='q' AND field='OA'"
            )
        self.assertIn("重算 1 篇 1 格", self.cli("matrix-auto 数据划分 训练轮数 OA"))
        self.assertIn(
            "复用 0 格", self.cli("matrix-auto 数据划分 训练轮数 OA", "other")
        )
        self.assertEqual(self.store.items(self.pid), [])

    def test_split_filter_and_cell_controls(self) -> None:
        """只按精确划分筛选。冲突的两段证据必须同时保留。"""
        grid = self.cli("matrix-auto --split 随机划分 数据划分、OA")
        self.assertIn("样例甲", grid)
        self.assertNotIn("样例乙", grid)
        self.assertNotIn("样例丙", grid)
        conflict = self.cli("matrix-cell q 训练轮数")
        for part in ("冲突", "训练 50 轮", "训练 80 轮", "第 3 页"):
            self.assertIn(part, conflict)
        self.assertIn("暂不支持", self.cli("matrix-cell p 交换代价"))
        self.assertIn("暂不支持", self.cli("matrix-auto 参数量"))
        for bad in (
            "matrix-auto OA OA",
            "matrix-auto --unknown",
            "matrix-cell q OA 2",
            "matrix-cell p OA 0",
            "matrix-auto --page 2",
            "matrix-cell p",
            "matrix-edit p OA 2 原文 10 跨页",
            "matrix-edit p OA 1 错误摘录 10 错",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.cli(bad)

    def test_scope_is_checked_before_cached_access(self) -> None:
        """预览、缓存、回读和保存均从当前范围重新授权。"""
        self.cli("matrix-auto")
        save = self.confirm(self.cli(self.edit))
        for command in (
            "matrix-auto --papers p,q",
            "matrix-cell p 训练轮数",
            self.edit,
            save,
        ):
            with (
                self.subTest(command=command),
                self.assertRaisesRegex(ValueError, "范围"),
            ):
                self.cli(command, allowed=["q"])
        with self.assertRaisesRegex(ValueError, "范围"):
            self.cli("matrix-auto", allowed=[])
        self.assertNotIn("样例甲", self.cli("matrix-auto", allowed=["q"]))
        with self.assertRaisesRegex(ValueError, "绑定"):
            self.cli("matrix-auto", thread="unbound")
        for thread in ("two", "other"):
            with self.assertRaisesRegex(ValueError, "预览"):
                self.cli(save, thread=thread)
        self.assertNotIn("人工 v", self.cli("matrix-cell p 训练轮数"))

    def test_edit_confirmation_replay_and_reset(self) -> None:
        """相同版本的两个预览至多有一个成功；另一会话可回查并恢复自动值。"""
        save = self.confirm(self.cli(self.edit))
        raced = self.confirm(self.cli(self.edit, "two"))
        self.assertIn("修订 v1", self.cli(save))
        for command, thread in ((save, "one"), (raced, "two")):
            with self.assertRaisesRegex(ValueError, "预览"):
                self.cli(command, thread)
        self.assertIn("二十轮〔人工 v1〕", self.cli("matrix-auto", "two"))
        self.assertNotIn("二十轮", self.cli("matrix-auto", "other"))
        reset = self.confirm(self.cli('matrix-reset p 训练轮数 "撤回修订"', "two"))
        self.assertIn("修订 v2", self.cli(reset, "two"))
        self.assertNotIn("二十轮", self.cli("matrix-auto"))
        detail = self.cli("matrix-cell p 训练轮数")
        self.assertIn("人工 v2 · 恢复自动", detail)
        self.assertIn("人工 v1 · 二十轮", detail)
        self.assertIn("片段 1", detail)
        self.assertIn("训练 20 轮", detail)

    def test_moved_page_suspends_override(self) -> None:
        """正文不变而页码更新也要重核，不让旧修订静默附着到新页面。"""
        self.cli("matrix-auto")
        self.cli(self.confirm(self.cli(self.edit)))
        pending = self.confirm(self.cli(self.edit))
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE passages SET page=7 WHERE paper_id='p'")
        with self.assertRaisesRegex(ValueError, "预览"):
            self.cli(pending)
        grid = self.cli("matrix-auto")
        self.assertIn("重算 1 篇 5 格", grid)
        self.assertIn("—〔待复核〕", grid)
        self.assertNotIn("二十轮", grid)
        current = self.cli("matrix-cell p 训练轮数")
        self.assertIn("索引已变化", current)
        self.assertIn("第 7 页", current)
        self.assertNotIn("二十轮", current)

    def test_table_and_test_only(self) -> None:
        """表头与本文行是独立证据，不能把中间基线行算进摘录。"""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "UPDATE passages SET text=? WHERE paper_id='p'",
                (
                    "目标域标签仅用于测试。\n| Model | OA (%) | AA (%) |\n"
                    "| Baseline | 60 | 58 |\n| Our method | 83 | 72 |",
                ),
            )
        for _ in range(2):
            result = self.cli("matrix-cell p OA")
            self.assertIn("表头", result)
            self.assertIn("83%", result)
            self.assertIn("Our method", result)
            self.assertNotIn("Baseline", result)
        label = self.cli("matrix-cell p 目标域训练标签")
        self.assertIn("候选 · 否", label)
        self.assertIn("仅用于测试", label)
