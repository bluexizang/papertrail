"""限定列、划分和目标标签用途的合成反例，完全离线。"""

from __future__ import annotations

import sqlite3
import unittest
from contextlib import closing
from typing import Any

from papertrail.project_matrix_auto import extract_fields
from tests import test_project_matrix_workspace as workspace


def _fields(text: str, *columns: str) -> dict[str, dict[str, Any]]:
    """构造有明确来源的单篇文本。"""
    return extract_fields(
        [dict(paper_id="p", chunk_id="c", page=3, text=text)], list(columns)
    )


class ConditionTests(unittest.TestCase):
    """限制跨数据集、分区和用途的证据串用。"""

    def test_mixed_chinese(self) -> None:
        text = (
            "数据集甲测试集 OA 为 81%，数据集乙测试集 OA 为 91%。\n"
            "数据集甲验证集 OA 为 65%。\n数据集乙：测试集 OA 为 92%。\n"
            "测试集 OA 为 99%。"
        )
        a, b, c = "数据集甲测试集 OA", "数据集乙测试集 OA", "数据集甲验证集 OA"
        rows = _fields(text, a, b, c)
        self.assertEqual(rows[a]["value"], "81%")
        self.assertEqual(rows[b]["status"], "conflict")
        self.assertEqual({e["value"] for e in rows[b]["evidence"]}, {"91%", "92%"})
        self.assertEqual(rows[c]["value"], "65%")
        for row in rows.values():
            for hit in row["evidence"]:
                self.assertEqual(text[hit["start"] : hit["end"]], hit["quote"])

    def test_no_guess(self) -> None:
        col = "Dataset B test OA"
        for text in (
            "On Dataset A, test OA was 81%.",
            "Test OA was 82%.",
            "Dataset B.\nTest OA was 82%.",
            "On Dataset A and B test OA was 82%.",
            "Dataset B: Validation OA is 83%.",
            "On Dataset B, baseline test OA was 82%.",
        ):
            with self.subTest(text=text):
                self.assertEqual(_fields(text, col)[col]["status"], "missing")
        unsupported = [
            "Method Elvis test OA",
            "Dataset B Foo OA",
            "未知方法 OA",
            "数据集甲方法丙 OA",
            "Random split test OA",
            "模型甲训练轮数",
            "A split",
        ]
        for row in _fields(
            "Test OA was 91%. 训练 15 轮。随机划分。", *unsupported
        ).values():
            self.assertEqual(row["status"], "unsupported")

    def test_multiple_datasets(self) -> None:
        text = "On Dataset A, test OA was 81%. On Dataset B, test OA was 92%."
        a, b = "Dataset A test OA", "Dataset B test OA"
        rows = _fields(text, a, b, "OA")
        self.assertEqual((rows[a]["value"], rows[b]["value"]), ("81%", "92%"))
        self.assertEqual(rows["OA"]["status"], "conflict")
        text = "数据集甲，测试集 OA 为 81%，乙测试集 OA 为 92%。"
        col = "数据集甲测试集 OA"
        self.assertEqual(_fields(text, col)[col]["value"], "81%")

    def test_table(self) -> None:
        text = (
            "| Method | Dataset | Test OA (%) | Validation OA (%) |\n"
            "| Ours | A | 81 | 92 |\n| Baseline | B | 93 | 96 |\n"
            "| Ours | B | 75 | 83 |\n| Ours | C | 88 | 87 |"
        )
        for column, expected in (
            ("Dataset A test OA", "81%"),
            ("Dataset B test OA", "75%"),
            ("Dataset B validation OA", "83%"),
        ):
            row = _fields(text, column)[column]
            self.assertEqual(row["value"], expected)
            header, source = row["evidence"]
            self.assertIn("Test OA", header["quote"])
            self.assertIn("Ours", source["quote"])
            self.assertEqual(text[source["start"] : source["end"]], source["quote"])

    def test_numbered_splits(self) -> None:
        for text in (
            "random split 1",
            "random split 2",
            "随机划分 1",
            "随机划分2",
            "随机划分编号3",
            "random split 80:20",
            "官方划分 7:2:1",
        ):
            with self.subTest(text=text):
                self.assertEqual(_fields(text, "split")["split"]["value"], text)
        self.assertEqual(
            _fields("随机划分 1。随机划分 2。", "split")["split"]["status"], "conflict"
        )
        self.assertEqual(
            _fields("数据划分：随机划分 1。", "split")["split"]["value"], "随机划分 1"
        )

    def test_label_use(self) -> None:
        field = "目标域训练标签"
        for text, usage, value in (
            ("We use target labels only for validation.", "validation", "仅用于验证"),
            ("目标域标签仅用于验证。", "validation", "仅用于验证"),
            ("只使用了 3 个目标域标签进行验证。", "validation", "训练用途未知"),
            ("使用目标域标签进行训练并用于验证。", "unknown", ""),
            ("目标域标签仅用于模型选择。", "selection", "仅用于模型选择"),
            (
                "Target labels are used for model selection.",
                "selection",
                "训练用途未知",
            ),
            (
                "We use target labels only for hyperparameter tuning.",
                "selection",
                "仅用于模型选择",
            ),
            ("目标域标签用于训练。", "used", "已使用"),
            ("目标域标签仅用于测试。", "test_only", "否"),
            ("We use target labels only for validation and testing.", "unknown", ""),
        ):
            with self.subTest(text=text):
                row = _fields(text, field)[field]
                self.assertEqual(row["usage"], usage)
                self.assertIn(value, row["value"])
        mixed = "目标域标签仅用于测试。\n目标域标签仅用于验证。"
        self.assertEqual(_fields(mixed, field)[field]["status"], "conflict")


class EditAliasTests(unittest.TestCase):
    """使用实际项目命令、历史表和重新打开的本机索引。"""

    def setUp(self) -> None:
        self.db = workspace.MatrixWorkspaceTests()
        self.db.setUp()
        self.addCleanup(self.db.doCleanups)
        with closing(sqlite3.connect(self.db.path)) as db, db:
            db.executemany(
                "UPDATE passages SET text=? WHERE paper_id=?",
                [
                    (
                        "On Dataset A, we used random split 1. Test OA was 81%. "
                        "We use target labels only for validation.",
                        "p",
                    ),
                    (
                        "On Dataset B, we used random split 2. Test OA was 92%. "
                        "We use target labels only for testing.",
                        "q",
                    ),
                    (
                        "Test OA was 95%. Target labels are used for model selection.",
                        "r",
                    ),
                ],
            )
        self.cli = self.db.cli
        self.edit = 'matrix-edit p 数据划分 1 "random split 1" "Fold1" "复核划分"'

    def test_actual_filter(self) -> None:
        report = self.cli('matrix-auto "Dataset B test OA" 目标域训练标签 数据划分')
        self.assertIn("仅用于验证", report)
        self.assertIn("用于模型选择", report)
        self.assertEqual(report.count("—〔未提取〕"), 4)
        for name in ("random split 1", "random split 2"):
            self.assertIn("划分组 · " + name, report)
        self.cli(self.db.confirm(self.cli(self.edit)))
        for fields in ("OA", "OA split", "数据划分 OA", "划分 OA split"):
            report = self.cli("matrix-auto --split Fold1 " + fields)
            self.assertIn("样例甲", report)
            self.assertNotIn("样例乙", report)
        self.assertIn("Fold1", self.cli("matrix-cell p split"))
        self.assertNotIn("Fold1", self.cli("matrix-cell p split", "other"))
        self.assertNotIn("样例甲", self.cli('matrix-auto --split "random split 1" OA'))

    def test_concurrent_alias(self) -> None:
        first = self.db.confirm(self.cli(self.edit))
        second = self.db.confirm(
            self.cli(self.edit.replace("数据划分", "split"), "two")
        )
        self.cli(second, "two")
        with self.assertRaisesRegex(ValueError, "预览"):
            self.cli(first)
        self.cli(self.db.confirm(self.cli("matrix-reset p 数据划分 核对")))
        self.assertIn("人工 v2 · 恢复自动", self.cli("matrix-cell p split"))
        self.assertIn("样例甲", self.cli('matrix-auto --split "random split 1" OA'))

    def test_legacy_conflicting_values(self) -> None:
        self.cli(self.db.confirm(self.cli(self.edit)))
        with self.db.store._transaction(write=True) as db:
            db.execute(
                "INSERT INTO matrix_edits "
                "SELECT project_id,paper_id,'split',version,thread_id,source_hash,"
                "'Fold2',reason,citation,created_at FROM matrix_edits"
            )
        detail = self.cli("matrix-cell p 划分")
        for term in ("同义列冲突", "Fold1", "Fold2", "〔数据划分〕", "〔split〕"):
            self.assertIn(term, detail)
        for value in ("Fold1", "Fold2"):
            self.assertNotIn("样例甲", self.cli("matrix-auto --split " + value))
        with self.assertRaisesRegex(ValueError, "多个旧"):
            self.cli(self.edit)
        self.cli(self.db.confirm(self.cli("matrix-reset p split 撤销旧值")))
        self.assertIn("样例甲", self.cli("matrix-auto --split Fold1"))
        self.assertIn("Fold2", self.cli("matrix-cell p 数据划分"))
