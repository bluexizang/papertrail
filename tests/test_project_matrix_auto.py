"""仅用合成论文对照自动抽取的语境、缺失项和原文位置。"""

from __future__ import annotations

import unittest
from typing import Any

from papertrail.project_matrix_auto import extract_fields, field_kind


def _passage(text: str, key: str | int = "x:l001") -> dict[str, Any]:
    """构造单个合成来源，不访问项目数据库。"""
    return {
        "paper_id": "x",
        "chunk_id": key,
        "page": 3,
        "location": "第 3 页",
        "text": text,
        "title": "合成样例",
    }


def _cell(text: str, field: str) -> dict[str, Any]:
    """只向抽取器提供原文与字段名。"""
    return extract_fields([_passage(text)], [field])[field]


class AutoMatrixTests(unittest.TestCase):
    """检查单篇独立抽取，未知值绝不能从相邻字段补齐。"""

    def test_two_papers_without_recorded_findings(self) -> None:
        """原矩阵诊断的两个片段无需手写发现即可独立读取。"""
        fields = ["训练轮数", "目标标签"]
        a = extract_fields(
            [_passage("训练轮数为 120 epochs。\n目标标签使用 6 个样本。")], fields
        )
        b = extract_fields(
            [_passage("训练轮数为 75 epochs。\n优化器采用 Adam。")], fields
        )
        self.assertEqual(a[fields[0]]["value"], "120 epochs")
        self.assertEqual(a[fields[1]]["count"], 6)
        self.assertEqual(b[fields[0]]["value"], "75 epochs")
        self.assertEqual(b[fields[1]]["status"], "missing")
        self.assertEqual(b[fields[1]]["evidence"], [])

    def test_offsets_and_source_types(self) -> None:
        """完整句证据保留条件、原始空格和输入标识类型。"""
        text = "摘要。\r\n  随机划分，本文 OA 为 92.50%，AA 只有少量变化。"
        for key in ("0002", 3):
            record = extract_fields([_passage(text, key)], ["总体准确率"])["总体准确率"]
            self.assertEqual(record["value"], "92.50%")
            (source,) = record["evidence"]
            self.assertEqual(text[source["start"] : source["end"]], source["quote"])
            self.assertIn("随机划分", source["quote"])
            self.assertEqual(source["chunk_id"], key)
            self.assertEqual(source["page"], 3)
            self.assertEqual(source["location"], "第 3 页")

    def test_target_label_usage(self) -> None:
        """区分明确否定、测试专用、实际计数和未报告。"""
        for text, usage, count in (
            ("训练未使用任何目标域标签。", "unused", None),
            ("训练时使用了 0 个目标域标签。", "unused", 0),
            ("We did not use target-domain labels.", "unused", None),
            ("Target labels were used only for evaluation.", "test_only", None),
            ("目标域标签仅用于测试。", "test_only", None),
            ("使用 8 个源域标签和 3 个目标域标签训练。", "used", 3),
            ("We use 12 labeled target samples per class.", "used", 12),
            ("目标标签使用 18 个样本。", "used", 18),
            ("本方法使用目标域标签训练。", "used", None),
            ("目标域标签数量未报告。", "unknown", None),
            ("We use unlabeled target samples.", "unknown", None),
            ("是否使用目标域标签？", "unknown", None),
        ):
            with self.subTest(text=text):
                result = _cell(text, "是否使用目标域训练标签")
                self.assertEqual((result["usage"], result["count"]), (usage, count))
                self.assertEqual(
                    result["status"], "missing" if usage == "unknown" else "found"
                )
        cell = _cell("目标标签用于训练。", "目标标签数量")
        self.assertEqual((cell["status"], cell["usage"]), ("missing", "used"))
        self.assertIn("每类", _cell("每类使用 5 个目标域标签。", "目标标签")["value"])

    def test_conflicts_remain_visible(self) -> None:
        """更高分和重复来源均不得消解矛盾。"""
        for field, text in (
            ("训练轮数", "训练 80 轮。训练 80 轮。训练 90 轮。"),
            ("OA", "Split A: OA 81%. Split B: OA 88%."),
            ("划分", "使用随机划分；另用固定划分。"),
            ("目标标签", "目标标签未使用。采用 4 个目标域标签。"),
        ):
            with self.subTest(field=field):
                result = _cell(text, field)
                self.assertEqual(result["status"], "conflict")
                self.assertEqual(result["value"], "")
                self.assertGreaterEqual(len(result["evidence"]), 2)

    def test_split_and_accuracy_are_not_role_agnostic(self) -> None:
        """基线、验证集、训练集与测试集不可混用。"""
        text = (
            "For the baseline, OA was 95%. We use the official split. "
            "Validation OA was 83%. Test OA was 79%. Test AA was 72%."
        )
        self.assertEqual(_cell(text, "split")["value"], "official split")
        self.assertEqual(_cell(text, "测试集 OA")["value"], "79%")
        self.assertEqual(_cell(text, "validation OA")["value"], "83%")
        self.assertEqual(_cell(text, "训练集 OA")["status"], "missing")
        self.assertEqual(_cell(text, "AA")["value"], "72%")
        self.assertEqual(_cell(text, "OA")["status"], "conflict")
        self.assertEqual(_cell("OA 87%，AA 74%。", "准确率")["value"], "87%")
        self.assertEqual(_cell("准确率为 91%。", "OA")["status"], "missing")

    def test_stage_and_baseline(self) -> None:
        """预训练单独抽取，避免把基线或预训练轮数当成本文微调轮数。"""
        text = (
            "The baseline was trained for 25 epochs. "
            "We pretrained for 150 epochs and then fine-tuned for 17 epochs."
        )
        self.assertEqual(_cell(text, "pretraining epochs")["value"], "150 epochs")
        self.assertEqual(_cell(text, "微调轮数")["value"], "17 epochs")
        self.assertEqual(_cell("预训练 50 轮。", "训练轮数")["status"], "missing")
        self.assertEqual(
            _cell("基线训练 10 轮，本文训练 30 轮。", "训练轮数")["value"], "30 轮"
        )

    def test_false_positive_guards(self) -> None:
        """增量、范围、问题和其他字段不应伪造确定值。"""
        for text, field in (
            ("训练 20–40 轮。", "训练轮数"),
            ("Every 10 epochs we evaluate.", "epochs"),
            ("OA improved by 3 percentage points.", "OA"),
            ("准确率可能为 98%。", "准确率"),
            ("OA was not 89%.", "OA"),
            ("训练了 30 轮吗？", "训练轮数"),
            ("本方法取得 AA 90%。", "准确率"),
        ):
            with self.subTest(text=text):
                self.assertEqual(_cell(text, field)["status"], "missing")
        self.assertEqual(field_kind("准确率提升幅度"), "unsupported")
        self.assertEqual(_cell("训练 3 轮。", "参数量")["status"], "unsupported")

    def test_reject_cross_paper_mix(self) -> None:
        """拒绝在一行中拼接两篇不同论文的实验条件。"""
        with self.assertRaises(ValueError):
            extract_fields(
                [_passage("训练 7 轮"), dict(_passage("OA=70%"), paper_id="y")],
                ["训练轮数", "OA"],
            )
