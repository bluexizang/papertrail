"""对照合成句子验证数值复核，无外部模型、文件或网络依赖。"""

from __future__ import annotations

import unittest

from papertrail.number_review import unmatched_numbers


class NumberReviewTests(unittest.TestCase):
    """验证原文复现与需要人工复核的边界。"""

    def test_decimal_equivalence_across_quotes(self) -> None:
        """科学计数、千分位及不同减号按十进制值比较。"""
        sentence = "样本 1,234，变化 −0.0025，权重 .5，得分 +78.20％。"
        quotes = ["1234 and -2.50e−3", "5E-1, 78.2 %"]
        self.assertEqual(unmatched_numbers(sentence, quotes), [])

    def test_percent_and_points_are_distinct(self) -> None:
        """比例、百分数和百分点不能靠数值换算相互支持。"""
        self.assertEqual(
            unmatched_numbers("提高 2.4 个百分点、2.4%、0.024", ["2.40%"]),
            ["2.4 个百分点", "0.024"],
        )
        self.assertEqual(
            unmatched_numbers("提升 2.4%，共 2.4", ["2.4 percentage points"]),
            ["2.4%", "2.4"],
        )
        self.assertEqual(
            unmatched_numbers("提升 2.4个百分点，原值 70%", ["2.40 pp", "70 percent"]),
            [],
        )

    def test_original_text_and_order(self) -> None:
        """保持原始数值与单位，同一写法多次出现只报告一次。"""
        self.assertEqual(
            unmatched_numbers("−3.10%，1,024 和 −3.10%，再测 2E−3", []),
            ["−3.10%", "1,024", "2E−3"],
        )
        self.assertEqual(unmatched_numbers("没有数字", []), [])

    def test_identifiers_and_citations(self) -> None:
        """模型版本、维度名和文献编号不充当指标数值。"""
        self.assertEqual(
            unmatched_numbers(
                "ResNet-50、3D-CNN、v2.1 在文献 [7, 9–11] 中达 93%。", []
            ),
            ["93%"],
        )
        self.assertEqual(unmatched_numbers("使用 50 类", ["ResNet-50 [50]"]), ["50"])

    def test_sign_and_exact_precision(self) -> None:
        """正负号、尾数差异及较长整数不因浮点精度而误合并。"""
        self.assertEqual(
            unmatched_numbers(
                "-1、0.1、9007199254740993", ["1、0.11、9007199254740992"]
            ),
            ["-1", "0.1", "9007199254740993"],
        )
