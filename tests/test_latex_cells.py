"""仅用合成文本核对论文表格单行解析。"""

from __future__ import annotations

import unittest
from dataclasses import FrozenInstanceError
from decimal import Decimal

from papertrail.latex_cells import TableCell, parse_row


class LatexCellTests(unittest.TestCase):
    """验证物理行、列定位、格式、数值和拒绝边界。"""

    def test_escaped_name_and_nested_markup(self) -> None:
        """转义与嵌套样式均不得改变列号。"""
        row = (
            r"\textbf{A\_B \& C\%} & 7 & $\mathbf{78.01}\pm 2.57$\% "
            r"\\ % 留言 & 0"
        )
        self.assertEqual(
            parse_row(row, 3),
            TableCell("A_B & C%", Decimal("78.01"), Decimal("2.57"), True),
        )
        self.assertEqual(parse_row(row, 2).mean, Decimal(7))

    def test_plain_and_percent(self) -> None:
        """保留百分数原值，裸百分号起始注释。"""
        plain = parse_row("模型 & 1.2e-3 % 说明 & 4\r\n", 2)
        self.assertEqual(plain, TableCell("模型", Decimal("0.0012"), None, False))
        with self.assertRaises(FrozenInstanceError):
            setattr(plain, "mean", Decimal(2))
        row = r"A & \underline{\(−.50\% ± 0.01\%\)} \\ \hline"
        self.assertEqual(
            parse_row(row, 2), TableCell("A", Decimal("-.50"), Decimal(".01"), True)
        )

    def test_bad_column(self) -> None:
        """不接受首列、非法序号和已被注释的列。"""
        for column in (0, 1, -1, 3, 2.0, True):
            with self.subTest(column=column), self.assertRaises(ValueError):
                parse_row("A & 3 % & 5", column)

    def test_reject_unreliable_rows(self) -> None:
        """无法安全解释的命令、数值和跨行标记必须拒绝。"""
        for cell in (
            r"\input{file}",
            r"\multicolumn{2}{c}{10}",
            r"\textbf{1}\textbf{2}",
            r"\textbf{1 & 2}",
            r"\underline{90",
            r"1 \pm -0.2",
            r"\(2$",
            r"1 \\ B & 3",
            r"4 & \write18{echo}",
            "1\n& 2",
            "1\x00",
            "NaN",
            "1e101",
            "1e-101",
            "3" * 41,
            " " * 8192,
            "",
        ):
            with self.subTest(cell=cell), self.assertRaises(ValueError) as error:
                parse_row("SECRET & " + cell, 2)
            self.assertNotIn("SECRET", str(error.exception))
