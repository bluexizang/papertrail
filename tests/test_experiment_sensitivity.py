"""用可复算的四行对照测试改善方向反转。"""

import unittest
from dataclasses import replace
from decimal import Decimal

from papertrail.config import ROOT
from papertrail.experiment_compare import compare_runs
from papertrail.experiment_log import Run, read_log
from papertrail.experiment_sensitivity import sensitivity


class SensitivityTests(unittest.TestCase):
    """固定同一个种子，改变单个条件或人为移除记录。"""

    def setUp(self) -> None:
        """50 轮时 80 对 81，100 轮时 80 对 78。"""
        runs, _ = read_log(ROOT / "examples" / "paired_runs.csv")
        self.rows = [
            *runs[:2],
            replace(runs[0], epochs=100, line=4),
            replace(runs[1], epochs=100, value=Decimal(78), line=5),
        ]

    def report(
        self, rows: list[Run], axis: str = "轮数", direction: str = "max"
    ) -> str:
        """走实际配对路径，防止误纳重复记录。"""
        groups = compare_runs(rows, "base", "trial", "accuracy", direction)
        return "\n".join(sensitivity(groups, axis))

    def test_direction(self) -> None:
        """切换优化方向会翻转符号但不改变反转判据。"""
        self.assertIn("100 轮 改善 -2（行 4/5）", self.report(self.rows))
        self.assertIn("50 轮 改善 -1", self.report(self.rows, direction="min"))
        self.assertIn("无法判断", self.report(self.rows, "划分"))

    def test_split_and_drift(self) -> None:
        """跨划分同时发生代码变化时不可单独归因。"""
        rows = self.rows[:2] + [
            replace(r, epochs=50, split="test", commit="changed", config_hash="")
            for r in self.rows[2:]
        ]
        report = self.report(rows, "划分")
        self.assertIn("划分反转示例", report)
        self.assertIn("代码或配置也有变化", report)
        self.assertIn("版本信息不全", report)
        self.assertIn("无法判断", self.report(rows))

    def test_incomplete(self) -> None:
        """缺失、重复、不同种子或不同数据集不能构造反转。"""
        for rows in (
            self.rows[:-1],
            self.rows + [self.rows[-1]],
            self.rows[:2] + [replace(r, seed=2) for r in self.rows[2:]],
            self.rows[:2] + [replace(r, dataset="other") for r in self.rows[2:]],
        ):
            self.assertIn("无法判断", self.report(rows))

    def test_tie(self) -> None:
        """差值降至零不算严格反转。"""
        self.rows[-1] = replace(self.rows[-1], value=Decimal(80))
        self.assertIn("方向反转 0 组", self.report(self.rows))
