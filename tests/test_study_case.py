"""核验教学案例的计算口径、传播范围和公开边界。"""

import json
import unittest
from typing import Any

from scripts.check_study_case import OUTPUT, run_case


class StudyCaseTests(unittest.TestCase):
    """复跑隔离命令链，避免依赖个人项目。"""

    report: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        """共用一次完整复演的摘要。"""
        cls.report = run_case()

    def test_budget_and_pairs(self) -> None:
        """区分最初两个单侧缺项和脚本追加后的三个种子。"""
        before = self.report["initial"]
        self.assertEqual((before["raw_gain"], before["pairs"]), (2, 0))
        self.assertEqual(
            self.report["plan"],
            {"budget_epochs": 50, "possible": 2, "selected": 1, "deferred": 1},
        )
        pairs = self.report["paired"]
        self.assertEqual(
            list(zip(pairs["seeds"], pairs["base"], pairs["trial"], strict=True)),
            [(7, 80, 81), (8, 79, 79), (9, 81, 80)],
        )
        self.assertEqual(
            (pairs["mean"], pairs["sample_sd"], pairs["excluded_100"]), (0, 1, 1)
        )

    def test_preview_and_confirmation(self) -> None:
        """旧来源只停用一条，传递依赖与独立判断分开检查。"""
        self.assertEqual(
            self.report["judgment"], {"sources": 6, "total": 3, "pending": 0}
        )
        after = self.report["correction"]
        self.assertEqual((after["pending_preview"], after["pending"]), (0, 2))
        self.assertFalse(after["control_pending"])
        self.assertEqual((after["active"], after["inactive"]), (5, 1))
        self.assertEqual((after["seed"], after["old"], after["new"]), (9, 80, 83))
        self.assertEqual((after["gains"], after["mean"]), ([1, 0, 2], 1))

    def test_public_snapshot(self) -> None:
        """复演与公开快照一致，不含路径、随机编号或命令回执。"""
        text = OUTPUT.read_text(encoding="utf-8")
        self.assertEqual(self.report, json.loads(text))
        self.assertEqual(len(self.report["steps"]), 6)
        self.assertNotRegex(text, r"\\|/project |[a-f0-9]{12}|\.csv|\.sqlite3|/tmp/")
