"""合成分类诊断及失败路径，不读取用户实验数据。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from papertrail.experiment_confusion import _regions, confusion_report
from scripts.check_experiment_confusion import fixture


class ConfusionTests(unittest.TestCase):
    """检查离散指标、配对条件、位置恢复和文件边界。"""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.left = Path(temp.name) / "base one.json"
        self.right = Path(temp.name) / "new two.json"
        self.arg = f'"{self.left}" "{self.right}"'
        self.a, self.b = fixture()
        self.a["labels"] = self.a["labels"].copy()

    def report(self) -> str:
        for path, data in ((self.left, self.a), (self.right, self.b)):
            path.write_text(json.dumps(data), encoding="utf8")
        return confusion_report(self.arg)

    def remove_maps(self) -> None:
        for row in (self.a, self.b):
            del row["truth"], row["prediction"]

    def test_paired(self) -> None:
        report = self.report()
        for part in (
            "OA 81.8182% → 72.7273%",
            "AA 60.0000% → 80.0000%",
            "林 · 支持 5 · 退化",
            "真实 林 → 预测 水，0 → 2（+2）",
            "由对转错 3，由错转对 2",
            "行 1–2，列 1–2",
        ):
            self.assertIn(part, report)

    def test_reorder(self) -> None:
        self.b.update(
            labels=["农", "林", "水"], matrix=[[1, 0, 0], [1, 2, 2], [0, 0, 5]]
        )
        report = self.report()
        self.assertIn("对齐行与列", report)
        self.assertIn("真实 林 → 预测 水，0 → 2", report)
        self.assertIn("AA 60.0000% → 80.0000%", report)

    def test_conditions(self) -> None:
        self.remove_maps()
        for field, value in (
            ("dataset", "不同"),
            ("dataset_version", "v3"),
            ("seed", 4),
            ("split", "val"),
            ("labels", ["A", "B", "C"]),
            ("matrix", [[1, 2, 1], [0, 5, 1], [0, 0, 1]]),
        ):
            with self.subTest(field=field), patch.dict(self.b, {field: value}):
                result = self.report()
                self.assertIn("不可直接比较", result)
                self.assertNotIn("OA", result)

    def test_misaligned(self) -> None:
        for k in ("truth", "prediction"):
            grid = self.b[k]
            grid[0][0], grid[2][2] = grid[2][2], grid[0][0]
        self.assertIn("不可直接比较", self.report())

    def test_incomplete(self) -> None:
        del self.b["truth"], self.b["prediction"]
        result = self.report()
        self.assertIn("无法确认逐样本配对", result)
        self.assertNotIn("四连通区", result)
        del self.a["truth"]
        with self.assertRaises(ValueError):
            self.report()

    def test_invalid_grids(self) -> None:
        for pred in (
            [],
            [[{}]],
            [[1]],
            [[]] * 4097,
            [[None] * 4097],
            [["林"] * 4] * 3,
            [["未知"] * 4] * 3,
            [["水"] * 4] * 3,
        ):
            with patch.dict(self.b, prediction=pred), self.assertRaises(ValueError):
                self.report()
        self.b["prediction"][0][0] = "林"
        with self.assertRaisesRegex(ValueError, "重算"):
            self.report()

    def test_unsupported(self) -> None:
        self.remove_maps()
        for row in (self.a, self.b):
            row["matrix"] = [[0, 0, 0], [2, 1, 0], [0, 0, 3]]
        report = self.report()
        self.assertIn("AA 66.6667%", report)
        self.assertIn("支持 0，未定义", report)
        for row in (self.a, self.b):
            row["matrix"] = [[0] * 3] * 3
        self.assertIn("无有效真值样本", self.report())

    def test_input_fields(self) -> None:
        self.remove_maps()
        changes: list[tuple[str, Any]] = [
            ("extra", "private"),
            ("dataset_version", "unknown"),
            ("seed", True),
            ("seed", -1),
            ("dataset", "a\nb"),
            ("split", "\u202e"),
            ("labels", ["A", "a", "B"]),
            ("labels", ["林", "水", []]),
            ("labels", ["林"] * 65),
            ("matrix", [[1]]),
            ("matrix", [[1, 1, 1], None, []]),
        ]
        changes.extend(
            ("matrix", [[k, 0, 0], [0, 1, 0], [0, 0, 1]])
            for k in [
                False,
                -1,
                2**63,
                10**40,
                "1",
                1.0,
                None,
                float("nan"),
                float("inf"),
            ]
        )
        for field, value in changes:
            with (
                self.subTest(field=field, value=value),
                patch.dict(self.b, {field: value}),
                self.assertRaises(ValueError),
            ):
                self.report()

    def test_extreme(self) -> None:
        self.remove_maps()
        large = 2**63 - 1
        self.a["matrix"] = [[large, 0, 0], [0, 0, 0], [0, 0, 0]]
        self.b["matrix"] = [[large - 1, 1, 0], [0, 0, 0], [0, 0, 0]]
        self.assertIn("退化", self.report())
        self.assertIn("-1.084e-17", self.report())

    def test_bounded_local_input(self) -> None:
        self.report()
        for invalid in (
            b'{"seed":1,"seed":2}',
            b"[ " * 2000,
            b"\xff",
            b" " * ((8 << 20) + 1),
        ):
            self.right.write_bytes(invalid)
            with self.assertRaises(ValueError):
                confusion_report(self.arg)
        with patch("papertrail.experiment_confusion._read") as read:
            for arg in (
                r"\\server\folder\bad.json b.json",
                "//server/file.json b.json",
                r"C:\a.json:stream.json b.json",
                "https://bad/x.json b.json",
                "a.json b.json c.json",
                "*.json b.json",
                '"a.json b.json',
            ):
                with self.assertRaises(ValueError):
                    confusion_report(arg)
            read.assert_not_called()

    def test_regions(self) -> None:
        self.assertEqual(
            sorted(_regions({(1, 1), (2, 2), (3, 2)})),
            [(1, 1, 1, 1, 1), (2, 2, 2, 3, 2)],
        )
