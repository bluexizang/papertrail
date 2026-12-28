"""合成候选、缺模型、计分和不可覆盖边界，不访问真实手记。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import check_memory_selection as evaluation


class SelectionEvaluationTests(unittest.TestCase):
    """核对候选上限与实际选择、确认之间的界线。"""

    def test_coverage_is_not_exactness(self) -> None:
        """第六位有另一目标时，用户有机会选齐，列表依然包含无关项。"""
        items = ["a", "x", "y", "z", "w", "b"]
        first = evaluation.score(["a", "b"], items[:3])
        all_items = evaluation.score(["a", "b"], items)
        self.assertEqual(
            (first["可选齐"], first["漏目标条"], first["无关条"]), (0, 1, 2)
        )
        self.assertEqual(
            (all_items["可选齐"], all_items["集合全对"], all_items["无关条"]), (1, 0, 4)
        )
        self.assertEqual(evaluation.score(["a", "b"], ["b", "a"])["集合全对"], 1)
        self.assertEqual(evaluation.score(items[:4], items[:4])["可选齐"], 0)
        self.assertEqual(evaluation.score(["a"], [])["完全未命中"], 1)

    def test_corrupt_results(self) -> None:
        """拒绝空目标、重复记录和超过六条的回执。"""
        for targets, found in (([], []), (["a"], ["x", "x"]), (["a"], list("abcdefg"))):
            with self.subTest(n=len(found)), self.assertRaises(ValueError):
                evaluation.score(targets, found)
        with self.assertRaises(ValueError):
            evaluation.read_suite("future")

    def test_missing_model(self) -> None:
        """真实缺失时，词面路径可用，强制语义路径必须停止。"""
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(
                evaluation.project_semantic, "_DIRECTORY", Path(temp) / "absent"
            ),
        ):
            self.assertIsNone(evaluation.Probe(False)("合成", ["记录"]))
            with self.assertRaises(RuntimeError):
                evaluation.Probe(True)("合成", ["记录"])

    def test_downgrade_after_warmup(self) -> None:
        """预热成功不能掩盖后续降级、坏值或词面组误加载。"""
        with patch.object(
            evaluation.project_semantic,
            "semantic_scores",
            side_effect=[[0.71], None, [float("nan")], [], [0.71]],
        ):
            probe = evaluation.Probe(True)
            self.assertEqual(probe("预热", ["记录"]), [0.71])
            for _ in range(3):
                with self.assertRaises(RuntimeError):
                    probe("问题", ["记录"])
            with self.assertRaises(RuntimeError):
                evaluation.Probe(False)("问题", ["记录"])

    def test_reopened_store_and_negative_routing(self) -> None:
        """真实新库和新会话，负例只执行自动查询，匿名结果不含原文。"""
        text = "SYNTHETIC_MARKER 方案，首次调试后改用步行。"
        query = "上次为什么改用步行？"
        data = [
            {
                "notes": {"internal_label": ["decision", text]},
                "cases": [[query, ["internal_label"]], ["只用本条消息作答。", []]],
            }
        ]
        probe = evaluation.Probe(False)
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(
                evaluation.project_semantic, "_DIRECTORY", Path(temp) / "absent"
            ),
            patch.object(evaluation.project_recall, "semantic_scores", probe),
            patch.object(evaluation, "timed", wraps=evaluation.timed) as observe,
        ):
            report = evaluation.run_suite("v4", data, Path(temp), probe)
        self.assertEqual(report["核对"]["负例"], 1)
        self.assertEqual(report["核对"]["自动误报"], 0)
        self.assertEqual(
            [c.args[2] for c in observe.call_args_list if c.args[3] != query], ["自动"]
        )
        self.assertEqual(report["正例统计"]["挑选全部"]["正例"], 1)
        self.assertEqual(report["正例耗时"]["挑选"]["每轮语义成功"], 0)
        for value in (text, query, "internal_label"):
            self.assertNotIn(value, json.dumps(report, ensure_ascii=False))

    def test_exclusive_output(self) -> None:
        """同名文件二次写入须失败且原内容完全不变。"""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "report.json"
            evaluation.save(path, {"count": 5})
            old = path.read_bytes()
            with self.assertRaises(FileExistsError):
                evaluation.save(path, {"count": 6})
            self.assertEqual(old, path.read_bytes())
