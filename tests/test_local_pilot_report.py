"""使用合成记录和已发布的脱敏汇总复核统计，不需要本机推理目录。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts import report_local_pilot as pilot


class LocalPilotReportTests(unittest.TestCase):
    """不访问生成服务、题库或研究者的用户数据。"""

    def test_compact_excludes_raw_content(self) -> None:
        rows = {
            str(i): dict(
                valid=True,
                input_tokens=30,
                output_tokens=14,
                elapsed_ms=t,
                done_reason="stop",
                question="PRIVATE",
                content="PRIVATE",
                path="PRIVATE",
            )
            for i, t in enumerate([90000, 200, 400])
        }
        result = pilot.compact(rows, ("valid",))
        self.assertNotIn("PRIVATE", str(result))
        self.assertEqual(result["first_ms"], 90000)
        self.assertEqual(result["median_ms"], 400)
        rows["1"]["status"] = "missing"
        with self.assertRaises(ValueError):
            pilot.compact(rows, ("valid",))

    def test_paired_gains_lost(self) -> None:
        before = {"1": {"em": True}, "2": {"em": False}}
        after = {"2": {"em": True}, "1": {"em": False}}
        self.assertEqual(
            pilot.paired(before, after, "em"), {"gain": ["2"], "loss": ["1"], "ties": 0}
        )
        with self.assertRaises(ValueError):
            pilot.paired(before, {"1": after["1"]}, "em")

    def test_empty_directory_cannot_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                pilot._receipts(Path(tmp), ("product",), 12)

    def test_published_counts(self) -> None:
        """从脱敏逐题标记复算每个分母、分子与原协议扩量决定。"""
        data = json.loads(pilot.REPORT.read_text("utf8"))
        for name, n, arms in [("paper", 16, 4), ("memory", 12, 3), ("posthoc", 12, 3)]:
            self.assertEqual(len(data[name]["arms"]), arms)
            for row in data[name]["arms"].values():
                items = list(row["items"].values())
                self.assertEqual(len(items), n)
                self.assertEqual(row["n"], n)
                for key, total in row["counts"].items():
                    self.assertEqual(total, sum(key in v["flags"] for v in items))
                if name == "paper":
                    self.assertAlmostEqual(
                        row["mean_f1"], sum(v["f1"] for v in items) / n
                    )
                else:
                    for task, scores in row["tasks"].items():
                        for key in ("valid", "exact", "old_answer"):
                            self.assertEqual(
                                scores[key],
                                sum(
                                    key in row["items"][prefix + task]["flags"]
                                    for prefix in ("A-", "B-")
                                ),
                            )
        self.assertEqual(
            pilot.decisions(data["paper"], data["memory"]), data["decision"]
        )
        self.assertFalse(data["decision"]["expand_memory"])
        self.assertFalse(data["decision"]["expand_paper"])
        with self.assertRaises(ValueError):
            pilot.decisions(data["paper"], data["posthoc"])
