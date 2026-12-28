"""核对补充评测的候选库范围与六组配对，不触发模型调用。"""

from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from papertrail.config import ROOT
from scripts.evaluate_supplement import GROUPS, mda_jobs


class SupplementProtocolTests(unittest.TestCase):
    """同题所有组接收完全一致的论文集合。"""

    def test_six_groups_share_the_pool_and_all_support_papers(self) -> None:
        """题目按固定种子包含完整支持论文与干扰论文。"""
        sample = {"mdaqa": [
            {"id": 7, "support": ["p2", "p4"]},
            {"id": 11, "support": ["p1", "p3", "p9"]},
        ]}
        mapping = {f"p{i}": f"local-{i}" for i in range(15)}
        with tempfile.TemporaryDirectory(dir=ROOT / "outputs") as temp:
            out = Path(temp)
            jobs = mda_jobs(out, sample, mapping)
            self.assertEqual(len(jobs), 12)
            self.assertEqual(Counter(j["group"] for j in jobs), {g: 2 for g in GROUPS})
            for case in sample["mdaqa"]:
                group_jobs = [j for j in jobs if j["id"] == case["id"]]
                self.assertEqual(len({tuple(j["pool"]) for j in group_jobs}), 1)
                self.assertEqual(len(group_jobs[0]["pool"]), 10)
                self.assertTrue(set(case["support"]).issubset(group_jobs[0]["pool"]))
            self.assertEqual(jobs, json.loads((out / "generation_plan.json").read_text("utf-8")))
            self.assertEqual(jobs, mda_jobs(out, sample, mapping))

    def test_missing_support_paper_cannot_silently_enter_evaluation(self) -> None:
        """缺原文时显式失败，不把标题或摘要冒充全文。"""
        with tempfile.TemporaryDirectory(dir=ROOT / "outputs") as temp:
            with self.assertRaises(ValueError):
                mda_jobs(Path(temp), {"mdaqa": [{"id": 7, "support": ["missing"]}]}, {})
