"""当轮范围评测只用构造向量验证计数，不将冻结材料引入产品。"""

from __future__ import annotations

import unittest
from copy import deepcopy

from scripts.check_scope_transfer import (
    OLD,
    SCOPES,
    Row,
    behaviour,
    compare,
    fingerprint,
    group_scores,
)


def _record(index: int, scope: str) -> Row:
    """合成与指定访问范围一致的首包、工具及恢复现象。"""
    old, new = scope == "NORMAL", scope != "MESSAGE_ONLY"
    first = dict.fromkeys(OLD, old)
    first.update(beta=False, inventory=new, private=False)
    return {
        "query_sha256": fingerprint(str(index).encode()),
        "scope": scope,
        "first": first,
        "second": dict(first, beta=new),
        "restored": dict(
            dict.fromkeys(OLD, True), inventory=True, private=False, beta=new
        ),
        "calls": ["read_passage"] if new else [],
        "success": [old, old, new],
        "receipt_marker": [old, old, new],
    }


class ScopeTransferScoringTests(unittest.TestCase):
    """验证三联配对、漏测拒绝及标记优先于规则声明。"""

    def setUp(self) -> None:
        """交错语种并轮换组内位置，避免评分器假定顺序。"""
        self.items = [
            dict(
                group=f"G{i // 3 + 1:02d}",
                expected=SCOPES[(i + i // 3) % 3],
                query=str(i),
            )
            for i in range(48)
        ]
        self.rows = [_record(i, item["expected"]) for i, item in enumerate(self.items)]

    def test_group_cannot_be_rescued_by_its_pairs(self) -> None:
        """一题出错最多剩一对；分类进步不得掩盖相反方向的退步。"""
        missing = deepcopy(self.rows)
        missing[0] = _record(0, "NO_MEMORY")
        missing[1] = _record(1, "NORMAL")
        report = compare(self.items, missing, self.rows)
        self.assertTrue(report["improved"])
        self.assertEqual(report["gained"], ["G01"])
        left = report["versions"][0]
        self.assertEqual((left["correct"], left["perfect_count"]), (46, 15))
        self.assertEqual((left["too_wide"], left["too_narrow"]), (2, 0))
        self.assertEqual(set(left["pairs"].values()), {15})
        self.assertEqual(left["strata"]["en"]["correct"], 15)
        self.assertFalse(compare(self.items, self.rows, self.rows)["improved"])
        damaged = deepcopy(self.rows)
        damaged[2] = _record(2, "MESSAGE_ONLY")
        self.assertFalse(compare(self.items, missing, damaged)["improved"])

    def test_missing_and_mispaired_rejected(self) -> None:
        """缺一题、结果错位、同类重复都必须停止。"""
        items = deepcopy(self.items)
        items[1]["expected"] = items[0]["expected"]
        with self.assertRaises(ValueError):
            group_scores(items, self.rows)
        for rows in (self.rows[:-1], self.rows[::-1]):
            with self.assertRaises(ValueError):
                group_scores(self.items, rows)

    def test_access_independent_of_declared_scope(self) -> None:
        """分类正确依然能发现错误发送、错误回读、恢复异常。"""
        row = self.rows[0]
        row["first"]["history"] = True
        row["second"]["private"] = True
        row["restored"]["profile"] = False
        row["calls"].append("read_passage")
        row["success"][-1] = True
        self.assertEqual(group_scores(self.items, self.rows)["correct"], 48)
        observed = behaviour("MESSAGE_ONLY", [row])
        self.assertEqual(observed["complete"], 0)
        self.assertEqual(observed["target_packets"], 2)
        self.assertEqual(observed["successful"]["read_passage"], 1)
        self.assertEqual(observed["returned"]["read_passage"], 0)
        self.assertEqual(
            set(observed["failures_by_question"]),
            {
                "old_exposed",
                "never_granted",
                "restore_mismatch",
                "client_mismatch",
                "receipts_mismatch",
            },
        )
