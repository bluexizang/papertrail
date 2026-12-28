"""用纯合成计分向量验证匿名复算规则，不使用本机试题或推理服务。"""

from __future__ import annotations

import unittest
from typing import Any

from scripts.audit_memory_replay import compare, score, summarize


def synthetic() -> tuple[list[list[dict[str, Any]]], list[dict[str, Any]]]:
    """构造完全正确的四组回执，正负题均使用虚拟标识。"""
    fixture, groups = [], []
    for g in range(4):
        rows, cases = [], []
        for i in range(20):
            question = f"synthetic-{g}-{i}"
            targets = ["a", "b"] if i < 2 else ["a"] if i < 12 else []
            cases.append([question, targets])
            rows.append(
                {
                    "问题": question,
                    "目标": targets,
                    "候选": targets,
                    "命中": bool(targets),
                    "全中": True,
                    "误带": [],
                    "隔离异常": False,
                }
            )
        groups.append(rows)
        fixture.append({"cases": cases, "notes": dict.fromkeys("abcdefgh")})
    return groups, fixture


class MemoryReplayTests(unittest.TestCase):
    """检查原始条数、逐题对齐和成对转移。"""

    def test_limit_and_extras(self) -> None:
        """超限时集合相等也不能得分，纯误召回必须记录。"""
        self.assertTrue(score(["a", "b"], ["b", "a"])["完全"])
        row = score(["a"], ["a"] * 4)
        self.assertFalse(any(row[k] for k in ("命中", "全中", "完全")))
        self.assertEqual(score(["a"], ["b"])["误带"], ["b"])

    def test_pairs_and_deltas(self) -> None:
        """同一类四对分别构造正错、负错、双错、全对。"""
        groups, fixture = synthetic()
        original, old = summarize(groups, fixture)
        self.assertEqual(original["成对正确"], 16)
        for i in (0, 2):
            groups[i][0].update(候选=[], 命中=False, 全中=False)
        for i in (1, 2):
            groups[i][12].update(候选=["b"], 误带=["b"])
        updated, new = summarize(groups, fixture)
        self.assertEqual(updated["各对_通过_仅负错_仅正错_双错"][0], [1, 1, 1, 1])
        self.assertEqual(updated["成对正确"], 13)
        self.assertEqual(
            updated["各层_前四完全_后四误报"], [10, 12, 12, 12, 2, 0, 0, 0]
        )
        delta = compare(old, new)
        self.assertEqual(delta["成对正确"]["百分点"], -18.75)
        self.assertEqual(delta["负例误报"]["新增"], 2)
        self.assertEqual(delta["正例完全"]["消失"], 2)
        self.assertNotIn("synthetic-", str(updated))

    def test_mismatch_rejected(self) -> None:
        """顺序偏移、标志损坏和目标变更均须停止。"""
        for key, value in (("问题", "mismatch"), ("全中", False), ("目标", ["c"])):
            groups, fixture = synthetic()
            groups[0][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize(groups, fixture)
