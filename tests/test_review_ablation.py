"""用合成材料检查等长度比较、预留排序与反证角色的副作用。"""

from __future__ import annotations

import unittest

from scripts.check_review_ablation import (
    MODES,
    SinglePaper,
    equal_prefix,
    one,
    synthetic,
)


class ReviewAblationTests(unittest.IsolatedAsyncioTestCase):
    """不需要外部数据和生成模型。"""

    def test_equal_prefix_keeps_order_and_zeros(self) -> None:
        """先截断再去重，零长度题保留在配对分母。"""
        rows = [
            {
                "gold": 2,
                "team": {"verified": ["x", "x", "y"], "gold_cited": ["x", "y"]},
                "A": {"verified": ["y", "z"], "gold_cited": ["y"]},
            },
            {
                "gold": 1,
                "team": {"verified": ["x"], "gold_cited": ["x"]},
                "A": {"verified": [], "gold_cited": []},
            },
        ]
        result = equal_prefix(rows, ["team", "A"])
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["zero_questions"], 1)
        self.assertEqual(result["team"]["hits"], 1)
        self.assertEqual(result["A"]["same"], 2)
        self.assertEqual(result["A"]["added"], 1)
        self.assertEqual(result["A"]["dropped"], 1)
        self.assertEqual(result["team"]["all"], 0)

    async def test_role_reservation_keeps_original_index(self) -> None:
        """预留只在单个问题生效，不能污染后续角色或问题。"""
        source = SinglePaper(
            "p", {str(i): f"Cobalt precision trial {i}." for i in range(10)}
        )
        q = "Does Cobalt improve precision?"
        first = source.ranker.rank(q, 3)
        for arm in ("A", "B", "C"):
            state, _, neutral = await one(source, q, arm)
            keys = [i["chunk_id"] for r in state["receipts"] for i in r["items"]]
            self.assertEqual(keys[:3], first)
            self.assertEqual(len(keys), len(set(keys)))
            self.assertGreater(len(keys), 3)
            self.assertEqual(source.ranker.rank(q, 3), first)
            self.assertLessEqual(state["usage"]["calls"], 4)
            self.assertLessEqual(state["usage"]["decisions"], 6)
            self.assertLessEqual(state["usage"]["chars"], 12000)
            self.assertEqual(bool(neutral), arm == "C")
            if neutral:
                self.assertEqual(
                    neutral, {i["chunk_id"] for i in state["done"]["counter"]}
                )

    async def test_synthetic_conflict_and_topic_mismatch(self) -> None:
        """保留反证缺位和通用词误匹配两个负例。"""
        results = await synthetic()
        for arm in MODES:
            self.assertEqual(set(results["conflict"][arm]["ids"]), {"a", "b"})
            self.assertEqual(results["generic"][arm]["ids"], ["a"])
            self.assertEqual(
                results["conflict"][arm]["counter"],
                ["b"] if arm in ("single", "team") else [],
            )
            self.assertEqual(
                results["unrelated"][arm]["ids"], [] if arm in ("B", "C") else ["a"]
            )

    async def test_simple_question_keeps_one_role(self) -> None:
        """事实类简单问题不引入反证角色。"""
        source = SinglePaper("p", {"a": "Cobalt trained for ten epochs."})
        for arm in MODES:
            state, _, neutral = await one(source, "How many epochs?", arm)
            self.assertEqual(state["roles"], ["reader"])
            self.assertEqual(state["usage"]["calls"], 1)
            self.assertFalse(neutral)
