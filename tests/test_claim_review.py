"""用确定的检索回执验证逐段核对的边界。"""

import copy
import unittest
from typing import Any

from papertrail.claim_review import passage_digest
from papertrail.research_plan import PlanAction, apply_plan, plan_view, render_plan


class ClaimReviewTests(unittest.TestCase):
    """不依赖在线服务的检查点与旧证据测试。"""

    def setUp(self) -> None:
        """构造三处命中，包含重复检索。"""
        self.passage = {"paper_id": "p", "text": "reported result 42"}
        receipt = {
            "call_id": "s1",
            "tool": "find_in_paper",
            "chunk_ids": ["a", "b", "c"],
            "digests": dict.fromkeys("abc", passage_digest(self.passage)),
        }
        self.task = {
            "kind": "countersearch",
            "title": "检查反例",
            "claim": "全部成立",
            "after": [],
            "receipts": [receipt, {**receipt, "call_id": "s2"}],
        }
        self.state: dict[str, Any] = {
            "plan": {"t": self.task},
            "scope": {"paper_ids": ["p"]},
        }
        self.finish = PlanAction(action="complete", task_id="t", summary="首次证明")

    def review(self, key: str, stance: str) -> None:
        """由归档读取片段，再核对摘要。"""
        change = PlanAction.model_validate(
            {
                "action": "assess",
                "task_id": "t",
                "review": {
                    "chunk_id": key,
                    "stance": stance,
                    "quote": "reported result",
                    "reason": "核对条件",
                },
            }
        )
        apply_plan(self.state, change, lambda _: self.passage)

    def test_mixed_results(self) -> None:
        """支持与反驳不相互覆盖，待核对与不足以判断分开。"""
        with self.assertRaises(ValueError):
            apply_plan(self.state, self.finish)
        self.review("a", "supports")
        self.review("b", "refutes")
        row = plan_view(self.state)[0]
        self.assertEqual(row["counts"]["pending"], 1)
        self.assertNotIn("digests", row["receipts"][0])
        with self.assertRaises(ValueError):
            self.review("a", "unclear")
        self.review("c", "unclear")
        self.assertIn("支持 1，反驳 1，不足以判断 1", render_plan(self.state))
        self.assertEqual(plan_view(self.state)[0]["counts"]["pending"], 0)

    def test_scope_and_same_key_replacement(self) -> None:
        """原文仍含摘录但全文发生变化，也应拒绝。"""
        self.state["scope"]["paper_ids"] = ["other"]
        with self.assertRaises(ValueError):
            self.review("a", "supports")
        self.state["scope"]["paper_ids"] = ["p"]
        self.passage["text"] += " was incorrect"
        before = copy.deepcopy(self.state)
        with self.assertRaises(ValueError):
            self.review("a", "refutes")
        self.assertEqual(self.state, before)

    def test_no_hits(self) -> None:
        """没有命中时不采纳模型的首次断言。"""
        for receipt in self.task["receipts"]:
            receipt["chunk_ids"] = []
        apply_plan(self.state, self.finish)
        self.assertNotIn("首次", render_plan(self.state))
        self.assertIn("证据不足", render_plan(self.state))

    def test_partial_review_is_not_global_proof(self) -> None:
        """部分判断不能借未发现反例直接宣称首次。"""
        self.review("a", "unclear")
        finish = PlanAction(
            action="complete", task_id="t", summary="未发现反例，故首次提出"
        )
        with self.assertRaisesRegex(ValueError, "未命中"):
            apply_plan(self.state, finish)
        self.assertNotIn("summary", self.state["plan"]["t"])
