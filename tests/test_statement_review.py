"""用受控错值、条件和因果强度验证复核提示。"""

import unittest
from copy import deepcopy

from papertrail.answer_audit import render_audit
from papertrail.citations import Citation, Claim
from papertrail.responses import Response, render_response
from papertrail.statement_review import statement_warnings


class StatementTests(unittest.TestCase):
    """数值相同不能掩盖条件变化。"""

    def test_disjoint(self) -> None:
        """不拼接不同摘录中的条件和数值。"""
        quotes = ["validation set score was 81%", "test set score was 70%"]
        self.assertFalse(statement_warnings("验证集达到 81.0%。", quotes))
        issues = statement_warnings("测试集达到 81%。", quotes)
        self.assertIn("分属不同引文", issues[0])

    def test_condition_pairs(self) -> None:
        """中英文分别出现时也能比较域、划分与样本条件。"""
        issues = statement_warnings(
            "目标域测试集采取零样本协议。",
            ["Source-domain validation set with few-shot evaluation."],
        )
        self.assertEqual(len(issues), 3)
        self.assertFalse(
            statement_warnings(
                "源域验证集为小样本协议。",
                ["Source-domain validation set with few-shot evaluation."],
            )
        )

    def test_caution(self) -> None:
        """避免把明确保留意见的表述当作因果断言。"""
        quotes = ["Exposure was correlated with the effect."]
        self.assertTrue(statement_warnings("暴露导致了变化。", quotes))
        self.assertFalse(statement_warnings("不能断言暴露导致了变化。", quotes))
        self.assertFalse(statement_warnings("Exposure may cause changes.", quotes))

    def test_delivered_with_bad_number(self) -> None:
        """摘录确实存在时保留交付状态，同时分别报告可疑点与模型判断。"""
        quote = "验证集准确率与训练时间呈正相关，增幅为 2.4%。"
        evidence = {
            "p:1": {"paper_id": "p", "chunk_id": "p:1", "text": quote, "title": "样本"}
        }
        claim = Claim(
            text="更多训练导致测试集准确率提高 3.4 个百分点。",
            citations=[Citation(chunk_id="p:1", quote=quote)],
        )
        result = render_response(Response(facts=[claim]), evidence, ["p"])
        self.assertTrue(result["valid"])
        task = {
            "claim": "所有数据集均有效",
            "reviews": {"p:1": {"stance": "refutes", "reason": "范围不符"}},
        }
        state = {"result": result, "plan": {"t": task}}
        before = deepcopy(state)
        for key in ("", "F1"):
            report = render_audit(state, key)
            for hint in (
                "摘录匹配",
                "3.4 个百分点",
                "条件需核对",
                "因果措辞",
                "模型判断",
            ):
                self.assertIn(hint, report)
            self.assertIn("所有数据集均有效", report)
        self.assertEqual(state, before)
