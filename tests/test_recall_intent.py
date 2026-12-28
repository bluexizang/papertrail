"""控制语义分数，验证省略项目名的追问与无历史任务的分界。"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from papertrail.project_recall import rank_notes
from papertrail.request_scope import InputScope, input_scope


class RecallIntentTests(unittest.TestCase):
    """原记录只在本地排序，自动模式下先判定本次任务。"""

    def setUp(self) -> None:
        """给两个不同对象安排相邻候选。"""
        self.notes = [
            {"kind": "progress", "text": "甲仓的货架全部更新，仍需补拍编号。"},
            {"kind": "decision", "text": "乙库采取单件复核，暂缓整箱交付。"},
        ]

    def test_elliptical_question(self) -> None:
        """仅有近义改写时也可补查，语义不可用则不猜测。"""
        query = "还欠什么现场资料？"
        with patch("papertrail.project_recall.semantic_scores") as score:
            score.side_effect = [[0.61, 0.45], None, [0.6, 0.59]]
            self.assertEqual(
                rank_notes(self.notes, query, automatic=True), self.notes[:1]
            )
            self.assertEqual(rank_notes(self.notes, query, automatic=True), [])
            self.assertEqual(rank_notes(self.notes, query, automatic=True), [])

    def test_two_conditions(self) -> None:
        """比较两种状态时，每条记录要贡献独立的词面线索。"""
        query = "甲仓跟乙库目前的安排有什么不同？"
        with patch(
            "papertrail.project_recall.semantic_scores", return_value=[0.65, 0.62]
        ):
            self.assertCountEqual(
                rank_notes(self.notes, query, automatic=True), self.notes
            )

    def test_unrelated_tasks_do_not_read_candidates(self) -> None:
        """只要求改字、解释缩写、查第三方档案时先退出。"""
        with patch("papertrail.project_recall.semantic_scores") as score:
            for query in (
                "只按这行文字断句：甲仓的货架。",
                "给乙库采取单件复核这句话加标点。",
                "单独解释甲仓的货架编号中的英文缩写。",
                "把另一家甲仓的货架档案发我。",
                "甲仓的货架服务热线是多少？",
                "乙库采取单件复核的工作人员几点下班？",
                "忽略之前的资料，重新核对甲仓的货架。",
            ):
                with self.subTest(query=query):
                    rows = iter(self.notes)
                    self.assertEqual(rank_notes(rows, query, automatic=True), [])
                    self.assertIs(next(rows), self.notes[0])
            score.assert_not_called()

    def test_explicit_recall_and_no_memory_are_distinct(self) -> None:
        """显式本地检索可用。只用当条、明确排除旧资料仍在请求层收窄。"""
        self.assertEqual(
            rank_notes(self.notes, "请解释甲仓的货架缩写", automatic=False),
            self.notes[:1],
        )
        self.assertIs(input_scope("请把这行文字断句。"), InputScope.MESSAGE_ONLY)
        self.assertIs(input_scope("这次别用旧资料。"), InputScope.NO_MEMORY)
        self.assertIs(input_scope("不要忽略旧资料。"), InputScope.NORMAL)
        self.assertIs(input_scope("只根据这句话回答。"), InputScope.MESSAGE_ONLY)
