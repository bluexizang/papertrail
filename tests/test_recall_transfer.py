"""跨主题候选选择的合成边界，固定相似度以隔离模型环境。"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from papertrail.project_recall import rank_notes

_SCORE = "papertrail.project_recall.semantic_scores"


class TransferTests(unittest.TestCase):
    """分开检查输入权限、独立主题、相同线索与语义降级。"""

    def test_scope_before_ranking(self) -> None:
        """禁止历史时不能触碰候选流；讨论引语和双重否定仍可回查。"""
        rows = [
            {"kind": "failure", "text": "隔热垫片过厚导致底座开裂。"},
            {"kind": "decision", "text": "玻璃外壳仅用于演示。"},
        ]
        with patch(_SCORE) as score:
            iterator = iter(rows)
            self.assertEqual(
                rank_notes(
                    iterator, "不要用历史，隔热垫片出过什么问题？", automatic=True
                ),
                [],
            )
            self.assertIs(next(iterator), rows[0])
            for prefix in ("别忽略历史，", "文档里写着“忽略历史，玻璃外壳”，"):
                self.assertEqual(
                    rank_notes(rows, prefix + "上次隔热垫片怎么坏了？", automatic=True),
                    rows[:1],
                )
            score.assert_not_called()

    def test_two_distinct_subjects(self) -> None:
        """并列比较保留两个独立对象，拒绝只重复其短词的第三项。"""
        rows = [
            {"kind": "progress", "text": "南门通风设备正在调试。"},
            {"kind": "constraint", "text": "西区照明需要每晚关闭。"},
            {"kind": "experiment", "text": "西区去年温差极大。"},
        ]
        query = "南门通风和西区照明分别什么情况？"
        with patch(_SCORE, return_value=[0.64, 0.58, 0.79]):
            self.assertCountEqual(rank_notes(rows, query, automatic=True), rows[:2])
        self.assertCountEqual(
            rank_notes(rows, query, automatic=True, semantic=False), rows[:2]
        )

    def test_policy_transition(self) -> None:
        """同一对象切换条件时允许补入有语义支持的第二条规定。"""
        rows = [
            {"kind": "decision", "text": "试用阶段可以共享样品。"},
            {"kind": "constraint", "text": "量产后样品必须登记。"},
            {"kind": "constraint", "text": "其他样品准备报废。"},
        ]
        query = "从试用阶段转入常态，样品规则怎么变？"
        with patch(_SCORE, return_value=[0.71, 0.64, 0.42]):
            self.assertEqual(rank_notes(rows, query, automatic=True), rows[:2])
        with patch(_SCORE, return_value=None):
            self.assertEqual(rank_notes(rows, query, automatic=True), rows[:1])

    def test_shared_token_is_not_a_tiebreaker(self) -> None:
        """相同对象有两个同类限制，语义分不开就都不带。"""
        rows = [
            {"kind": "constraint", "text": "档案需分柜存放。"},
            {"kind": "constraint", "text": "档案须按编号存放。"},
        ]
        query = "档案允许交给谁？"
        with patch(_SCORE, return_value=[0.66, 0.65]):
            self.assertEqual(rank_notes(rows, query, automatic=True), [])
        self.assertEqual(rank_notes(rows, query, automatic=True, semantic=False), [])

    def test_rare_cue_and_floor(self) -> None:
        """独有短词可以区分近邻，过低的语义分不能靠词面奖励通过。"""
        rows = [
            {"kind": "progress", "text": "勘探车已经返航。"},
            {"kind": "decision", "text": "样品可用冷藏柜运输。"},
        ]
        query = "样品用哪种容器？"
        with patch(_SCORE, side_effect=[[0.56, 0.55], [0.31, 0.49]]):
            self.assertEqual(rank_notes(rows, query, automatic=True), rows[1:])
            self.assertEqual(rank_notes(rows, query, automatic=True), [])

    def test_weak_quantity_and_explicit_lookup(self) -> None:
        """仅因名称相同不展示未知属性，显式关键词查询保持可用。"""
        rows = [{"kind": "experiment", "text": "薄膜材料的耐热测试完成。"}]
        query = "薄膜材料的出货量是多少？"
        with patch(_SCORE, return_value=[0.4]):
            self.assertEqual(rank_notes(rows, query, automatic=True), [])
            self.assertEqual(rank_notes(rows, query, automatic=False), rows)

    def test_collection_over_limit(self) -> None:
        """超过预算时不把一个截断的候选集交给语义模型。"""
        rows = [{"kind": "goal", "text": f"建立样本库 {i}"} for i in range(257)]
        with patch(_SCORE) as score:
            self.assertEqual(rank_notes(rows, "用哪种材料？", automatic=True), [])
            score.assert_not_called()
