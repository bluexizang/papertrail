"""只用合成条件验证失败记忆的本机对照，不连接模型。"""

from __future__ import annotations

import unittest

from papertrail.project_retry import compare_conditions, retry_hint


class ProjectRetryTests(unittest.TestCase):
    """覆盖可比条件、含糊问句、门槛和来源边界。"""

    def test_equivalent_units_and_different_dimensions(self) -> None:
        """等量转换不可被当成资源增加，十进制和二进制口径分开。"""
        comparisons = compare_conditions(
            "显存=8GiB，内存=16GB，时间预算=1.5小时，卡数=2",
            "显存=8192MiB；内存=16GiB；时限=90min；GPU数=4张",
        )
        self.assertEqual(
            {pair["field"]: pair["status"] for pair in comparisons},
            {"显存": "未变", "内存": "无法直接比较", "时限": "未变", "卡数": "有变化"},
        )

    def test_distinct_identifiers_and_split(self) -> None:
        """资料版本和划分独立比较，不把新字段解释成条件改变。"""
        comparisons = compare_conditions(
            "数据版本=v3；条件.增强策略=裁剪；数据划分=splitA",
            "数据版本=v3，条件.增强策略=旋转，数据划分=splitB，样本数=920",
        )
        self.assertEqual(
            [pair["status"] for pair in comparisons],
            ["未变", "有变化", "有变化", "缺少旧值"],
        )

    def test_unknown_and_conflicting_values(self) -> None:
        """猜测、否定、历史回顾、问句和多值均不能证明实际变化。"""
        for query in (
            "如果有新设备，显存=48GB，是否重试？",
            "显存没有改为48GB",
            "之前显存=48GB",
            "显存=48GB？",
            "显存=48GB，显存=32GB",
            "显存=48",
            "显存=48至64GB",
            "显存至少48GB",
        ):
            with self.subTest(query=query):
                (pair,) = compare_conditions("显存=32GB", query)
                self.assertNotIn(pair["status"], {"有变化", "未变", "达到所列门槛"})
        (pair,) = compare_conditions("样本数=500", "样本数=1,000")
        self.assertEqual(pair["status"], "缺少本次值")

    def test_threshold_is_not_previous_measurement(self) -> None:
        """边界相等可满足门槛，新增样本与时间上限分别判定。"""
        rows = compare_conditions(
            "重试门槛：标注量≥30；时限不超过1小时", "标注量=30；时限=75分钟"
        )
        self.assertEqual(
            [r["status"] for r in rows], ["达到所列门槛", "未达到所列门槛"]
        )

    def test_scoped_hints_and_actions(self) -> None:
        """引用原版本与记录原因，仅使用入选失败及限制，不代替来源核实。"""
        failure = dict(
            kind="failure", id="a1", version=3, text="失败原因：超时；时限=30分钟"
        )
        limit = dict(kind="constraint", id="b2", version=1, text="显存至少12GB")
        other = dict(kind="question", id="c3", version=2, text="无关正文")
        self.assertEqual(retry_hint([limit, other], "时限=90分钟"), "")
        hint = retry_hint([failure, limit, other], "时限=90分钟，显存=8GB")
        for value in ("a1 v3", "b2 v1", "超时", "30分钟 → 90分钟", "暂缓", "未核实"):
            self.assertIn(value, hint)
        self.assertNotIn("无关正文", hint)
        self.assertIn("停止判据", retry_hint([failure], "时限=90分钟"))
        self.assertIn("尚无可确认", retry_hint([failure], "重新试一次呢？"))
