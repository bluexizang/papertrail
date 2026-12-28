"""通过历史数据、缺项与单字段篡改验证面试数字的计算口径。"""

from __future__ import annotations

import io
import unittest
from contextlib import redirect_stdout

from scripts import check_interview_metrics as metrics


class InterviewMetricsTests(unittest.TestCase):
    """每个测试读取独立对象，故障注入不会写回历史记录。"""

    def test_published_results(self) -> None:
        """核对历史版本的分母、得失、估计长度与严格判据。"""
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(metrics.main(), 0)
        for result in (
            "266/501 → 306/501",
            "128/501 → 154/501",
            "新增 75，全失 35",
            "新方案第 4、5 位首次命中 82 题",
            "净增 48 篇，净减 22 篇，持平 78 篇，按篇等权 52.70% → 59.73%",
            "平均估算 Token 25,458，摘录 149/150",
            "减少 50.9%，回读后超过原始长度 7/15",
            "273.549 → 11.962 ms",
            "208.42 / 11.07 / 9.50 / 9.72 ms",
            "24 / 23 / 14 组",
            "可选齐 152/156，集合全对 71/156",
            "可选齐 150/156，多目标可选齐 18/20，集合全对 82，非目标记录 72/242",
            "可选齐 152/156，多目标可选齐 20/20，集合全对 71，非目标记录 122/294",
            "均对 7，仅本机对 1，仅 Flash 对 3，均错 5",
            "本机 3/12，Flash 6/12，Flash 事后接受整数 12/12",
            "来源 9/11，回答与来源联合 3/11",
            "账本占用 160 → 80",
        ):
            self.assertIn(result, output.getvalue())

    def test_retrieval_does_not_confuse_partial_and_total_loss(self) -> None:
        """只丢部分原段的题不能算作失去全部命中。"""
        group = metrics._load("工程质量/证据检索对照_20261227")["holdout"]
        partial = next(row for row in group["losses"] if row["now_positions"])
        partial["now_positions"] = []
        with self.assertRaises(ValueError):
            metrics.retrieval(group)

    def test_per_paper_requires_same_denominator(self) -> None:
        """多计一篇两路均未命中的论文，命中总数不变但分母应能检出。"""
        pairs = metrics._load("工程质量/求职指标分解_20261228")["papers"]
        pairs["groups"][0][-1] += 1
        group = metrics._load("工程质量/证据检索对照_20261227")["holdout"]
        with self.assertRaisesRegex(ValueError, "逐题汇总"):
            metrics.paper_pairs(pairs, group)

    def test_top_five_rejects_an_extra_rank(self) -> None:
        """总命中数不变，将末位移到第六位也不能算为前五命中。"""
        group = metrics._load("工程质量/证据检索对照_20261227")["holdout"]
        first = group["summary"][group["selected"]]["first_hit"]
        first.insert(4, 0)
        with self.assertRaisesRegex(ValueError, "命中位置"):
            metrics.retrieval(group)

    def test_note_depth_rejects_missing_suite_and_duplicate_position(self) -> None:
        """少一组时不能只统计剩余两组，重复位置不能凑成两条命中。"""
        notes = metrics._load("工程质量/求职指标分解_20261228")["notes"]
        report = metrics._load("工程质量/手记挑选上限_20261228")
        notes["groups"] = [r for r in notes["groups"] if r[0] != "v4"]
        with self.assertRaisesRegex(ValueError, "分组统计"):
            metrics.note_depth(notes, report)
        notes = metrics._load("工程质量/求职指标分解_20261228")["notes"]
        next(r for r in notes["groups"] if r[1] == 2)[3] = [1, 1]
        with self.assertRaisesRegex(ValueError, "出现重复"):
            metrics.note_depth(notes, report)

    def test_scope_cost_rejects_duplicate_order_and_wrong_trace(self) -> None:
        """保留全部耗时样本，只篡改排列或查询次数，均须拒绝。"""
        cost = metrics._load("工程质量/求职指标分解_20261228")["cost"]
        a, b, *_ = [row for row in cost["rows"] if row[0] == 100]
        a[1] = b[1]
        with self.assertRaisesRegex(ValueError, "顺序不均衡"):
            metrics.scope_cost(cost)
        cost = metrics._load("工程质量/求职指标分解_20261228")["cost"]
        cost["summary"]["100"]["repeat"]["selects"] = 1
        with self.assertRaisesRegex(ValueError, "查询次数"):
            metrics.scope_cost(cost)

    def test_observation_denominator_includes_no_quote_trace(self) -> None:
        """删除无引用轨迹不会减少摘录数，但会改变观察长度分母。"""
        replay = metrics._load("工程质量/运行验收_20261221")["runtime"]["replay"]
        replay["rows"] = [row for row in replay["rows"] if row["quoted"]]
        with self.assertRaises(ValueError):
            metrics.replay(replay)

    def test_latency_requires_equal_results(self) -> None:
        """Top-5 不同不能再把耗时对照说成同结果提速。"""
        entry = metrics._load("工程质量/运行验收_20261221")["runtime"]["latency"]["100"]
        entry["identical_top5"] = False
        with self.assertRaises(ValueError):
            metrics.latency(entry)

    def test_selection_requires_all_groups(self) -> None:
        """汇总前逐组检查正例的覆盖和遗漏是否互补。"""
        groups = metrics._load("工程质量/手记挑选上限_20261228")["强制语义"]
        groups["v5"]["正例统计"]["挑选前三"]["漏目标题"] += 1
        with self.assertRaises(ValueError):
            metrics.selection(groups)

    def test_posthoc_scoring_cannot_replace_original(self) -> None:
        """事后解析不得覆盖已登记的严格首答成绩。"""
        report = metrics._load("工程质量/Flash同题对照_20261227")
        flash = report["memory"]["flash"]
        flash["exact"] = flash["integer_exact"]
        with self.assertRaises(ValueError):
            metrics.comparison(
                report, metrics._load("工程质量/结构化记忆追问_20261227")
            )

    def test_different_reservation_limits_are_not_comparable(self) -> None:
        """不能依靠上调限额掩盖超额预留。"""
        before = metrics._load("求职学习/后端并发实验")
        after = metrics._load("求职学习/派发租约复测")
        after["same_owner_race"]["limit"] *= 2
        with self.assertRaises(ValueError):
            metrics.reservations(before, after)
