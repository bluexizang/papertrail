"""用配对反例检查局部对齐、证据归属和风险提示。"""

from __future__ import annotations

import hashlib
import json
import unittest

from papertrail.answer_audit import render_audit
from papertrail.claim_alignment import unbound_notes
from papertrail.statement_review import statement_warnings
from scripts.check_claim_alignment import CASES, CONTROLS, replay


class ClaimAlignmentTests(unittest.TestCase):
    """逐句检查复核提示与逐字匹配状态的独立性。"""

    def test_system_performance(self) -> None:
        """逐对保留首次独立取样，确认局部证据与单位变动的提示。"""
        from scripts.check_claim_performance import DIGEST, FIXTURE

        if not FIXTURE.exists():
            self.skipTest("未提供历史性能陈述对照表")
        raw = FIXTURE.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), DIGEST)
        cases = json.loads(raw)
        self.assertEqual(len(cases), 12)
        for item in cases:
            with self.subTest(key=item["id"]):
                warnings = statement_warnings(item["counterexample"], item["quotes"])
                self.assertTrue(warnings)
                self.assertIn("引文", warnings[0])
                self.assertEqual(
                    statement_warnings(item["control"], item["quotes"]), []
                )

    def test_public_units_and_hardware(self) -> None:
        """使用公开合成数据区分量纲或设备错配与准确复述。"""
        cases = [
            ("渲染延迟为 43 ms。", "渲染延迟为 43 s。"),
            ("显存占用为 23 GB。", "显存占用为 23 MB。"),
            ("A100 GPU 延迟为 4 ms。", "H100 GPU 延迟为 4 ms。"),
            ("The latency was 63 ms.", "The latency was 63 s."),
            ("Memory usage was 39 GB.", "Memory usage was 39 MB."),
            ("A100 GPU latency was 37 ms.", "H100 GPU latency was 37 ms."),
        ]
        for reference, claim in cases:
            for source, wrong in ((reference, claim), (claim, reference)):
                with self.subTest(source=source, wrong=wrong):
                    warnings = statement_warnings(wrong, [source])
                    self.assertTrue(warnings)
                    self.assertIn("引文", warnings[0])
                    self.assertEqual(statement_warnings(source, [source]), [])

    def test_units_devices_and_qualified_run(self) -> None:
        """别名和具体硬件称呼不触发误报，混用量纲仍需复核。"""
        for text, quote in [
            ("GPU 延迟为 6 毫秒。", "在 H100 上延迟为 6 ms。"),
            ("Mean latency was 12 ms.", "平均延迟为 12 毫秒。"),
            ("不能证明多次运行均稳定。", "只运行了一次。"),
            ("吞吐量为原来的 3 倍。", "Throughput reached 3× the baseline."),
        ]:
            self.assertFalse(statement_warnings(text, [quote]), text)
        for text, quote in [
            ("Latency was 8 s.", "Latency was 8 ms."),
            ("显存为 12 GB。", "显存为 12 MB。"),
            ("A100 GPU 延迟为 6 ms。", "H100 GPU 延迟为 6 ms。"),
        ]:
            self.assertTrue(statement_warnings(text, [quote]), text)

    def test_measured_baseline_in_plan(self) -> None:
        """复用已知基线与未来训练目标区别对待。"""
        self.assertTrue(unbound_notes("我们计划采用测试准确率达到 78% 的基线。"))
        self.assertFalse(unbound_notes("我们希望训练一个准确率达到 78% 的模型。"))
        from scripts.check_unbound_alignment import CHECK

        for group, lines in CHECK.items():
            for text in lines:
                self.assertEqual(
                    bool(unbound_notes(text)), group == "extra_result", text
                )

    def test_paired_statements(self) -> None:
        """同组引文下，错误断言有提示，带限定的对照不误报。"""
        for key, text, quotes in CASES:
            with self.subTest(key=key):
                self.assertTrue(statement_warnings(text, quotes))
                self.assertEqual(statement_warnings(CONTROLS[key], quotes), [])

    def test_free_and_cited(self) -> None:
        """无出处正文只标位置，结构化结果保留原始交付状态。"""
        for key, text, quotes in CASES:
            with self.subTest(key=key):
                entry = replay(text, quotes)
                self.assertIn("未绑定出处", entry["free"]["audit"])
                self.assertNotIn("复核提示", entry["free"]["audit"])
                self.assertTrue(entry["structured"]["response"]["valid"])
                self.assertIn("摘录匹配", entry["structured"]["audit"])
                self.assertIn("复核提示", entry["structured"]["audit"])
                self.assertEqual(
                    entry["structured"]["response"]["claims"][0]["text"], text
                )
                self.assertIn("同片段模型判断", entry["structured"]["audit_with_plan"])

    def test_no_borrowing(self) -> None:
        """自由正文与事实同场时，仍不能自动借用事实的引文。"""
        _, text, quotes = CASES[0]
        delivered = replay(CONTROLS["dataset"], quotes)["structured"]["response"]
        delivered["message"] = text
        state = {"result": delivered}
        self.assertIn("未绑定出处", render_audit(state, "M1"))
        self.assertNotIn("原文 ·", render_audit(state, "M1"))
        self.assertNotIn("复核提示", render_audit(state, "F1"))

    def test_qualifiers(self) -> None:
        """否定、其他因果主语和条件限定各自独立。"""
        quotes = ["数据增强与准确率提高相关。", "额外训练导致准确率提高。"]
        self.assertTrue(statement_warnings("数据增强导致准确率提高。", quotes))
        for text in (
            "额外训练导致准确率提高。",
            "数据增强未导致准确率提高。",
            "数据增强不一定导致准确率提高。",
            "数据增强不会导致准确率提高。",
        ):
            self.assertFalse(statement_warnings(text, quotes), text)
        self.assertFalse(
            statement_warnings(
                "Not all datasets perform best.",
                ["Dataset A falls below the baseline."],
            )
        )
        self.assertFalse(
            statement_warnings(
                "该模型并非在所有数据集上都最优。", ["数据集 A 上低于基线。"]
            )
        )

    def test_locations(self) -> None:
        """按原始字符位置回查，不能跨分句遮蔽保留词。"""
        prefix = "结论可能有误。"
        evidence = "准确率提高了 3%，"
        notes = statement_warnings(
            prefix + "耗时提高了 3%。", [evidence + "耗时下降了 3%。"]
        )
        self.assertIn(f"正文字符{len(prefix) + 1}", notes[0])
        self.assertIn(f"引文1字符{len(evidence) + 1}", notes[0])

    def test_free_message_bound(self) -> None:
        """普通对话保持安静，长答只提示前六处。"""
        self.assertEqual(unbound_notes("建议先核对原始论文，再复现实验。"), [])
        self.assertEqual(len(unbound_notes("准确率提高了 5%。" * 1000)), 6)

    def test_unbound_groups(self) -> None:
        """逐条回放合成开发题，普通自述和实验结果分开检查。"""
        from scripts.check_unbound_alignment import GROUPS, SILENT

        for group, lines in GROUPS.items():
            for text in lines:
                with self.subTest(group=group, text=text):
                    self.assertEqual(bool(unbound_notes(text)), group not in SILENT)

    def test_unbound_mixed_offsets(self) -> None:
        """提醒指向真正的结果分句，避免进度先占用显示名额。"""
        prefix = "下载进度达到 90%，" * 8
        result = "响应时间为 1.5–2.0 ms。"
        notes = unbound_notes(prefix + result)
        self.assertEqual(len(notes), 1)
        self.assertIn(f"字符 {len(prefix) + 1} 起", notes[0])
        self.assertNotIn("下载进度", notes[0])
        self.assertIn("响应时间", notes[0])
        self.assertEqual(len(unbound_notes("I prefer 80% zoom but measured 89%.")), 1)

    def test_unbound_unit_boundaries(self) -> None:
        """避免百分数缩写误匹配其他计量单位和标识符。"""
        for text in (
            "样品浓度为 30 ppm。",
            "分辨率为 96 ppi。",
            "时延标识为 12 ms_id。",
        ):
            self.assertFalse(unbound_notes(text), text)
        for text in (
            "延迟是 10.5 毫秒。",
            "Latency was 12 milliseconds.",
            "准确率为 98.2％。",
            "We measured a gain of 1.2 pp.",
        ):
            self.assertTrue(unbound_notes(text), text)
