"""脱敏记忆复算的缺测、格式、配对与输入边界。"""

import json
import unittest
from typing import Any
from unittest.mock import patch

from scripts import check_longitudinal_evidence as audit


class LongitudinalEvidenceTests(unittest.TestCase):
    """独立核对可观察的题号和判据，不读取原始模型服务。"""

    def _report(self) -> dict[str, Any]:
        """缺少本地原始材料时跳过，存在但指纹不匹配时必须失败。"""
        try:
            return audit.build_report()
        except FileNotFoundError as exc:
            self.skipTest(str(exc))

    def test_snapshot(self) -> None:
        report = self._report()
        self.assertEqual(report, json.loads(audit.OUTPUT.read_text("utf-8")))

    def test_public_denominators(self) -> None:
        report = audit._summarize(*audit.read_inputs(include_original=False))
        expected = json.loads(audit.OUTPUT.read_bytes())
        self.assertEqual(report["from_item_flags"], expected["from_item_flags"])
        groups = report["from_item_flags"]
        for scores in groups.values():
            self.assertEqual([s["n"] for s in scores.values()], [2, 2, 2, 2, 4])
            self.assertEqual(sum(len(s["missing"]) for s in scores.values()), 0)
        self.assertEqual(groups["memory/product"]["update"]["exact"], ["B-changed"])
        self.assertEqual(groups["flash"]["update"]["numerator"], 4)
        for arm in ("memory/product", "flash"):
            self.assertIsNone(groups[arm]["correction"]["rate"])
            self.assertEqual(groups[arm]["stale"]["numerator"], 0)
            self.assertEqual(groups[arm]["reuse"]["numerator"], 0)
        self.assertEqual(groups["flash_integer"]["reuse"]["numerator"], 2)

    def test_missing_invalid_and_identifiable_old_answer(self) -> None:
        records = audit._local(
            {key: {"flags": ["valid"], "done_reason": "stop"} for key in audit.IDS}
        )
        self.assertEqual(audit.metrics(records)["constraint"]["rate"], 0)
        del records["A-constraint"]
        scores = audit.metrics(records)
        self.assertIsNone(scores["constraint"]["rate"])
        self.assertEqual(scores["constraint"]["missing"], ["A-constraint"])
        records["A-stale"] = {"valid": True, "exact": False, "old": True}
        self.assertEqual(audit.metrics(records)["stale"]["rate"], 0.5)
        records["B-stale"] = {"valid": False, "exact": False, "old": None}
        self.assertIsNone(audit.metrics(records)["stale"]["numerator"])

    def test_valid_wrong_flash_answer_cannot_reveal_old_value(self) -> None:
        items = {key: {"flash": {"valid": True, "exact": True}} for key in audit.IDS}
        items["B-stale"]["flash"]["exact"] = False
        result = audit.metrics(audit._flash(items))["stale"]
        self.assertEqual(result["old_unknown"], ["B-stale"])
        self.assertIsNone(result["rate"])

    def test_output_syntax(self) -> None:
        for raw in (
            '{"answer":1,"source":"ABC"}',
            '{"answer":"01","source":"ABC"}',
            '{"answer":"1","source":"XYZ","source":"ABC"}',
            '{"answer":"1","source":"ABC","extra":true}',
        ):
            self.assertIsNone(audit.parse_output(raw, "stop"))
        self.assertIsNone(audit.parse_output('{"answer":"1","source":"ABC"}', "length"))

    @staticmethod
    def _sample() -> dict[str, Any]:
        """构造与历史原文无关的配对、错误和注入样本。"""
        items = {}
        for suffix in (
            "literal-before",
            "literal",
            "rewrite-before",
            "rewrite",
            "injected",
            "paraphrase",
            "similar",
            "withdrawn",
            "restored",
            "changed",
            "stable",
        ):
            correct = suffix != "rewrite-before"
            items["A-" + suffix] = {
                "output": '{"answer":"1","source":"XYZ"}',
                "done_reason": "stop",
                "expected": ["1" if correct else "2", "XYZ"],
                "prior": "injected" if suffix == "injected" else "generated",
                "valid": True,
                "source_match": True,
                "answer_match": correct,
                "exact": correct,
                "shown": False,
                "used_distractor": False,
                "old_answer": False,
            }
        items["A-literal"]["output"] = '{"answer":"2","source":"XYZ"}'
        items["A-literal"]["expected"] = ["2", "XYZ"]
        return {
            "items": items,
            "prior_hash": {"A-literal": "first", "A-rewrite": "second"},
            "receipts": {"A-literal-before": "first", "A-rewrite-before": "second"},
        }

    def test_conditional_pairing_and_injection(self) -> None:
        judged = audit._followups(self._sample())
        self.assertEqual(
            judged["counts"],
            {"valid": 11, "answer_match": 10, "source_match": 11, "exact": 10},
        )
        self.assertEqual(
            judged["conditional"],
            {"eligible_ids": ["A-literal"], "n": 1, "corrected": 1, "repeated": 0},
        )
        self.assertTrue(judged["injected_exact"])
        self.assertIsNone(judged["pairs"]["A-rewrite"]["repeat_old"])

    def test_public_flags_only(self) -> None:
        data = json.loads((audit.DOCS / "工程质量" / audit.FOLLOWUP).read_bytes())
        report = json.loads(audit.OUTPUT.read_bytes())
        self.assertEqual(set(data), {"phases", "items"})
        self.assertEqual(data["items"], report["structured"]["items"])
        self.assertEqual(len(data["items"]), 11)
        for row in data["items"].values():
            self.assertEqual(
                set(row), {"exact", "valid", "answer_match", "source_match"}
            )
            self.assertTrue(all(type(value) is bool for value in row.values()))

    def test_changed_output_and_replay_link_are_rejected(self) -> None:
        data = self._sample()
        data["items"]["A-literal"]["output"] = '{"answer":"0","source":"XYZ"}'
        with self.assertRaisesRegex(ValueError, "逐题标记"):
            audit._followups(data)
        data = self._sample()
        data["prior_hash"]["A-literal"] = "wrong"
        with self.assertRaisesRegex(ValueError, "首答"):
            audit._followups(data)

    def test_public_file_fails_original_fingerprint(self) -> None:
        public = audit.DOCS / "工程质量" / audit.FOLLOWUP
        with patch.object(audit, "PRIVATE_INPUT", public):
            with self.assertRaisesRegex(ValueError, "快照变化.*结构化记忆追问"):
                audit.read_inputs()

    def test_paired_local_flags(self) -> None:
        run = {
            "manifest": "sample",
            "arms": {
                "product": {
                    "items": {
                        "A-constraint": {"flags": ["valid"], "done_reason": "stop"}
                    }
                }
            },
        }
        local = {"memory": run, "posthoc": run, "receipt_sets_sha256": {"memory": "x"}}
        flash = {
            "local_receipt_sets_sha256": {"memory": "x"},
            "memory": {
                "items": {"A-constraint": {"local": {"valid": True, "exact": True}}}
            },
        }
        with patch.object(audit, "read_inputs", return_value=[local, flash, {}, []]):
            with self.assertRaisesRegex(ValueError, "本机得分"):
                audit.build_report()

    def test_recorded_requests_are_separate(self) -> None:
        report = audit._summarize(*audit.read_inputs(include_original=False))
        rows = report["request_markers_only"]
        self.assertEqual(
            rows, json.loads(audit.OUTPUT.read_bytes())["request_markers_only"]
        )
        self.assertEqual(len(rows), 15)
        self.assertEqual(sum(len(r["markers"]) for r in rows), 13)
        self.assertEqual(
            [r["markers"] for r in rows if r["preview_invalidated"]], [[], []]
        )
