"""固定合成反例的观测边界，校验机制变化后需重审教学材料。"""

import asyncio
import json
import unittest

from scripts.check_interview_claims import OUTPUT, run_claims


class ClaimExamplesTest(unittest.TestCase):
    """分别检查逐字引用、语义支持和本地来源范围。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.report = asyncio.run(run_claims())
        cls.rows = {item["id"]: item for item in cls.report["cases"]}

    def test_reproduce(self) -> None:
        self.assertEqual(self.report, json.loads(OUTPUT.read_text(encoding="utf-8")))
        self.assertEqual(len(self.rows), 5)
        for row in self.rows.values():
            with self.subTest(case=row["id"]):
                self.assertTrue(row["layers"]["prepare"])
                self.assertTrue(row["layers"]["staged"])
                self.assertEqual(row["layers"]["verify"], row["delivered"])
                self.assertEqual(row["layers"]["citation"], row["delivered"])

    def test_only_quote_changed(self) -> None:
        original, edited = self.rows["correct"], self.rows["quote_changed"]
        self.assertTrue(original["delivered"])
        self.assertEqual(edited["claim"], original["claim"])
        self.assertNotEqual(edited["quote"], original["quote"])
        self.assertEqual(edited["reason"], "quote_mismatch")
        self.assertFalse(edited["delivered"])

    def test_literal_quotes_with_unsupported_claims(self) -> None:
        for key in ("fact_changed", "condition_changed"):
            with self.subTest(case=key):
                row = self.rows[key]
                self.assertEqual(row["quote"], row["passage"])
                self.assertFalse(row["supported"])
                self.assertEqual(row["status"], "needs_revision")
                self.assertFalse(row["delivered"])
        self.assertEqual(
            self.rows["fact_changed"]["reason"], "training_epochs_conflict"
        )
        self.assertEqual(
            self.rows["condition_changed"]["reason"], "excluded_subset_conflict"
        )

    def test_only_known_conflicts_change(self) -> None:
        """同题对照中只允许两道事实错误从交付变为拒绝。"""
        old = json.loads(OUTPUT.with_name("引文反例.json").read_text(encoding="utf-8"))
        self.assertEqual(old["summary"]["unsupported_delivered"], 2)
        self.assertEqual(self.report["summary"]["unsupported_delivered"], 0)
        for before, after in zip(old["cases"], self.report["cases"], strict=True):
            for field in ("id", "claim", "quote", "passage", "paper_id", "supported"):
                self.assertEqual(before[field], after[field])
            if before["supported"]:
                self.assertEqual(before, after)
            else:
                self.assertTrue(before["delivered"])
                self.assertFalse(after["delivered"])

    def test_unverified_inputs_stay_out_of_conflict_check(self) -> None:
        """图片、远端摘要、混合证据和单条引文片段都不能触发强判定。"""
        from papertrail.citations import AnswerDraft, Citation, Claim, validate_answer

        quote = "Lyra was trained for 4 epochs."
        item = Citation(chunk_id="one", quote=quote)
        for extra, citations in (
            ({"evidence_level": "page_image"}, [item]),
            ({"source_url": "https://example.invalid"}, [item]),
            ({"text": quote + " Lyra was also trained for 9 epochs."}, [item]),
            ({}, [item, Citation(chunk_id="two", quote=quote)]),
        ):
            row = {
                "paper_id": "paper",
                "text": quote,
                "title": "Test",
                "chunk_id": "one",
                **extra,
            }
            fact = Claim(text="Lyra 训练了 9 轮。", citations=citations)
            checked = validate_answer(
                AnswerDraft(claims=[fact]),
                {"one": row, "two": {**row, "chunk_id": "two"}},
                ["paper"],
            )
            self.assertTrue(checked["valid"], checked["validation_errors"])

    def test_scope_at_capture_and_verification(self) -> None:
        row = self.rows["outside_scope"]
        self.assertNotIn(row["paper_id"], self.report["scope"])
        self.assertFalse(row["normal"]["captured"])
        self.assertFalse(row["normal"]["delivered"])
        self.assertEqual(row["normal"]["reason"], "unknown_evidence")
        self.assertTrue(row["injected"])
        self.assertEqual(row["reason"], "outside_scope")
        self.assertFalse(row["delivered"])
