"""用合成论文验证配对统计和诊断，不读取个人或评测原文。"""

from __future__ import annotations

import unittest

from scripts.check_review_agents import MODES, SinglePaper, compare, diagnostics, score


class TestReviewBenchmark(unittest.IsolatedAsyncioTestCase):
    """固定标注分母、授权、逐字核对及已知负例。"""

    async def test_single_paper_only(self) -> None:
        source = SinglePaper("p", {"a": "Cobalt precision improved."})
        for ids in ([], ["q"], ["p", "q"]):
            with self.assertRaises(ValueError):
                await source.search("precision", ids, 3)

    async def test_visible_quote_and_full_paragraph_are_distinct(self) -> None:
        text = "Cobalt precision " * 1000
        source = SinglePaper("p", {"a": text})
        state, ms = await source.run("How many Cobalt samples?", "single")
        result = score(source, state, ms, {text})
        self.assertEqual(result["hits"], 1)
        self.assertEqual(result["retrieved"], 1)
        self.assertEqual(result["full"], 0)
        self.assertEqual(result["truncated"], 1)
        state["result"]["citations"][0]["quote"] = "fabricated text"
        self.assertEqual(score(source, state, ms, {text})["hits"], 0)

    async def test_pair_denominators_include_empty_gold(self) -> None:
        text = "Cobalt has 14 items in the sample."
        paper = {
            "abstract": text,
            "full_text": [],
            "qas": [
                {
                    "question": "How many Cobalt items?",
                    "question_id": "one",
                    "answers": [
                        {
                            "answer": {
                                "unanswerable": False,
                                "extractive_spans": ["14"],
                                "free_form_answer": "",
                                "evidence": [text, text, "absent from index"],
                            }
                        }
                    ],
                },
                {
                    "question": "Does Cobalt improve?",
                    "question_id": "two",
                    "answers": [{"answer": {"unanswerable": True}}],
                },
            ],
        }
        result = await compare({"p": paper})
        summary = result["groups"]["all"]
        self.assertEqual(summary["questions"], 2)
        self.assertEqual(summary["gold_questions"], 1)
        self.assertEqual(summary["gold"], 2)
        self.assertEqual(summary["paired"]["same"], 2)
        for mode in MODES:
            self.assertEqual(summary[mode]["any"], 1)
            self.assertEqual(summary[mode]["all"], 0)
            self.assertEqual(summary[mode]["hits"], 1)

    async def test_diagnostics_retain_false_positive(self) -> None:
        report = await diagnostics()
        for mode in MODES:
            item = report[mode]
            self.assertEqual(item["conflict_ids"], ["minus", "plus"])
            self.assertEqual(item["counter_ids"], ["minus"])
            self.assertEqual(item["unrelated_ids"], ["minus"])
            self.assertEqual(item["zero_hit_quotes"], 0)
            self.assertEqual(item["zero_hit_status"], "completed")
            self.assertEqual(item["before"], "failed")
            self.assertEqual(item["after"], "completed")
            self.assertEqual(item["reader_calls"], 1)
            self.assertEqual(item["attempts"], 3)
            self.assertTrue(item["same_result"])
