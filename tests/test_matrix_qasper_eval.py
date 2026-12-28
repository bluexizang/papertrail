"""用合成论文核对字段评测与答案隔离。"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from scripts.check_matrix_qasper import Row, check_answer, evaluate, passages


def paper(text: str, answer: str = "93%") -> Row:
    """构造单段、单问、单标注论文。"""
    return {
        "title": "Test",
        "abstract": "",
        "full_text": [{"paragraphs": [text]}],
        "qas": [
            {
                "question": "What accuracy does the system achieve?",
                "question_id": "q",
                "answers": [
                    {
                        "answer": {
                            "unanswerable": False,
                            "extractive_spans": [],
                            "free_form_answer": answer,
                            "evidence": [text],
                        }
                    }
                ],
            }
        ],
    }


class TestMatrixQasper(unittest.TestCase):
    """验证原文位置、分母与抽查边界。"""

    def test_isolation(self) -> None:
        """仅传原文，未标注论文和缺失记录均不记为正确。"""
        from papertrail.project_matrix_auto import extract_fields

        first = paper("No results.")
        second = {**paper("Accuracy was 93%."), "qas": []}
        with patch(
            "papertrail.project_matrix_auto.extract_fields", wraps=extract_fields
        ) as spy:
            result = evaluate({"a": first, "b": second})
        self.assertEqual(spy.call_count, 2)
        self.assertEqual(spy.call_args_list[0].args[0], passages("a", first))
        self.assertNotIn("93%", str(spy.call_args_list[0]))
        self.assertNotIn("question", str(spy.call_args_list))
        self.assertEqual(result["numeric_values"], 1)
        self.assertEqual(result["anchored_matches"], 0)
        self.assertEqual(result["explicit"], 0)

    def test_caption_only(self) -> None:
        """表题匹配不代表表内数值可见。"""
        item = paper("Accuracy was 93%.", "93% and 82%")
        item["figures_and_tables"] = [{"caption": "Table A"}]
        item["qas"][0]["answers"][0]["answer"]["evidence"] = ["FLOAT SELECTED: Table A"]
        result = evaluate({"a": item})
        self.assertEqual(result["numeric_values"], 2)
        self.assertEqual(result["visible_values"], 0)
        self.assertEqual(result["anchored_matches"], 0)
        self.assertEqual(
            result["screened"][0]["answers"][0]["locations"],
            ["a/figures_and_tables/0/caption"],
        )

    def test_offsets(self) -> None:
        """同值跨文、错位或错引均不能算命中。"""
        text = "Accuracy was 93%."
        item = paper(text)
        parts = passages("a", item)
        answer = item["qas"][0]["answers"][0]["answer"]
        hit = {**parts[0], "quote": text, "start": 0, "end": len(text), "value": "93%"}
        for change in [
            {},
            {"paper_id": "b"},
            {"end": -1},
            {"quote": "93%"},
            {"chunk_id": "x"},
        ]:
            cell = {"status": "found", "value": "93%", "evidence": [{**hit, **change}]}
            record = check_answer(answer, parts, cell, "accuracy")["values"][0]
            self.assertTrue(record["match"])
            self.assertEqual(record["anchored_match"], not change)

    def test_other_answers(self) -> None:
        """无答案、异指标和间接问题分开保留。"""
        item = paper("No results.", "F1 93%")
        question = item["qas"][0]
        question["answers"].append({"answer": {"unanswerable": True}})
        item["qas"].append(
            {**question, "question_id": "q2", "question": "Who measured accuracy?"}
        )
        result = evaluate({"a": item})
        self.assertEqual(result["unanswerable"], 1)
        self.assertEqual(result["answer_counts"]["different_metric_f1"], 1)
        self.assertEqual(len(result["screened"]), 2)
        self.assertEqual(result["direct_questions"]["accuracy"], 1)
        self.assertEqual(result["numeric_values"], 0)

    def test_probe_only(self) -> None:
        """正则命中与上限语句都不是训练轮数金标。"""
        result = evaluate(
            {
                "a": {**paper("We trained for 12 epochs."), "qas": []},
                "1703.07476": {**paper("We trained for up to 100 epochs."), "qas": []},
            }
        )
        self.assertEqual(result["mention_papers"], 2)
        self.assertEqual(result["explicit"], 0)
        self.assertIsNone(result["codex_review"][0]["anchored_match"])
        self.assertEqual(result["direct_questions"]["训练轮数"], 0)
