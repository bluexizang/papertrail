"""核对评测适配边界，不访问云服务或读取真实题库。"""

from __future__ import annotations

import unittest
from collections import Counter

from scripts.evaluate_qasper import evidence_from_quotes, paper_text, select_cases


class QasperAdapterTests(unittest.TestCase):
    """只使用合成论文验证正文隔离、段落定位与抽样。"""

    def test_only_paper_text_is_ingested_and_citations_map_to_actual_paragraphs(
        self,
    ) -> None:
        first = "The proposed method uses source labels during training."
        second = "The independent evaluation uses target labels only for scoring."
        paper = {
            "title": "Synthetic paper",
            "abstract": "Synthetic abstract",
            "full_text": [
                {"section_name": None, "paragraphs": [first, second, "", "  \n  "]}
            ],
            "qas": [{"answer": "secret gold must not be indexed"}],
        }
        document, mapping = paper_text(paper)
        self.assertNotIn("secret gold", document)
        self.assertEqual(
            evidence_from_quotes(
                document, mapping, [{"quote": "uses source labels during training"}]
            ),
            [first],
        )
        self.assertEqual(
            evidence_from_quotes(
                document, mapping, [{"quote": "not present in the document"}]
            ),
            [],
        )
        self.assertEqual(
            evidence_from_quotes(
                document,
                mapping,
                [{"quote": "uses target labels only for scoring"}] * 2,
            ),
            [second],
        )

    def test_selection_is_fixed_stratified_and_rejects_conflicting_or_visual_gold(
        self,
    ) -> None:
        cases = []
        for kind, count in [
            ("extractive", 18),
            ("abstractive", 18),
            ("boolean", 10),
            ("none", 12),
        ]:
            for index in range(count):
                answer = {
                    "unanswerable": kind == "none",
                    "extractive_spans": ["source labels"]
                    if kind == "extractive"
                    else [],
                    "free_form_answer": "A synthetic answer"
                    if kind == "abstractive"
                    else "",
                    "yes_no": True if kind == "boolean" else None,
                    "evidence": [] if kind == "none" else ["Synthetic evidence"],
                }
                cases.append(
                    {"question_id": f"{kind}-{index}", "answers": [{"answer": answer}]}
                )
        cases.append(
            {
                "question_id": "visual",
                "answers": [
                    {
                        "answer": {
                            "unanswerable": False,
                            "evidence": ["FLOAT SELECTED: Table 1"],
                        }
                    }
                ],
            }
        )
        cases.append(
            {
                "question_id": "conflict",
                "answers": [
                    {"answer": {"unanswerable": False}},
                    {"answer": {"unanswerable": True}},
                ],
            }
        )
        data = {
            "synthetic": {
                "full_text": [{"paragraphs": ["Synthetic evidence"]}],
                "qas": cases,
            }
        }
        selected, excluded = select_cases(data)
        self.assertEqual(select_cases(data)[0], selected)
        self.assertEqual(
            Counter(item["type"] for item in selected),
            {"extractive": 16, "abstractive": 16, "boolean": 8, "none": 10},
        )
        self.assertEqual(
            {item["question_id"] for item in excluded}, {"visual", "conflict"}
        )
