"""用合成论文验证公开证据诊断的分母、标签隔离和可复现性。"""

from __future__ import annotations

import hashlib
import json
import unittest
from unittest.mock import patch

from scripts import check_qasper_evidence as diagnostic


def item(text: str, answer: str = "51%", absent: bool = False) -> diagnostic.Row:
    """构造带可答或无答案标志的单条标注。"""
    return {
        "answer": {
            "unanswerable": absent,
            "extractive_spans": [],
            "free_form_answer": answer,
            "evidence": [text],
        }
    }


def paper() -> diagnostic.Row:
    """构造两问，含重复段落和只在标注中出现的额外词。"""
    text = "The test set accuracy was 51%."
    return {
        "abstract": text,
        "full_text": [{"paragraphs": [text, "Other results."]}],
        "figures_and_tables": [{"caption": "Table 1."}],
        "qas": [
            {
                "question": "What was accuracy?",
                "question_id": "q1",
                "answers": [
                    item(text, "private_label 51%"),
                    item(text),
                    item("No evidence here.", absent=True),
                ],
            },
            {
                "question": "What was the test split?",
                "question_id": "q2",
                "answers": [item(text, absent=True)],
            },
        ],
    }


class PublicEvidenceTests(unittest.TestCase):
    """核对固定规则和边界，不访问完整本机数据文件。"""

    def test_no_label_leak(self) -> None:
        """检索参数不含人工答案，逐句报告无原文和问题。"""
        p = paper()
        with patch.object(diagnostic, "retrieve", wraps=diagnostic.retrieve) as spy:
            result = diagnostic.evaluate({"document": p})
        self.assertNotIn("private_label", str(spy.call_args))
        self.assertEqual(
            spy.call_args.args[-1], ["What was accuracy?", "What was the test split?"]
        )
        for term in ("private_label", "What was", "51%", "The test set"):
            self.assertNotIn(term, json.dumps(result))
        self.assertEqual(result["retrieval"]["hits"], 1)
        self.assertEqual(result["retrieval"]["duplicate_paragraphs"], 1)
        self.assertEqual(result["retrieval"]["no_answerable"], 1)

    def test_unavailable_and_caption(self) -> None:
        """图表题可定位时保留，无对应标注不从全量分母消失。"""
        p = paper()
        p["qas"][0]["answers"] = [item("FLOAT SELECTED: Table 1."), item("unavailable")]
        stats = diagnostic.manifest({"document": p})["counts"]
        self.assertEqual((stats["gold"], stats["visible"]), (2, 1))
        self.assertEqual(stats["any_probe"], 0)

    def test_independent_scoring(self) -> None:
        """检索未命中时仍独立测量已知原句核对，交集必须为零。"""
        with patch.object(diagnostic, "retrieve", return_value=[[], []]):
            result = diagnostic.evaluate({"document": paper()})
        for kind in diagnostic.KINDS:
            row = result["pairs"][kind]
            self.assertEqual(
                (row["n"], row["distinct"], row["retrieved_distinct"]), (1, 1, 0)
            )

    def test_collision(self) -> None:
        """扰动后数字在同句复现，保留会漏报的困难样本。"""
        text = "We used batch 2 and 3."
        changed = diagnostic.mutations(text, "2")["number"]
        self.assertEqual(changed, "We used batch 3 and 3.")
        record = diagnostic.check_pair(
            diagnostic.Probe(text, text, changed, 0, 0, 0), {text}
        )
        self.assertFalse(record["distinct"])
        self.assertTrue(record["retrieved"])

    def test_order_and_short_answer_limit(self) -> None:
        """优先使用首个满足长度及精确匹配的标注，不按检索结果挑样本。"""
        s = "The training set reached 42%."
        q = {"answers": [item(s, "42%" + "x" * 200), item(s, "42%"), item(s, "42%")]}
        _, probes, counts = diagnostic.targets(q, {s})
        self.assertEqual(counts["short_answers"], 2)
        self.assertEqual(probes["number"].answer_index, 1)
        self.assertIn("percentage points", probes["percent_unit"].changed)
        self.assertIn("test set", probes["partition"].changed)

    @unittest.skipUnless(
        diagnostic.FIXTURE.exists(), "未提供 QASPER 冻结清单，无法核对原始指纹"
    )
    def test_manifest_hash(self) -> None:
        """封存题目与有效问答分母不应在后续开发中漂移。"""
        raw = diagnostic.FIXTURE.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), diagnostic.FIXTURE_HASH)
        data = json.loads(raw)
        ids = [k for v in data["questions_by_paper"].values() for k in v]
        self.assertEqual(len(set(ids)), 1005)
        self.assertEqual(len(data["cases"]), 157)
