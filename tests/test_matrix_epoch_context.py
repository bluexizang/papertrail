"""训练阶段、早停和推测语境的合成正反例。"""

import unittest
from typing import Any

from papertrail.project_matrix_auto import extract_fields


def _cells(text: str, *extra: str) -> dict[str, dict[str, Any]]:
    """保留同一段的精确偏移，检查多列提取。"""
    passage = {"paper_id": "A", "chunk_id": "A:p1", "text": text}
    return extract_fields([passage], ["训练轮数", "预训练轮数", "微调轮数", *extra])


class EpochContextTests(unittest.TestCase):
    """只验证声明过的局部句式，避免依赖语料或测评答案。"""

    def test_separate_actions_preserve_full_evidence(self) -> None:
        for text, first, second in (
            (
                "We pretrain for 42 epochs and train for 9 epochs.",
                "42 epochs",
                "9 epochs",
            ),
            (
                "It was pre-trained for 7 epochs and then trained for 4 epochs.",
                "7 epochs",
                "4 epochs",
            ),
            ("参数。  本文预训练 28 轮后训练 11 轮。", "28 轮", "11 轮"),
            ("我们预训练 40 轮，然后训练 9 轮。", "40 轮", "9 轮"),
        ):
            with self.subTest(text=text):
                cells = _cells(text)
                self.assertEqual(cells["预训练轮数"]["value"], first)
                self.assertEqual(cells["训练轮数"]["value"], second)
                self.assertEqual(cells["微调轮数"]["status"], "missing")
                for field in ("预训练轮数", "训练轮数"):
                    (hit,) = cells[field]["evidence"]
                    self.assertEqual(text[hit["start"] : hit["end"]], hit["quote"])
                    self.assertIn(first, hit["quote"])
                    self.assertIn(second, hit["quote"])

    def test_heading_without_count_preserves_phase(self) -> None:
        cells = _cells("During pretraining, we trained for 27 epochs.")
        self.assertEqual(cells["预训练轮数"]["value"], "27 epochs")
        self.assertEqual(cells["训练轮数"]["status"], "missing")

    def test_comma_continuation(self) -> None:
        for text, field in (
            ("The networks were trained on local images, for 14 epochs.", "训练轮数"),
            ("We fine-tuned the encoder, for 14 epochs with SGD.", "微调轮数"),
            ("We pretrained the decoder, for 14 epochs.", "预训练轮数"),
        ):
            with self.subTest(text=text):
                self.assertEqual(_cells(text)[field]["value"], "14 epochs")

    def test_no_inference_from_nearby_verbs_or_snapshots(self) -> None:
        for text in (
            "We evaluated the classifier, for 9 epochs.",
            "We trained and evaluated the classifier, for 9 epochs.",
            "We trained the classifier. For 9 epochs we recorded loss.",
            "We trained the classifier but for 9 epochs we evaluated it.",
            "We did not train the classifier, for 9 epochs.",
            "The baseline was trained, for 9 epochs.",
            "We report results after 9 epochs.",
            "We trained for 8 epochs, for 9 epochs we evaluated loss.",
        ):
            with self.subTest(text=text):
                found = _cells(text)["训练轮数"]["evidence"]
                self.assertNotIn("9 epochs", [e["value"] for e in found])

    def test_same_sentence_early_stopping_and_hypotheses(self) -> None:
        for text in (
            "We trained for 13 epochs, but stopped early.",
            "The model ran for 14 epochs and was halted early.",
            "We train for 20 epochs, halting after no further improvement.",
            "Perhaps we need to train for 19 epochs.",
            "We plan to train for 26 epochs.",
            "The encoder should train longer than 12 epochs.",
            "If we train for 11 epochs, the target may improve.",
            "The encoder was not pre-trained for 8 epochs and trained for 5 epochs.",
            "模型训练 18 轮，验证集无提升就提前结束。",
            "假设训练 8 轮，可以提高精度。",
            "建议训练 9 轮。",
        ):
            with self.subTest(text=text):
                for cell in _cells(text).values():
                    self.assertEqual(cell["status"], "missing")

    def test_independent_sentence_conflicts_and_other_columns(self) -> None:
        text = "We plan to train for 36 epochs. We trained for 22 epochs."
        self.assertEqual(_cells(text)["训练轮数"]["value"], "22 epochs")
        self.assertEqual(
            _cells(text + " We trained for 31 epochs.")["训练轮数"]["status"],
            "conflict",
        )
        text = "We trained for 36 epochs, but stopped early, test accuracy 84%."
        cells = _cells(text, "测试集准确率")
        self.assertEqual(cells["训练轮数"]["status"], "missing")
        self.assertEqual(cells["测试集准确率"]["value"], "84%")
