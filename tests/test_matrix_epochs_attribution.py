"""独立合成训练轮数归属反例，不接触论文题表。"""

import unittest
from typing import Any

from papertrail.project_matrix_auto import extract_fields


def cells(text: str) -> dict[str, dict[str, Any]]:
    """在完整原文中同时检查训练阶段与指标。"""
    return extract_fields(
        [{"paper_id": "example", "chunk_id": "body", "text": text}],
        ["训练轮数", "微调轮数", "预训练轮数", "测试集准确率"],
    )


class EpochAttributionTests(unittest.TestCase):
    """检查局部限定、反事实变化、归一化和证据位置。"""

    def test_single_stage_does_not_define_total(self) -> None:
        """同值相邻阶段、组件和局部比较均不能推出总时长。"""
        for text in (
            "We train for 7 epochs and then optimize for another 7 epochs.",
            "We trained each layer for 9 epochs.",
            "Only the decoder is active during fine-tuning of each layer, "
            "training is performed for 17 epochs.",
            "We train only the classifier head for 6 epochs.",
            "We trained for 9 epochs and then for 9 epochs.",
            "We train for one epoch per layer.",
            "The systems compared here are evaluated after training for 19 epochs.",
            "The classifier in this composite system has a hidden layer. "
            "The network was trained for 9 epochs.",
            "We use vectors trained with a skip-gram objective for 23 epochs.",
            "逐层训练 17 轮。",
            "训练 8 轮，再额外训练 8 轮。",
        ):
            with self.subTest(text=text):
                self.assertEqual(cells(text)["训练轮数"]["status"], "missing")

    def test_component_locality(self) -> None:
        """组件描述不能污染下一段，普通层参数不等于逐层训练。"""
        parts = [
            {"paper_id": "p", "chunk_id": str(i), "text": t}
            for i, t in enumerate(
                (
                    "The classifier in our system is nonlinear.",
                    "The model was trained for 23 epochs.",
                )
            )
        ]
        self.assertEqual(
            extract_fields(parts, ["epochs"])["epochs"]["value"], "23 epochs"
        )
        text = "We trained for 11 epochs with dropout on each layer."
        self.assertEqual(cells(text)["训练轮数"]["value"], "11 epochs")

    def test_positive_and_negative_stopping(self) -> None:
        """相邻早停规则与明确不用早停的训练须区分。"""
        for text in (
            "We trained for 31 epochs. Early stopping was enabled.",
            "We trained for 31 epochs. Training stops when loss increases.",
            "We used early stopping. The model was trained for 35 epochs.",
            "We trained for five epochs or until accuracy dropped.",
            "训练 31 轮。采用早停策略。",
            "We trained for 31 epochs without early stopping, but stopped early.",
        ):
            with self.subTest(text=text):
                self.assertEqual(cells(text)["训练轮数"]["status"], "missing")
        start = "We trained for 31 epochs without early stopping."
        self.assertEqual(cells(start)["训练轮数"]["value"], "31 epochs")
        self.assertEqual(
            cells(start + " We trained for 12 epochs.")["训练轮数"]["status"],
            "conflict",
        )
        text = "We trained for 13 epochs. We used early stopping only for baselines."
        self.assertEqual(cells(text)["训练轮数"]["value"], "13 epochs")

    def test_word_numbers_and_evidence(self) -> None:
        """值标准化为数字，引文字面和字符范围保持不变。"""
        text = "模型。  We fine-tuned the model for twelve epochs, test accuracy 76%."
        result = cells(text)
        for col in ("训练轮数", "微调轮数"):
            self.assertEqual(result[col]["value"], "12 epochs")
            (hit,) = result[col]["evidence"]
            self.assertEqual(text[hit["start"] : hit["end"]], hit["quote"])
            self.assertIn("twelve epochs", hit["quote"])
        self.assertEqual(result["测试集准确率"]["value"], "76%")
        self.assertEqual(
            cells("We trained for one epoch.")["训练轮数"]["value"], "1 epoch"
        )
        for clause in (
            "We train for one or two epochs.",
            "We trained for two epochs or three epochs.",
            "We trained for six epochs of warmup.",
            "We may train for four epochs.",
            "We evaluated for nine epochs.",
            "We trained on synthetic samples and evaluated for six epochs.",
            "We trained for eleven epochs with early stopping.",
        ):
            with self.subTest(clause=clause):
                self.assertEqual(cells(clause)["训练轮数"]["status"], "missing")

    def test_training_and_scheduler_use_separate_units(self) -> None:
        """独立的步数和学习率衰减不应遮住明确的训练轮数。"""
        text = (
            "Settings are similar to those in pretraining except that "
            "warmup steps are 2,500 and we train for 16 epochs."
        )
        result = cells(text)
        self.assertEqual(result["训练轮数"]["value"], "16 epochs")
        self.assertEqual(result["预训练轮数"]["status"], "missing")
        for t in (
            "We conducted 16 epochs of training, with learning rate decay.",
            "All experiments were conducted for a total of 16 epochs per fold.",
        ):
            with self.subTest(t=t):
                self.assertEqual(cells(t)["训练轮数"]["value"], "16 epochs")
        for t in (
            "We trained for 16 epochs, with learning rate decay every 3 epochs.",
            "We trained for 16 epochs, with learning rate decay and early stopping.",
            "We used warmup for 16 epochs and we train for 4 epochs.",
            "We report results after 16 epochs.",
        ):
            with self.subTest(t=t):
                self.assertEqual(cells(t)["训练轮数"]["status"], "missing")
