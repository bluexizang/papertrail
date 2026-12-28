"""在虚构材料上复核训练总量、阶段归属、反例及原文坐标。"""

from __future__ import annotations

import unittest
from typing import Any

from papertrail.project_matrix_auto import extract_fields


def _cells(text: str) -> dict[str, dict[str, Any]]:
    """在同一原段中同时查询轮数和测试指标。"""
    return extract_fields(
        [{"paper_id": "synthetic", "chunk_id": "x", "text": text}],
        ["训练轮数", "预训练轮数", "微调轮数", "测试集准确率"],
    )


class TrainingScopeTests(unittest.TestCase):
    """仅在原文明确给出固定训练条件时认可确定值。"""

    def test_counts_and_offsets(self) -> None:
        """规范千分位和倒装结构，同时保留原文引证。"""
        for sentence, expected in (
            ("We ran SGD for 8,321 epochs", "8321 epochs"),
            ("Training epochs: 2,340", "2340"),
            ("Epochs = 76", "76"),
            ("The number of epochs was set to 43", "43"),
            ("We fixed the number of training epochs to 61", "61"),
            ("训练轮数为1,234轮", "1234轮"),
            ("The training finished after 44 epochs", "44 epochs"),
        ):
            with self.subTest(sentence=sentence):
                text = f"Setup.   {sentence}. Test accuracy 91%."
                cells = _cells(text)
                self.assertEqual(cells["测试集准确率"]["value"], "91%")
                self.assertEqual(cells["训练轮数"]["value"], expected)
                (hit,) = cells["训练轮数"]["evidence"]
                self.assertEqual(hit["quote"], sentence)
                self.assertEqual(text[hit["start"] : hit["end"]], sentence)
        repeated = "We trained for 1,250 epochs. We trained for 1250 epochs."
        self.assertEqual(_cells(repeated)["训练轮数"]["status"], "found")
        self.assertEqual(
            _cells(repeated + " We train for 3,888 epochs.")["训练轮数"]["status"],
            "conflict",
        )

    def test_no_partial_or_range(self) -> None:
        """排除尾数、近似、上限、区间、非正整数和并列条件。"""
        for clause in (
            "We train for 3,87 epochs.",
            "We train for 2,000.5 epochs.",
            "We train for 3e4 epochs.",
            "We train for 0 epochs.",
            "We train for 18 epochs for A, 6 epochs for B.",
            "We trained for 1,900–2,300 epochs.",
            "We train for 4 epochs to 7 epochs.",
            "Training epochs: 18 to 24.",
            "We set the number of training epochs to 33 or 40.",
            "The number of epochs was set to 12.7.",
            "训练轮数设置为8.5轮。",
            "训练轮数为14至21轮。",
            "We ran for up to 1,200 epochs.",
            "We train for roughly 9 epochs in 2 hours.",
        ):
            with self.subTest(clause=clause):
                self.assertEqual(_cells(clause)["训练轮数"]["status"], "missing")

    def test_batch_and_elapsed_time(self) -> None:
        """批量、耗时和每卡样本上限与训练长度分别判断。"""
        for clause in (
            "We train with a batch size of 42 and 17 epochs.",
            "We train with momentum, a batch size of 13 samples, and for 17 epochs.",
            "We train for 17 epochs, which roughly takes 5 hours.",
            "We train for 17 epochs in less than 3 days with up to 40 samples per GPU.",
        ):
            with self.subTest(clause=clause):
                self.assertEqual(_cells(clause)["训练轮数"]["value"], "17 epochs")
        for clause in (
            "We evaluate with a batch size of 32 and 11 epochs.",
            "We do not train with a batch size of 32 and 11 epochs.",
            "We train with a batch size of 32 and 11 epochs of warmup.",
        ):
            with self.subTest(clause=clause):
                self.assertEqual(_cells(clause)["训练轮数"]["status"], "missing")

    def test_upstream_object(self) -> None:
        """给定相同配置，改变训练对象后不再屏蔽主模型。"""
        prefix = "We use embeddings from Cedar to initialize Oak. "
        provider = "We train Cedar for 4,321 epochs."
        self.assertEqual(_cells(prefix + provider)["训练轮数"]["status"], "missing")
        self.assertEqual(_cells(provider)["训练轮数"]["value"], "4321 epochs")
        self.assertEqual(
            _cells(prefix + provider.replace("Cedar", "Oak"))["训练轮数"]["value"],
            "4321 epochs",
        )
        for clause in (
            "The auxiliary classifier was trained for 29 epochs.",
            "For comparison, we use more data. This model is trained for 29 epochs.",
            "The external language model uses new data. It was trained for 29 epochs.",
        ):
            with self.subTest(clause=clause):
                result = _cells(clause + " Our model was trained for 41 epochs.")
                self.assertEqual(result["训练轮数"]["value"], "41 epochs")

    def test_language_model_can_be_primary(self) -> None:
        """同一语言建模目标不能在缺少前句时推定属于预训练。"""
        sentence = "We train with a masked language modeling objective for 29 epochs."
        self.assertEqual(_cells(sentence)["训练轮数"]["value"], "29 epochs")
        cells = _cells("We initialize pre-training with public data. " + sentence)
        self.assertEqual(cells["训练轮数"]["status"], "missing")
        self.assertEqual(cells["预训练轮数"]["value"], "29 epochs")

    def test_stage_boundaries(self) -> None:
        """明确的下游微调可定位，未给总量的连续训练不推算。"""
        text = (
            "We pretrain for 31 epochs. We fine-tune the pretrained encoder "
            "for 9 additional epochs."
        )
        cells = _cells(text)
        self.assertEqual(cells["预训练轮数"]["value"], "31 epochs")
        self.assertEqual(cells["训练轮数"]["value"], "9 epochs")
        self.assertEqual(cells["微调轮数"]["value"], "9 epochs")
        for clause in (
            "We train for 18 epochs and then train for 18 epochs.",
            "We train for 18 epochs. We then train for 5 more epochs.",
            "We train for 18 epochs. We continue training for another 7 epochs.",
        ):
            with self.subTest(clause=clause):
                self.assertEqual(_cells(clause)["训练轮数"]["status"], "missing")

    def test_early_stopping_scope(self) -> None:
        """早停窗口属于当前模型时才阻断相邻时长。"""
        start = "Our model was trained for 12 epochs. "
        for rule in (
            "We employ an early stopping mechanism.",
            "We adopted early stopping.",
            "Early stopping with patience of 6 epochs is used.",
            "Training was stopped after 4 consecutive epochs with no improvement.",
        ):
            with self.subTest(rule=rule):
                self.assertEqual(_cells(start + rule)["训练轮数"]["status"], "missing")
        self.assertEqual(
            _cells(start + "We employ early stopping for the baseline.")["训练轮数"][
                "value"
            ],
            "12 epochs",
        )
