"""同值跨阶段与同篇不同停止条件的离线反例。"""

from __future__ import annotations

import sqlite3
import unittest
from contextlib import closing
from typing import Any
from unittest.mock import patch

from papertrail import project_matrix_auto as extractor
from tests import test_project_matrix_workspace as workspace

_FIXED = "We trained the quartz network for 14 epochs."
_STOP = (
    "The amber network is trained with SGD. "
    "Training stops when validation loss plateaus."
)
_TUNE = "We fine-tuned the classifier for 14 epochs."


def _cells(*texts: str) -> dict[str, dict[str, Any]]:
    """每个输入为一个独立片段，所有证据逐字回切且不暴露匹配元数据。"""
    parts = [
        {"paper_id": "p", "chunk_id": str(i), "text": text}
        for i, text in enumerate(texts)
    ]
    result = extractor.extract_fields(
        parts, ["训练轮数", "微调轮数", "预训练轮数", "测试集准确率"]
    )
    for cell in result.values():
        for hit in cell["evidence"]:
            text = texts[int(hit["chunk_id"])]
            assert text[hit["start"] : hit["end"]] == hit["quote"]
            assert not any(key.startswith("_") for key in hit)
    return result


class EpochStageTests(unittest.TestCase):
    """只在证据能说明阶段或配置有别时撤销统一值。"""

    def test_same_duration_distinct_objects(self) -> None:
        """换序、换对象和被动语态均不让同值覆盖不同训练对象。"""
        for train in ("We trained the encoder for 14 epochs.", _FIXED):
            for tune in (_TUNE, "Our decoder is fine-tuned for 14 epochs."):
                for parts in ((train, tune), (tune, train)):
                    with self.subTest(parts=parts):
                        cells = _cells(*parts)
                        cell = cells["训练轮数"]
                        self.assertEqual(
                            (cell["status"], cell["value"]), ("conflict", "")
                        )
                        self.assertEqual(len(cell["evidence"]), 2)
                        self.assertEqual(cells["微调轮数"]["value"], "14 epochs")

    def test_explicit_sequence(self) -> None:
        """同句先训练再微调，即使同对象也不能将两次相加或取一次。"""
        for text in (
            "We trained the encoder for 8 epochs and then "
            "fine-tuned the encoder for 8 epochs.",
            "训练 20 轮，然后微调 20 轮。",
        ):
            with self.subTest(text=text):
                cells = _cells(text)
                self.assertEqual(cells["训练轮数"]["status"], "conflict")
                self.assertEqual(cells["微调轮数"]["status"], "found")

    def test_compatible_restatements(self) -> None:
        """同对象复述、泛指、同阶段同值与预训练分列保持原判。"""
        for parts in (
            (_FIXED, _FIXED),
            (_FIXED, _FIXED.replace("trained", "fine-tuned")),
            (_FIXED, "We fine-tuned the model for 14 epochs."),
            (_FIXED, _FIXED.replace("quartz", "amber")),
            ("We pretrained for 14 epochs.", _TUNE),
            (_FIXED, "We pretrained for 14 epochs and then fine-tuned for 14 epochs."),
            ("The baseline was trained for 14 epochs.", _TUNE),
        ):
            with self.subTest(parts=parts):
                self.assertEqual(_cells(*parts)["训练轮数"]["value"], "14 epochs")
        self.assertEqual(
            _cells("We pretrained for 8 epochs.", _TUNE)["预训练轮数"]["value"],
            "8 epochs",
        )

    def test_different_stopping_policies(self) -> None:
        """验证停止只有在同篇另有明确异对象固定设置时才形成冲突。"""
        scheduled = _STOP.replace(
            "Training stops",
            "The learning rate starts at 0.2; we halve the learning rate "
            "every 4 epochs. Training stops",
        )
        for stop in (_STOP, scheduled, _STOP.rstrip(".")):
            with self.subTest(stop=stop):
                self.assertEqual(_cells(stop)["训练轮数"]["status"], "missing")
                cells = _cells(stop, _FIXED, "Test accuracy was 71%.")
                self.assertEqual(cells["测试集准确率"]["value"], "71%")
                cell = cells["训练轮数"]
                self.assertEqual(cell["status"], "conflict")
                self.assertEqual(cell["evidence"][1]["role"], "按验证表现停止")
                self.assertEqual(cell["evidence"][1]["quote"], stop.rstrip("."))

    def test_schedule_is_not_termination(self) -> None:
        """调度、假设、基线、换主体及未定对象均不构成停止依据。"""
        for text in (
            _STOP.replace("Training stops", "The learning rate decreases"),
            _STOP.replace("Training stops", "Training may stop"),
            _STOP.replace("amber", "baseline"),
            _STOP.replace("amber", "quartz"),
            _STOP.replace("amber network", "model"),
            _STOP.replace("trained", "pretrained"),
            _STOP.replace("SGD.", "SGD. We switch to another network."),
            _STOP.replace("validation loss plateaus", "the clock expires"),
            _STOP.replace("plateaus.", "plateaus?"),
        ):
            with self.subTest(text=text):
                self.assertEqual(_cells(_FIXED, text), _cells(_FIXED))
        self.assertEqual(_cells(_TUNE, _STOP), _cells(_TUNE))

    def test_cached_review_and_edit(self) -> None:
        """真实命令重开缓存、回读停止依据，人工修订优先且冲突可回查。"""
        fixture = workspace.MatrixWorkspaceTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        with closing(sqlite3.connect(fixture.path)) as db, db:
            db.execute("UPDATE passages SET text=? WHERE chunk_id='c1'", (_FIXED,))
            db.execute("INSERT INTO passages VALUES ('c4','p',4,?)", (_STOP,))
        command = "matrix-auto --papers p 训练轮数"
        self.assertIn("—〔冲突〕", fixture.cli(command))
        with patch.object(extractor, "extract_fields", side_effect=AssertionError):
            detail = fixture.cli("matrix-cell p 训练轮数")
            self.assertIn("按验证表现停止", detail)
            self.assertIn(_STOP.rstrip("."), detail)
            with self.assertRaises(ValueError):
                fixture.cli("matrix-cell p 训练轮数", allowed=["q"])
        preview = fixture.cli(
            'matrix-edit p 训练轮数 1 "14 epochs" "仅石英网络 14 轮" "限定对象"'
        )
        fixture.cli(fixture.confirm(preview))
        self.assertIn("仅石英网络 14 轮〔人工 v1〕", fixture.cli(command))
        self.assertIn("机器提取 conflict", fixture.cli("matrix-cell p 训练轮数"))
