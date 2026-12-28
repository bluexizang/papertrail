"""用合成配置检查训练列的备选证据和终端回查。"""

from __future__ import annotations

import json
import sqlite3
import unittest
from contextlib import closing
from typing import Any
from unittest.mock import patch

from papertrail import project_matrix_auto as extractor
from tests import test_project_matrix_workspace as workspace

_MAIN = "We trained the model for 8 epochs"
_PARAMETERS = "We used a classifier (47 units, dropout 0.3, 87 epochs)"
_COMPARE = "The model was trained for 19 epochs (instead of 8 as for Gamma)"


def _cells(*texts: str) -> dict[str, dict[str, Any]]:
    """构造跨页片段并核对所有非空引文的原始字符区间。"""
    rows = [
        {"paper_id": "a", "chunk_id": str(i), "text": text, "page": i + 1}
        for i, text in enumerate(texts)
    ]
    result = extractor.extract_fields(
        rows, ["训练轮数", "预训练轮数", "微调轮数", "测试集准确率"]
    )
    for cell in result.values():
        for hit in cell["evidence"]:
            original = texts[int(hit["chunk_id"])]
            assert original[hit["start"] : hit["end"]] == hit["quote"]
    return result


class EpochConflictTests(unittest.TestCase):
    """弱证据须同阶段、异值且已有明确时长才能提出冲突。"""

    def test_never_fills_alone(self) -> None:
        """一条或多条备选线索都不能独立填写。"""
        for texts in ((_COMPARE,), (_PARAMETERS,), (_COMPARE, _PARAMETERS)):
            with self.subTest(texts=texts):
                cell = _cells(*texts)["训练轮数"]
                self.assertEqual(cell["status"], "missing")
                self.assertFalse(cell["value"])
                self.assertFalse(cell["evidence"])

    def test_both_anchors_in_either_order(self) -> None:
        """保留原始数字与比较对象，不能拿括号内被否定的数字充当第二个值。"""
        for alternative, value in (
            (_PARAMETERS, "87 epochs"),
            (_COMPARE, "19 epochs"),
            ("A network (batch size 55, 12 epochs) was used", "12 epochs"),
            ("We considered a CNN (256 units, 1,200 epochs)", "1200 epochs"),
        ):
            for texts in ((_MAIN, alternative), (alternative, _MAIN)):
                with self.subTest(texts=texts):
                    data = _cells(*["Context.   " + s + "." for s in texts])
                    cell = data["训练轮数"]
                    self.assertEqual((cell["status"], cell["value"]), ("conflict", ""))
                    first, second = cell["evidence"]
                    self.assertEqual(first["quote"], _MAIN)
                    self.assertEqual(second["quote"], alternative)
                    self.assertEqual(second["value"], value)
                    self.assertEqual(second["role"], "待复核设置")

    def test_equal_counts_and_existing_conflict(self) -> None:
        """同值、已有强冲突和非训练列均不被备选记录改写。"""
        main = _MAIN + ". Test accuracy 91%."
        for text in (
            _PARAMETERS.replace("87", "8"),
            _COMPARE.replace("19", "8").replace("of 8", "of 19"),
        ):
            self.assertEqual(_cells(main, text), _cells(main))
        conflict = main + " We trained for 12 epochs."
        self.assertEqual(_cells(conflict, _PARAMETERS), _cells(conflict))
        self.assertEqual(_cells(main, _COMPARE)["测试集准确率"]["value"], "91%")

    def test_phase_boundaries(self) -> None:
        """未区分阶段的备选设置不能改变明确预训练或微调的读数。"""
        fine = "We fine-tuned the model for 8 epochs"
        pre = "We pretrained for 17 epochs"
        self.assertEqual(_cells(fine, pre, _PARAMETERS), _cells(fine, pre))
        for action, field, main in (
            ("fine-tuned", "微调轮数", fine),
            ("pretrained", "预训练轮数", pre),
        ):
            other = _COMPARE.replace("trained", action)
            self.assertEqual(_cells(_MAIN, other), _cells(_MAIN))
            self.assertEqual(_cells(main, other)[field]["status"], "conflict")

    def test_no_conflict_without_positive_experiment(self) -> None:
        """排除假设、放弃、基线、上游、早停、时间范围和缺少明确参数的语句。"""
        cases = (
            "We rejected a model (batch size 55, 12 epochs)",
            "We used a teacher model (batch size 55, 12 epochs)",
            "We used an external model (batch size 55, 12 epochs)",
            "We used an auxiliary classifier (dropout 0.2, 11 epochs)",
            "We used a frozen encoder (batch size 12, 11 epochs)",
            "We used an ablated model (batch size 12, 11 epochs)",
            "We used a baseline model (batch size 12, 11 epochs)",
            "We used a model (batch size 55, 12 epochs) for initialization",
            "We used a model (batch size 55, 12 epochs) only as an example",
            "A model (batch size 55, 12 epochs) was not used",
            "A model (batch size 55, 12 epochs) was discarded",
            "We didn't use a model (batch size 55, 12 epochs)",
            "We used a model (batch size 55, 12 epochs) with early stopping",
            "We used a model (batch size 55, 12 epochs). We used early stopping",
            "We used a model (batch size 55, up to 12 epochs)",
            "We used a model (batch size 55, 10-12 epochs)",
            "We used a model (batch size 55, 0 epochs)",
            "We used a model (batch size 55, 1.2 epochs)",
            "We used a model (12 epochs)",
            "We used a model (red, 12 epochs)",
            "We used a model (batch size 55, 12 epochs)?",
            "The baseline was trained for 19 epochs (instead of 8 for Alpha)",
            "The model was not trained for 19 epochs (instead of 8 for Alpha)",
            "The model was trained for 19 epochs (instead of 8)",
            "We evaluated for 19 epochs (instead of 8 for Alpha)",
        )
        expected = _cells(_MAIN)
        for case in cases:
            with self.subTest(case=case):
                self.assertEqual(_cells(_MAIN, case), expected)

    def test_cached_cli_detail(self) -> None:
        """重开项目库，直接用缓存坐标读回两段原文，不在缓存复制论文。"""
        fixture = workspace.MatrixWorkspaceTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        with closing(sqlite3.connect(fixture.path)) as db, db:
            db.execute("UPDATE passages SET text=? WHERE chunk_id='c1'", (_MAIN,))
            db.execute("INSERT INTO passages VALUES ('c4','p',4,?)", (_PARAMETERS,))
        self.assertIn("—〔冲突〕", fixture.cli("matrix-auto --papers p 训练轮数"))
        with patch.object(extractor, "extract_fields", side_effect=AssertionError):
            detail = fixture.cli("matrix-cell p 训练轮数")
        for text in (
            _MAIN,
            _PARAMETERS,
            "第 2 页",
            "第 4 页",
            "待复核设置 · 87 epochs",
        ):
            self.assertIn(text, detail)
        with fixture.store._transaction() as db:
            raw = db.execute(
                "SELECT result FROM matrix_cache WHERE field='训练轮数'"
            ).fetchone()[0]
        self.assertNotIn(_PARAMETERS, raw)
        self.assertEqual(len(json.loads(raw)["evidence"]), 2)
