"""用临时索引验证单格复核的原文、授权、开销和写入边界。"""

from __future__ import annotations

import sqlite3
import unittest
from contextlib import closing
from unittest.mock import patch

from papertrail import project_matrix_auto, project_matrix_context
from tests import test_project_matrix_workspace as workspace

_CELL = "matrix-cell p 训练轮数"
_CONTEXT = _CELL + " --context"


def _commands(output: str) -> list[str]:
    """只取终端实际输出的带版本选区命令。"""
    return [
        line[9:]
        for line in output.splitlines()
        if line.startswith("/project study open ")
    ]


class MatrixContextTests(unittest.TestCase):
    """普通查看与主动核对共享同一项目和索引。"""

    def setUp(self) -> None:
        """复用合成索引，每条命令重开连接。"""
        fixture = workspace.MatrixWorkspaceTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.fixture = fixture
        self.cli = fixture.cli

    def replace(self, *parts: str) -> None:
        """倒序插入片段，让阅读顺序依赖页码而非插入顺序。"""
        with closing(sqlite3.connect(self.fixture.path)) as db, db:
            db.execute("DELETE FROM passages WHERE paper_id='p'")
            db.executemany(
                "INSERT INTO passages VALUES (?, 'p', ?, ?)",
                [
                    (f"part-{i}", i, text)
                    for i, text in reversed(list(enumerate(parts, 1)))
                ],
            )

    def cache(self) -> list[tuple[object, ...]]:
        """对比缓存所有列，避免预览覆盖普通候选。"""
        with self.fixture.store._transaction() as db:
            return [tuple(row) for row in db.execute("SELECT * FROM matrix_cache")]

    def test_opt_in_read_only(self) -> None:
        """冷查不写缓存，热查不重算，普通路径不扫描线索。"""
        self.replace("We trained for 40 epochs.", "We explored two types of models.")
        self.assertIn("所有模型", self.cli(_CONTEXT))
        self.assertEqual(self.cache(), [])
        with patch.object(project_matrix_context, "_hints", side_effect=AssertionError):
            before = self.cli(_CELL)
        cached = self.cache()
        self.assertTrue(cached)
        with patch.object(
            project_matrix_auto, "extract_fields", side_effect=AssertionError
        ):
            self.assertIn("所有模型", self.cli(_CONTEXT))
            self.assertEqual(before, self.cli(_CELL))
        self.assertEqual(cached, self.cache())

    def test_time_is_not_duration(self) -> None:
        """时点线索不能填值，中文字符和非基本平面字符按字符定位。"""
        quote = "We report results after 40 epochs"
        self.replace("图📚。  " + quote + ".")
        result = self.cli(_CONTEXT)
        self.assertIn("missing · 依据 0 条", result)
        self.assertIn("报告时点可能", result)
        (command,) = _commands(result)
        self.assertIn("│ " + quote, self.cli(command))
        self.assertNotIn(quote, self.cli(_CELL))

    def test_scope_thread_and_index(self) -> None:
        """限制范围、不同会话及另一片段变化均使旧命令不可用。"""
        self.replace(
            "We trained for 40 epochs.", "Training stops when accuracy decreases."
        )
        result = self.cli(_CONTEXT, allowed=["p"])
        self.assertIn("停止条件", result)
        original, extra = _commands(result)
        for command in (_CONTEXT, original, extra):
            with self.assertRaisesRegex(ValueError, "范围"):
                self.cli(command, allowed=["q"])
        self.assertIn("Training stops", self.cli(extra))
        for thread in ("two", "other"):
            with self.assertRaisesRegex(ValueError, "已变化"):
                self.cli(extra, thread)
        self.replace(
            "We trained for 42 epochs.", "Training stops when accuracy decreases."
        )
        with self.assertRaisesRegex(ValueError, "已变化"):
            self.cli(extra)

    def test_manual_version(self) -> None:
        """人工版本保留，索引变化后不展示失效人工值。"""
        self.cli(self.fixture.confirm(self.cli(self.fixture.edit)))
        self.assertIn("人工 v1 · 二十轮", self.cli(_CONTEXT))
        self.replace("训练 50 轮。")
        result = self.cli(_CONTEXT)
        self.assertIn("待复核", result)
        self.assertNotIn("二十轮", result)
        self.assertIn("人工 v1", self.cli(_CELL))

    def test_same_sentence_conflict(self) -> None:
        """两个候选共用一处原文时，保留两个值且只回读一次。"""
        self.replace("We trained model A for 40 epochs and model B for 20 epochs.")
        result = self.cli(_CONTEXT)
        self.assertIn("conflict · 依据 2 条", result)
        self.assertIn("40 epochs / 20 epochs", result)
        self.assertEqual(len(_commands(result)), 1)
        self.assertEqual(
            len(_commands(self.cli("matrix-cell q 训练轮数 --context"))), 2
        )

    def test_bounded_cues(self) -> None:
        """每类只取第一条，预览限长，精读仍能核对句尾。"""
        long = "We explored two types of models, " + "example " * 60 + "end"
        self.replace(
            "We trained for 40 epochs.",
            long + ".",
            "We explored two models.",
            "Training stops when accuracy decreases.",
            "Results after 10 epochs.",
        )
        result = self.cli(_CONTEXT)
        self.assertNotIn("end", result)
        self.assertLessEqual(max(map(len, result.splitlines())), 256)
        self.assertEqual(len(_commands(result)), 4)
        self.assertIn(long, self.cli(_commands(result)[1]))

    def test_limits_and_question(self) -> None:
        """不展示问句、截断的残句和不支持的栏目。"""
        self.replace(
            "Results after 5 epochs?", "x" * 199990 + " Results after 4 epochs."
        )
        result = self.cli(_CONTEXT)
        self.assertIn("20 万", result)
        self.assertFalse(_commands(result))
        for command in (
            "matrix-cell p OA --context",
            _CONTEXT + " 2",
            _CELL + " 0 --context",
            _CONTEXT + " --context",
        ):
            with self.assertRaises(ValueError):
                self.cli(command)
        self.replace("x" * 1_000_001)
        with self.assertRaisesRegex(ValueError, "字符上限"):
            self.cli(_CONTEXT)

    def test_bad_index(self) -> None:
        """拒绝控制符、非文本和重复定位，不生成无法重开的精读命令。"""
        for invalid in ("\x1b[31m", "\u202e", "\u2068", "\u2028"):
            self.replace("Results after 3 epochs." + invalid)
            with self.assertRaisesRegex(ValueError, "控制符"):
                self.cli(_CONTEXT)
        self.replace("训练 10 轮。", "训练 20 轮。")
        with closing(sqlite3.connect(self.fixture.path)) as db, db:
            db.execute("UPDATE passages SET chunk_id='same' WHERE paper_id='p'")
        with self.assertRaisesRegex(ValueError, "定位"):
            self.cli(_CONTEXT)
        with closing(sqlite3.connect(self.fixture.path)) as db, db:
            db.execute(
                "UPDATE passages SET text=X'FF',chunk_id=rowid WHERE paper_id='p'"
            )
        with self.assertRaisesRegex(ValueError, "文本异常"):
            self.cli(_CONTEXT)

    def test_long_identifier_and_edit(self) -> None:
        """最长合法论文编号和人工值同时出现时也能安全回读。"""
        paper = "p" * 128
        with closing(sqlite3.connect(self.fixture.path)) as db, db:
            db.execute("UPDATE papers SET paper_id=? WHERE paper_id='p'", (paper,))
            db.execute("UPDATE passages SET paper_id=? WHERE paper_id='p'", (paper,))
        edit = self.fixture.edit.replace(" p ", f" {paper} ").replace(
            "二十轮", "甲" * 150
        )
        self.cli(self.fixture.confirm(self.cli(edit)))
        result = self.cli(f"matrix-cell {paper} 训练轮数 --context")
        self.assertLessEqual(max(map(len, result.splitlines())), 256)
        self.assertIn("训练 20 轮", self.cli(_commands(result)[0]))

    def test_stage_and_weak_role(self) -> None:
        """跨阶段分列复核，弱证据角色不应被重写为确定训练量。"""
        self.replace("We pretrained for 40 epochs.", "We fine-tuned for 20 epochs.")
        for field, duration in (("预训练轮数", 40), ("微调轮数", 20), ("训练轮数", 20)):
            result = self.cli(f"matrix-cell p {field} --context")
            (command,) = _commands(result)
            self.assertIn(f"{duration} epochs", self.cli(command))
        self.replace(
            "We trained the model for 8 epochs.",
            "We used a classifier (47 units, dropout 0.3, 87 epochs).",
        )
        self.assertIn("待复核设置 · 87 epochs", self.cli(_CONTEXT))

    def test_pagination(self) -> None:
        """证据跨页时保留复核选项，额外线索不重复。"""
        self.replace(*(f"训练 {i} 轮。" for i in range(1, 10)))
        first = self.cli(_CONTEXT)
        self.assertEqual(len(_commands(first)), 8)
        (next_page,) = [s[9:] for s in first.splitlines() if s.endswith("2 --context")]
        second = self.cli(next_page)
        self.assertEqual(len(_commands(second)), 1)
        self.assertIn("训练 9 轮", second)
        with self.assertRaisesRegex(ValueError, "页码"):
            self.cli(_CELL + " 3 --context")
