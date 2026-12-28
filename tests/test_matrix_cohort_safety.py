"""离线合成论文验证跨分区、划分和模型同分时的矩阵归属。"""

from __future__ import annotations

import sqlite3
import unittest
from contextlib import closing
from typing import Any

from papertrail.project_matrix_auto import extract_fields
from tests import test_project_matrix_workspace as workspace

_TEST = "Dataset B test OA"
_VAL = "Dataset B validation OA"
_HEADER = "| Method | Dataset | Split | Epochs | Test OA (%) |\n"


def _read(text: str, *columns: str) -> dict[str, dict[str, Any]]:
    """提供固定来源标识，便于回查相同原文的偏移量。"""
    return extract_fields(
        [dict(paper_id="p", chunk_id="c", page=2, text=text)], list(columns)
    )


class CohortTests(unittest.TestCase):
    """验证明确条件对指标合并及按划分筛选的约束。"""

    def test_bilingual_partition(self) -> None:
        """行内明确分区时逐项绑定，测试与验证同分也不能合并。"""
        for header, test, val in (
            ("Split", "test", "val"),
            ("分区", "测试集", "验证集"),
        ):
            text = (
                f"| Method | Dataset | {header} | Epochs | OA (%) |\r\n"
                f"| Ours | B | {test} | 40 | 81 |\r\n"
                f"| Ours | B | {val} | 40 | 88 |"
            )
            cells = _read(text, _TEST, _VAL, "split")
            self.assertEqual(cells["split"]["status"], "missing")
            for key, expected in ((_TEST, "81%"), (_VAL, "88%")):
                self.assertEqual(cells[key]["value"], expected)
                head, row = cells[key]["evidence"]
                for item in (head, row):
                    self.assertEqual(text[item["start"] : item["end"]], item["quote"])
                self.assertIn(expected[:-1], row["quote"])
            self.assertEqual(
                _read(text.replace("88", "81"), "OA")["OA"]["status"], "conflict"
            )

    def test_contradiction(self) -> None:
        """显式数据行与列名分区冲突时不输出任一分区候选。"""
        text = _HEADER + "| Ours | B | validation | 40 | 88 |"
        cells = _read(text, _TEST, _VAL, "OA")
        self.assertEqual(cells[_TEST]["status"], "missing")
        self.assertEqual(cells[_VAL]["status"], "missing")
        self.assertEqual(cells["OA"]["status"], "conflict")
        self.assertEqual(len(cells["OA"]["evidence"]), 2)

    def test_distinct_conditions_even_at_equal_score(self) -> None:
        """只有相同条件的重复证据允许合成一个值。"""
        for field, a, b in (
            ("Model", "A", "C"),
            ("骨干网络", "V1", "V2"),
            ("Split", "random split 1", "random split 2"),
            ("Budget", "10", "20"),
            ("Partition", "test", "validation"),
            ("Dataset", "B", "C"),
        ):
            with self.subTest(field=field):
                header = f"| Method | {field} | Epochs | OA (%) |\n"
                row = f"| Ours | {a} | 40 | 88 |\n"
                text = header + row + f"| Ours | {b} | 40 | 88 |\n"
                cell = _read(text, "OA")["OA"]
                self.assertEqual(cell["status"], "conflict")
                self.assertEqual(len(cell["evidence"]), 4)
                self.assertEqual(_read(header + row * 2, "OA")["OA"]["value"], "88%")

    def test_no_guess_on_invalid_rows(self) -> None:
        """不从表外的残片、混合分区或缺失条件的行推断分组。"""
        for text in (
            _HEADER + "| Ours | B | test/val | 40 | 88 |",
            _HEADER + "| Ours | B | 训练/验证 | 40 | 88 |",
            _HEADER + "| Ours | B | not reported | 40 | 88 |",
            _HEADER + "| Ours | B | | 40 | 88 |",
            _HEADER + "| Ours | B | random split 1 | 88 |",
            _HEADER + "| Other | B | random split 1 | 40 | 88 |",
            "| Other | B | random split 1 | 40 | 88 |",
        ):
            with self.subTest(text=text):
                for cell in _read(text, _TEST, "split").values():
                    self.assertEqual(cell["status"], "missing")

    def test_workspace_grouping(self) -> None:
        """三篇同预算论文分组，缓存命中后仍排除正文与表格冲突的一篇。"""
        fixture = workspace.MatrixWorkspaceTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        with closing(sqlite3.connect(fixture.path)) as db, db:
            db.executemany(
                "UPDATE passages SET text=? WHERE paper_id=?",
                [
                    (
                        _HEADER + "| Other | B | random split 2 | 40 | 91 |\n"
                        "| Ours | B | random split 1 | 40 | 88 |",
                        "p",
                    ),
                    (_HEADER + "| Ours | B | random split 2 | 40 | 83 |", "q"),
                    (
                        "We used random split 1.\n"
                        + _HEADER
                        + "| Ours | B | 2 | 40 | 87 |",
                        "r",
                    ),
                ],
            )
        query = f'matrix-auto "{_TEST}"'
        full = fixture.cli(query)
        self.assertIn("划分未确定，禁止合并比较", full)
        self.assertIn("样例丙 | 87%", full)
        self.assertIn("不排名", full)
        for number, title in enumerate(("样例甲", "样例乙"), 1):
            result = fixture.cli(query + f' --split "random split {number}"')
            self.assertIn("复用 6 格", result)
            self.assertIn(title, result)
            self.assertEqual(result.count("样例"), 1)
        result = fixture.cli("matrix-cell r split")
        self.assertIn("冲突", result)
        self.assertIn("random split 1", result)
        self.assertIn("Ours", result)
        self.assertNotIn("Other", fixture.cli("matrix-cell p split"))
