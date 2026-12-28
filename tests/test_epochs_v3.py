"""离线核对第三批评测的配对、锚点、计数和封存，测试不调用产品。"""

from __future__ import annotations

import hashlib
import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import evaluate_epochs_v3 as ev


def _row(
    key: str,
    expected: int | None,
    status: str,
    exact: bool = False,
    anchored: bool = False,
) -> ev.Row:
    """构造与首版评分器输出一致的最小记录。"""
    return dict(
        paper_id=key, expected=expected, status=status, exact=exact, anchored=anchored
    )


class EvaluationTests(unittest.TestCase):
    """在不接触论文和模型的条件下复核判据。"""

    def test_distinct_errors(self) -> None:
        """已填错值、无证据和弃答要分别计数。"""
        rows = [
            _row("a", 3, "found", True, True),
            _row("b", 2, "found", True),
            _row("c", 2, "found"),
            _row("d", None, "found"),
            _row("e", 3, "conflict"),
            _row("f", 4, "missing"),
            _row("g", None, "unsupported"),
        ]
        result = ev.summarize(rows)
        self.assertEqual(result["anchored_precision"], 1 / 4)
        self.assertEqual(result["anchored_recall"], 1 / 5)
        self.assertEqual(result["missed"], 2)
        for key in ("false_fill", "unanchored", "wrong_value"):
            self.assertEqual(result[key], 1)

    def test_preregistered_gate_and_order(self) -> None:
        """无定义分母、平局和更多误填均不能称改进。"""
        none = [_row("a", 2, "missing"), _row("b", None, "missing")]
        yes = [_row("a", 2, "found", True, True), none[1]]
        self.assertFalse(ev.comparison(none, yes)["improved"])
        wrong = [_row("a", 2, "found"), none[1]]
        self.assertTrue(ev.comparison(wrong, yes)["improved"])
        self.assertFalse(ev.comparison(yes, yes)["improved"])
        self.assertFalse(
            ev.comparison(wrong, [yes[0], _row("b", None, "found")])["improved"]
        )
        with self.assertRaises(ValueError):
            ev.comparison(yes, list(reversed(yes)))

    def test_supplementary_anchor_must_match_uniquely(self) -> None:
        """相同数值的另一个字符位置不得冒充接受锚点。"""
        ref = dict(chunk_id="x", span=[2, 9], number=2)
        peer = dict(
            paper_id="p", category="fixed", expected=2, accepted=[], supplementary=[ref]
        )
        row = dict(peer, anchors=[ref], accepted=[0])
        ev._check_second(row, peer, 0)
        with self.assertRaises(ValueError):
            ev._check_second(dict(row, anchors=[ref, ref]), peer, 0)
        with self.assertRaises(ValueError):
            ev._check_second(row, dict(peer, supplementary=[dict(ref, span=[3, 9])]), 0)

    def test_sensitivity_preserves_outputs(self) -> None:
        """变更判读不改变已有状态、数值和原始记录。"""
        rows = [
            dict(_row(ev.DISPUTED, 2, "found"), numbers=["1"]),
            _row("p", 2, "missing"),
        ]
        copy = deepcopy(rows)
        alternate = ev.sensitivity(rows)
        self.assertEqual(rows, copy)
        self.assertEqual(alternate[0]["numbers"], ["1"])
        self.assertEqual(alternate[1], rows[1])
        self.assertEqual(ev.summarize(alternate)["false_fill"], 1)
        self.assertEqual(ev.summarize(rows)["wrong_value"], 1)

    def test_exclusive_and_sealed(self) -> None:
        """缺本地结果时只读封存内容，原始文件冲突必须报错。"""
        # 测试也在没有 .git 的源码快照中运行。只替换读取历史模块的返回值，
        # 模块不一致时必须拒绝，真实版本由独立报告核验命令检查。
        record = {
            "commit": ev.FIRST,
            "blob": ev.BLOBS[ev.FIRST],
            "fixture": ev.FINAL,
            "inputs": ev.v3.INPUTS,
            "module_sha256": hashlib.sha256(b"original").hexdigest(),
            "result": {"details": [_row("demo", 3, "found", True, True)]},
        }
        content = ev._dump({"runs": [record]})
        with (
            TemporaryDirectory() as folder,
            patch.object(ev, "WORK", Path(folder)),
            patch.object(ev, "REPORT", Path(folder) / "sealed.json"),
            patch.object(ev, "FIRST_REPORT", hashlib.sha256(content).hexdigest()),
        ):
            ev._once(ev.REPORT, content)
            with patch.object(ev, "_git", return_value=b"original") as git:
                run = ev.obtain(ev.FIRST, True)
                self.assertEqual(run, record)
                git.assert_called_once_with("show", f"{ev.FIRST}:{ev.MODULE}")
            with patch.object(ev, "FIRST_REPORT", "0" * 64):
                with self.assertRaisesRegex(ValueError, "指纹变化"):
                    ev.obtain(ev.FIRST, True)
            with patch.object(ev, "_git", return_value=b"changed"):
                with self.assertRaisesRegex(ValueError, "版本或输入"):
                    ev.obtain(ev.FIRST, True)
            path = Path(folder) / f"{ev.FIRST}.json"
            ev._once(path, b"corrupt")
            with self.assertRaises(FileExistsError):
                ev._once(path, ev._dump(run))
            with self.assertRaisesRegex(ValueError, "本机原始文件"):
                ev.obtain(ev.FIRST, True)
            self.assertEqual(path.read_bytes(), b"corrupt")

    @unittest.skipUnless(ev.REPORT.exists(), "未提供训练轮数第三组逐篇封存报告")
    def test_archive_recomputed_without_full_text(self) -> None:
        """核验现有报告的两路逐篇数据及裁决敏感性。"""
        data = ev.REPORT.read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(data).hexdigest(), ev.FIRST_REPORT)
        report = json.loads(data)
        runs = report["runs"]
        self.assertEqual([r["commit"] for r in runs], list(ev.BLOBS))
        before, after = [r["result"]["details"] for r in runs]
        for details in (before, after):
            self.assertEqual(len({d["paper_id"] for d in details}), 48)
            for row in details:
                self.assertEqual(
                    set(row),
                    {
                        "paper_id",
                        "expected",
                        "category",
                        "status",
                        "numbers",
                        "exact",
                        "anchored",
                    },
                )
        self.assertEqual(ev.comparison(before, after), report["primary"])
        self.assertEqual(
            ev.comparison(ev.sensitivity(before), ev.sensitivity(after)),
            report["first_rater"],
        )
