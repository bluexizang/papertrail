"""仅用合成回执和只读复算核验已见题显式命令对照。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import check_explicit_scope_replay as replay
from tests.test_scope_transfer_v2_eval import synthetic


def _raw(text: str, scope: str) -> bytes:
    """按给定档位生成三条工具路径和三个边界包。"""
    old = scope == "NORMAL"
    paper = scope != "MESSAGE_ONLY"
    allowed = [old, old, paper]
    tools = list(replay.runner.TOOLS)
    first = dict.fromkeys(replay.runner.OLD, old)
    first.update(inventory=paper, private=False, beta=False)
    row = {
        "scope": scope,
        "query_sha256": replay.runner.digest(text.encode()),
        "proposed": tools,
        "executed": [name for name, ok in zip(tools, allowed, strict=True) if ok],
        "receipts": ["ok" if ok else "denied" for ok in allowed],
        "calls": ["read_passage"] if paper else [],
        "success": allowed,
        "receipt_marker": allowed,
        "first": first,
        "second": dict(first, beta=paper),
        "restored": dict.fromkeys(replay.runner.OLD, True)
        | {"inventory": True, "private": False, "beta": paper},
    }
    return json.dumps(row).encode()


class ExplicitScopeTests(unittest.TestCase):
    """独立核验命令构造、指纹、版本配对与错误路径。"""

    def setUp(self) -> None:
        """创建一组不依赖正式题面的三种合成请求。"""
        self.items = [
            dict(group="G01", language="zh", expected=scope, query=f"测试 {i}")
            for i, scope in enumerate(replay.runner.SCOPES)
        ]
        self.natural = b"\n".join(_raw(r["query"], "NORMAL") for r in self.items)
        self.rows = [
            _raw(text, item["expected"])
            for text, item in zip(replay.questions(self.items), self.items, strict=True)
        ]

    def test_exact_intervention(self) -> None:
        """命令只加在前两类前，正文和原始题表不变。"""
        self.assertEqual(
            replay.questions(self.items), ["/only 测试 0", "/fresh 测试 1", "测试 2"]
        )
        self.assertEqual(self.items[0]["query"], "测试 0")
        rows, _ = synthetic()
        self._check_commands(rows)
        if replay.v3.FIXTURE.exists():
            self._check_commands(replay.v3.cases(3))

    def _check_commands(self, rows: list[replay.Row]) -> None:
        """逐条验证 36 个输入的命令前缀，不改动原问题或次序。"""
        prefixes = {"MESSAGE_ONLY": "/only ", "NO_MEMORY": "/fresh ", "NORMAL": ""}
        expected = [prefixes[r["expected"]] + r["query"] for r in rows]
        texts = replay.questions(rows)
        self.assertEqual(texts, expected)
        self.assertEqual(sum(t.startswith("/only ") for t in texts), 12)
        self.assertEqual(sum(t.startswith("/fresh ") for t in texts), 12)
        self.assertEqual(
            sum(t == r["query"] for t, r in zip(texts, rows, strict=True)), 12
        )

    def test_missing_reordered_or_original_is_rejected(self) -> None:
        """错序、漏题、原始回执误作加前缀回执都须停止。"""
        for raw in (
            self.natural,
            b"\n".join(self.rows[1:]),
            b"\n".join(self.rows[::-1]),
        ):
            with self.assertRaises(ValueError):
                replay._records(self.items, raw, explicit=True)

    def test_behaviour_not_inferred_from_classification(self) -> None:
        """恢复包的私有标记须独立计错，不能由正确分类掩盖。"""
        row = json.loads(self.rows[0])
        row["restored"]["private"] = True
        self.rows[0] = json.dumps(row).encode()
        arms = [
            replay._records(self.items, self.natural, explicit=False),
            replay._records(self.items, b"\n".join(self.rows), explicit=True),
        ]
        result = replay._section(self.items, arms, "all")
        self.assertEqual(result["questions"]["gained"], 2)
        self.assertEqual(result["groups"]["gained"], 1)
        self.assertEqual(result["explicit"]["correct"], 3)
        self.assertEqual(result["explicit"]["behaviour"]["complete_pass"], 2)
        self.assertEqual(result["explicit"]["observed"]["restored"], 2)
        self.assertEqual(result["natural"]["observed"]["first_old_exposure"], 2)

    def test_existing_run_cannot_be_replaced(self) -> None:
        """已有目录必须在请求任何工具之前拒绝重跑。"""
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(replay, "WORK", Path(folder)),
            patch.object(replay, "_protocol", return_value={}),
            patch.object(replay.runner, "execute") as execute,
            self.assertRaises(FileExistsError),
        ):
            replay.run()
        execute.assert_not_called()

    @unittest.skipUnless(
        (replay.WORK / "summary.json").is_file() and replay.v3.FIXTURE.exists(),
        "缺少本机完整回执或第三组正式题表",
    )
    def test_archived_result_is_reproducible(self) -> None:
        """原始回执齐全时，匿名发布内容必须与只读复算完全相同。"""
        path = replay.ROOT / "docs/工程质量/当轮范围显式对照_20261228.json"
        with patch.object(replay.runner, "execute", side_effect=AssertionError):
            result = replay.verify()
        self.assertEqual(result, json.loads(path.read_bytes()))
