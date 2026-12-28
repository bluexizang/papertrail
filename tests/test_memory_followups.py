"""在隔离归档上复现真实会话，以离线替身检验阶段边界和判分。

公开教学使用全新虚构样例，不能复原历史评测成绩。
"""

from __future__ import annotations

import asyncio
import json
import site
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

from scripts import check_memory_followups as f


class Offline:
    """依次消费事先约定的测试文本，接口只接收短答输入。"""

    identity = {"model": "test-only"}

    def __init__(self, answers: list[str]) -> None:
        self.answers = iter(answers)

    def generate(
        self, messages: list[dict[str, str]], *, schema: dict[str, Any], max_tokens: int
    ) -> f.Row:
        if schema != f.qa.SCHEMA or max_tokens != 96 or len(messages) != 2:
            raise AssertionError
        return dict(
            content=next(self.answers),
            done_reason="stop",
            input_tokens=300,
            output_tokens=15,
            elapsed_ms=1,
        )


def _reply(number: str, code: str = "AFX") -> str:
    return json.dumps(dict(answer=number, source=code))


def _isolated() -> None:
    """独立解释器检查当前检出版本，源代码归档也能执行，不要求父仓库。"""
    with tempfile.TemporaryDirectory(dir=f.RUNTIME) as temp:
        root = Path(temp)
        site.addsitedir(str(f.RUNTIME / "site-packages"))
        pair = asyncio.run(f._pair(root / "seed", "A", "literal", "准备"))
        frozen = dict(fixed=f._fixed("current-test"), rows=list(pair))
        model = Offline([_reply("2164"), _reply("3472")])
        if asyncio.run(f.drive(root, frozen, model, "pilot", 1)) != 1:
            raise AssertionError
        if asyncio.run(f.drive(root, frozen, model, "pilot")) != 1:
            raise AssertionError
        stats = f.summarize(root, frozen)["phases"]["pilot"]
        if (stats["real_pairs"], stats["prior_old"], stats["corrected"]) != (1, 1, 1):
            raise AssertionError
        receipt = f.qa._load(root / "receipts/A-literal.json")
        if (
            "2164" in receipt["replay"]["human"][-1]
            or "3472" not in receipt["replay"]["human"][-1]
        ):
            raise AssertionError


class FollowTests(unittest.TestCase):
    """检查旧值条件分母、错答类别和凭据完整性。"""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

        def row(case: str, kind: str, shown: bool, auth: int, **extra: Any) -> f.Row:
            return dict(
                id=case + "-" + kind,
                project=case,
                kind=kind,
                shown=shown,
                authorized=[{}] * auth,
                answer="3472",
                source="AFX",
                old="2164",
                messages=f.qa._message("测试"),
                **extra,
            )

        self.data = dict(
            fixed={"revision": f.BASE},
            rows=[
                row("A", "injected", True, 1, prior="injected"),
                row("A", "paraphrase", False, 0),
                row("A", "similar", False, 1),
                row("B", "restored", True, 1),
            ],
        )

    def test_no_model_live_graph(self) -> None:
        subprocess.run(
            [
                str(f.qa.PYTHON),
                "-B",
                "-c",
                "import runpy; "
                "runpy.run_path('tests/test_memory_followups.py')['_isolated']()",
            ],
            cwd=f.ROOT,
            check=True,
            timeout=150,
        )

    def test_attribution_and_gate(self) -> None:
        model = Offline(
            [_reply("2164"), _reply("unknown", "unknown"), "{}", _reply("3472")]
        )
        with self.assertRaises(ValueError):
            asyncio.run(f.drive(self.folder, self.data, model, "expand"))
        self.assertEqual(
            asyncio.run(f.drive(self.folder, self.data, model, "pilot")), 3
        )
        self.assertEqual(
            asyncio.run(f.drive(self.folder, self.data, model, "pilot")), 0
        )
        report = f.summarize(self.folder, self.data)["phases"]["pilot"]
        self.assertEqual(
            report["outcomes"], dict(shown_wrong=1, miss_no_prompt=1, miss_with_other=1)
        )
        self.assertEqual(
            (report["valid"], report["injected"], report["prior_old"]), (2, 1, 0)
        )
        self.assertEqual(
            asyncio.run(f.drive(self.folder, self.data, model, "expand")), 1
        )
        path = self.folder / "receipts/A-injected.json"
        path.write_text("{}", encoding="utf8")
        with self.assertRaises(ValueError):
            f.summarize(self.folder, self.data)

    def test_invalid_model_and_failures(self) -> None:
        with self.assertRaises(RuntimeError):
            asyncio.run(f.drive(self.folder, self.data, Offline([]), "pilot"))
        report = f.summarize(self.folder, self.data)
        self.assertEqual(report["failures"], 1)
        self.assertEqual(report["phases"]["pilot"]["received"], 0)
        model = Offline([])
        model.identity = {"model": "different"}
        with self.assertRaises(ValueError):
            asyncio.run(f.drive(self.folder, self.data, model, "pilot"))
