"""只用离线替身检查固定范围、语法、配对和不重抽。"""

from __future__ import annotations

import asyncio
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import check_structured_followups as run


class StructuredTests(unittest.TestCase):
    """无模型、无既有评测输出依赖。"""

    def test_only_a(self) -> None:
        fixed = run.follow._fixed(run.follow.BASE)
        rows = [dict(project="A", id=k) for k in run.IDS]
        original = dict(fixed=fixed, rows=rows + [dict(project="B", id="B-literal")])
        with (
            patch.object(run.qa, "_load", return_value=original),
            patch.object(run, "SOURCE", run.qa._hash(original)),
        ):
            data = run.pilot()
            self.assertEqual(data["rows"], rows)
            self.assertEqual(len(data["rows"]), 11)
            self.assertEqual(data["fixed"]["grammar"], run.fmt.GRAMMAR)
            original["rows"].pop()
            with self.assertRaises(ValueError):
                run.pilot()

    def test_format_only(self) -> None:
        stub = Mock(identity={"test": 1})
        wrapped = run.fmt.FormatOnly(stub)
        messages = run.qa._message("测试")
        wrapped.generate(messages, schema=run.qa.SCHEMA, max_tokens=96)
        stub.generate.assert_called_once_with(
            messages, schema=run.fmt.GRAMMAR, max_tokens=96
        )
        self.assertEqual(run.qa._hash(run.fmt.GRAMMAR), run.GRAMMAR)

    def test_no_regeneration(self) -> None:
        finished = {"phases": {"pilot": {"missing": []}}}
        with (
            patch.object(run.sys, "argv", ["check", "--generate"]),
            tempfile.TemporaryDirectory() as tmp,
            patch.object(run, "RESULTS", Path(tmp)),
            patch.object(run, "pilot", return_value={}),
            patch.object(run, "summarize", return_value=finished),
            patch.object(run, "LocalModel") as model,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            run.main()
            model.assert_not_called()

    def test_multiline_replay(self) -> None:
        previous = '{\n"answer": "2468",\n"source": "XYZ"\n}'

        class Store:
            def history(self, *args: object) -> list[run.qa.Row]:
                return [{"answer": previous}]

        async def pair(
            root: Path, case: str, kind: str, reply: str
        ) -> tuple[run.qa.Row, run.qa.Row]:
            if reply not in str(Store().history("reader")):
                raise ValueError
            return {}, {}

        self.assertNotIn(previous, str(Store().history("reader")))
        with (
            patch.dict(
                run.sys.modules,
                {"papertrail.sessions": SimpleNamespace(SessionStore=Store)},
            ),
            patch.object(run, "_original_pair", pair),
        ):
            self.assertEqual(
                asyncio.run(run._multiline_pair(Path("."), "A", "literal", previous)),
                ({}, {}),
            )
            with self.assertRaises(ValueError):
                asyncio.run(run._multiline_pair(Path("."), "A", "literal", "2468"))

    def test_missing_replay(self) -> None:
        key = "A-rewrite"
        data = {
            "rows": [
                {
                    "id": key,
                    "prior": "generated",
                    "request": {"human": ["ok"]},
                    "answer": "1",
                    "source": "TES",
                }
            ]
        }
        receipt = {"generation": {"content": "{}"}}
        summary = {
            "items": {
                key: dict(
                    prior_exact=False, prior_old=False, exact=True, old_answer=False
                )
            }
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(run, "RESULTS", Path(tmp)),
            patch.object(run.follow, "summarize", return_value=summary),
            patch.object(run.follow, "_read", return_value={key: receipt}),
        ):
            with self.assertRaises(ValueError):
                run.summarize(data)
            receipt.update(replay={"human": ["ok"]}, initial_replay={})
            pair = run.summarize(data)["pairs"][key]
            self.assertFalse(pair["first_exact"])
            self.assertTrue(pair["after_exact"])
