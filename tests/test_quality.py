"""工程审查发现的真实边界：故障降级、协议返回和评测恢复。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from evaluation.live import BudgetedModel
from evaluation.metrics import retrieval_scores
from evaluation.runner import append_row, read_rows
from papertrail.config import ROOT, Settings
from papertrail.library import PaperLibrary
from papertrail.mcp_client import LibraryClient
from tests.helpers import FakeEmbedder


class QualityRegressionTests(unittest.IsolatedAsyncioTestCase):
    """仅用合成资料复现故障，不调用云服务。"""

    async def test_mcp_rejects_non_object_structured_response(self) -> None:
        session = SimpleNamespace(
            call_tool=AsyncMock(
                return_value=SimpleNamespace(
                    isError=False, structuredContent=["invalid"], content=[]
                )
            )
        )
        with self.assertRaises(ValueError):
            await LibraryClient(session, 1).call("read_paper", {})

    async def test_live_budget_blocks_before_api_and_keeps_unknown_reservation(
        self,
    ) -> None:
        from langchain_core.messages import HumanMessage

        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as directory:
            inner = SimpleNamespace(ainvoke=AsyncMock())
            ledger = {
                "path": str(Path(directory) / "ledger.json"),
                "token_budget": 1,
                "cost_budget": 0.5,
                "requests": [],
            }
            model = BudgetedModel(inner, ledger)
            with self.assertRaises(RuntimeError):
                await model.ainvoke([HumanMessage(content="test")])
            inner.ainvoke.assert_not_awaited()
            ledger["token_budget"] = 100000
            model.reserve([HumanMessage(content="test")])
            with self.assertRaises(RuntimeError):
                model.reserve([HumanMessage(content="test again")])
            saved = json.loads(Path(ledger["path"]).read_text("utf-8"))
            self.assertEqual(saved["requests"][0]["usage_status"], "unknown")

    def test_auto_search_recovers_from_vector_timeout_without_losing_scope(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as directory:
            root = Path(directory)
            library = PaperLibrary(
                Settings(data_dir=root / "data", embedding_dimensions=4), FakeEmbedder()
            )
            try:
                source = root / "source.txt"
                source.write_text("alignment with source supervision", encoding="utf-8")
                paper = library.ingest(source)["paper_id"]
                with patch.object(
                    library, "_vectors", side_effect=TimeoutError("injected")
                ):
                    result = library.search("alignment", [paper])
                    self.assertEqual(result["mode"], "keyword")
                    self.assertEqual(result["matches"][0]["paper_id"], paper)
                    self.assertEqual(
                        result["diagnostics"]["fallback"]["error_type"], "TimeoutError"
                    )
                    with self.assertRaises(TimeoutError):
                        library.search("alignment", [paper], mode="dense")
            finally:
                library.close()

    def test_retrieval_requires_all_distinct_evidence_and_keeps_unknowns(self) -> None:
        gold = [{"paper_id": "a", "text": "first"}, {"paper_id": "b", "text": "second"}]
        score = retrieval_scores(gold, [{"paper_id": "a", "text": "first"}], 5, 2)
        self.assertEqual(score["recall"], 0.5)
        self.assertEqual(score["all_evidence"], 0)
        self.assertEqual(score["precision"], 0.2)
        self.assertIsNone(retrieval_scores([], [], 5)["recall"])
        self.assertEqual(retrieval_scores(gold, [], 5, 2)["mrr"], 0)

    def test_resume_preserves_incomplete_tail_and_retains_failures(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as directory:
            path = Path(directory) / "results.jsonl"
            append_row(path, {"key": "failed-case", "status": "failed"})
            with path.open("ab") as stream:
                stream.write(b'{"interrupted":')
            rows = read_rows(path)
            self.assertEqual(rows[0]["status"], "failed")
            self.assertEqual(len(list(path.parent.glob("interrupted-tail-*.bin"))), 1)
            append_row(path, {"key": "next", "status": "completed"})
            self.assertEqual(len(read_rows(path)), 2)
            self.assertTrue(
                all(json.loads(line) for line in path.read_text("utf-8").splitlines())
            )
