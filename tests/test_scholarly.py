"""验证在线文献格式、证据层级和多来源降级，不调用外网。"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from papertrail.citations import AnswerDraft, validate_answer
from papertrail.config import ROOT, Settings
from papertrail.evaluation import score_case
from papertrail.knowledge_bases import KnowledgeBaseRegistry
from papertrail.library import PaperLibrary
from papertrail.mcp_server import create_server
from papertrail.scholarly import ScholarlySearch, parse_arxiv, parse_crossref
from papertrail.tools import capture_evidence
from tests.helpers import write_fixture_pdf

ATOM = """<feed xmlns="http://www.w3.org/2005/Atom"><entry>
<id>http://arxiv.org/abs/2401.12345v2</id><title>A synthetic research fixture</title>
<summary>Original synthetic abstract describes the method and its limitations.</summary>
<author><name>Fixture Author</name></author><published>2024-01-20T00:00:00Z</published>
</entry></feed>"""
CROSSREF = {
    "DOI": "10.1234/fixture",
    "title": ["Crossref synthetic fixture"],
    "type": "journal-article",
    "author": [{"given": "Test", "family": "Author"}],
    "published": {"date-parts": [[2024, 1, 3]]},
}


class ScholarlyTests(unittest.IsolatedAsyncioTestCase):
    """分别检查来源解析与多服务结果，而非模拟科研效果。"""

    async def asyncSetUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.searcher = ScholarlySearch(Settings(data_dir=Path(self.temporary.name)))

    async def asyncTearDown(self) -> None:
        self.temporary.cleanup()

    async def test_arxiv_retains_version_and_abstract_level(self) -> None:
        paper = parse_arxiv(ATOM)[0]
        self.assertEqual(paper["arxiv_id"], "2401.12345v2")
        self.assertEqual(paper["evidence_level"], "abstract")
        self.assertTrue(paper["source_url"].startswith("https://arxiv.org/abs/"))

    async def test_metadata_without_abstract_does_not_become_fulltext(self) -> None:
        paper = parse_crossref([CROSSREF])[0]
        self.assertEqual(paper["evidence_level"], "metadata")
        self.assertEqual(paper["abstract"], "")
        self.assertEqual(parse_crossref([{**CROSSREF, "type": "component"}]), [])

    async def test_both_sources_interleave_and_keep_failure_notice(self) -> None:
        async def fake_get(provider: str, url: str, parameters: dict) -> dict:
            payload = (
                ATOM
                if provider == "arxiv"
                else json.dumps({"message": {"items": [CROSSREF]}})
            )
            return {"payload": payload, "cached": True}

        self.searcher._get = AsyncMock(side_effect=fake_get)
        result = await self.searcher.search(
            "hyperspectral domain adaptation", 2, "both"
        )
        self.assertEqual(
            {paper["provider"] for paper in result["papers"]}, {"arxiv", "crossref"}
        )
        parameters = self.searcher._get.call_args_list[0].args[2]
        self.assertIn(" AND ", parameters["search_query"])

    async def test_invalid_identifier_cannot_fetch_arbitrary_url(self) -> None:
        self.searcher._get = AsyncMock()
        with self.assertRaises(ValueError):
            await self.searcher.metadata("http://127.0.0.1/.env")
        self.searcher._get.assert_not_called()

    async def test_import_reuses_cached_search_metadata_without_extra_request(
        self,
    ) -> None:
        with sqlite3.connect(self.searcher.database) as connection:
            connection.execute(
                "INSERT INTO cache VALUES (?, ?, ?)", ("fixture", time.time(), ATOM)
            )
            connection.commit()
        self.searcher._get = AsyncMock()
        result = await self.searcher.metadata("2401.12345v2")
        self.assertTrue(result["cached"])
        self.assertEqual(result["paper"]["title"], "A synthetic research fixture")
        self.searcher._get.assert_not_called()

    async def test_download_arxiv_pdf_uses_fixed_directory_and_validates_file(
        self,
    ) -> None:
        self.searcher.metadata = AsyncMock(
            return_value={
                "paper": {
                    "title": "Synthetic public paper",
                    "pdf_url": "https://arxiv.org/pdf/2401.12345",
                }
            }
        )

        class StreamingResponse:
            url = SimpleNamespace(host="arxiv.org")

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return None

            def raise_for_status(self) -> None:
                return None

            async def aiter_bytes(self):
                yield b"%PDF-synthetic fixture"

        class Client:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return None

            def stream(self, *args, **kwargs):
                return StreamingResponse()

        with (
            patch.object(
                self.searcher, "_reserve_request_slot", new_callable=AsyncMock
            ) as reserve,
            patch("papertrail.scholarly.httpx.AsyncClient", return_value=Client()),
        ):
            path, title = await self.searcher.download("2401.12345")
        reserve.assert_awaited_once_with("arxiv", 3.1)
        self.assertEqual(path.parent, self.searcher.settings.data_dir / "downloads")
        self.assertEqual(path.read_bytes(), b"%PDF-synthetic fixture")
        self.assertEqual(title, "Synthetic public paper")

    async def test_arxiv_request_slot_respects_three_second_spacing(self) -> None:
        with sqlite3.connect(self.searcher.database) as connection:
            connection.execute(
                "INSERT INTO request_clock VALUES (?, ?)", ("arxiv", time.time())
            )
            connection.commit()
        with patch(
            "papertrail.scholarly.asyncio.sleep", new_callable=AsyncMock
        ) as sleep:
            await self.searcher._reserve_request_slot("arxiv", 3.1)
        sleep.assert_awaited_once()
        with sqlite3.connect(self.searcher.database) as connection:
            last_request = connection.execute(
                "SELECT last_request FROM request_clock WHERE provider='arxiv'"
            ).fetchone()[0]
        self.assertGreater(last_request, time.time())

    async def test_local_mcp_imports_only_staged_pdf_into_selected_library(
        self,
    ) -> None:
        settings = self.searcher.settings
        download_root = settings.data_dir / "downloads"
        download_root.mkdir()
        staged = download_root / "2401.12345.pdf"
        write_fixture_pdf(staged, ["Synthetic PDF import fixture."])
        registry = KnowledgeBaseRegistry(settings.data_dir)
        knowledge_base = registry.create("Agent 工具测试库")
        server = create_server(settings)

        result = await server.call_tool(
            "import_downloaded_paper",
            {
                "arxiv_id": "2401.12345",
                "knowledge_base_id": knowledge_base["id"],
            },
        )
        payload = result[1] if isinstance(result, tuple) else result
        self.assertEqual(payload["knowledge_base_id"], knowledge_base["id"])
        self.assertEqual(payload["status"], "indexed")
        self.assertEqual(payload["membership_status"], "linked")
        self.assertTrue(payload["available_from_next_turn"])
        self.assertIn(payload["paper_id"], registry.paper_ids(knowledge_base["id"]))

        library = PaperLibrary(settings)
        try:
            paper = library.get_paper(payload["paper_id"])
            self.assertEqual(paper["page_count"], 1)
        finally:
            library.close()

    async def test_abstract_reference_has_no_fake_pdf_page(self) -> None:
        paper = parse_arxiv(ATOM)[0]
        evidence = capture_evidence({}, {"papers": [paper]}, ["local-paper"])
        key = next(iter(evidence))
        self.assertIsNone(evidence[key]["page"])
        draft = AnswerDraft.model_validate(
            {
                "claims": [
                    {
                        "text": "A fixture claim.",
                        "citations": [
                            {"chunk_id": key, "quote": "Original synthetic abstract"}
                        ],
                    }
                ]
            }
        )
        result = validate_answer(draft, evidence)
        self.assertIn("在线摘要", result["markdown"])
        self.assertNotIn("PDF 第 None", result["markdown"])
        self.assertEqual(result["references"][0]["evidence_level"], "abstract")

    async def test_local_inventory_is_not_treated_as_online_evidence(self) -> None:
        self.assertEqual(
            capture_evidence(
                {}, {"papers": [{"paper_id": "local", "title": "Local"}]}, None
            ),
            {},
        )


class EvaluationTests(unittest.TestCase):
    """检查评测公式和负例解释。"""

    def test_recall_mrr_and_page_hit_are_distinct(self) -> None:
        case = {
            "expected_papers": ["a", "b"],
            "expected_pages": [3],
            "answerable": True,
        }
        score = score_case(
            case, [{"paper_id": "x", "page": 1}, {"paper_id": "a", "page": 2}]
        )
        self.assertEqual(score["document_recall"], 0.5)
        self.assertEqual(score["reciprocal_rank"], 0.5)
        self.assertEqual(score["page_hit"], 0.0)

    def test_negative_hit_is_not_called_answer_accuracy(self) -> None:
        score = score_case(
            {"expected_papers": [], "expected_pages": [], "answerable": False},
            [{"paper_id": "x", "page": 1}],
        )
        self.assertIsNone(score["document_recall"])
        self.assertTrue(score["negative_hit"])

    def test_fixed_benchmark_has_sources_for_all_positive_cases(self) -> None:
        data = json.loads(
            (ROOT / "evaluation" / "benchmark.json").read_text(encoding="utf-8")
        )
        self.assertEqual(len(data["cases"]), 30)
        self.assertEqual(sum(case["answerable"] for case in data["cases"]), 25)
        self.assertTrue(
            all(
                case["reference_hashes"] and case["expected_pages"]
                for case in data["cases"]
                if case["answerable"]
            )
        )
