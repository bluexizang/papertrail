"""检查外部检索契约、版本快照与真实 MCP 工具发现。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from papertrail.citations import AnswerDraft, validate_answer
from papertrail.config import ROOT, Settings
from papertrail.mcp_client import connect_scholarly
from papertrail.tools import capture_evidence
from papertrail.web_search import WebSearch, public_url


class WebSearchTests(unittest.IsolatedAsyncioTestCase):
    """外部响应使用明确替身，缓存与证据处理执行真实代码。"""

    async def asyncSetUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.settings = Settings(data_dir=Path(self.temporary.name))
        self.web = WebSearch(self.settings)

    async def asyncTearDown(self) -> None:
        self.temporary.cleanup()

    async def test_search_cache_and_domains_preserve_snippet_level(self) -> None:
        self.web.request = AsyncMock(
            return_value={
                "results": [
                    {
                        "title": "Synthetic source",
                        "url": "https://example.org/paper",
                        "content": "Synthetic traceable web evidence.",
                        "score": 0.7,
                    }
                ]
            }
        )
        first = await self.web.search("alignment", domains=["example.org"])
        second = await self.web.search("alignment", domains=["example.org"])
        self.assertEqual(self.web.request.await_count, 1)
        self.assertTrue(second["cached"])
        self.assertEqual(first["matches"][0]["evidence_level"], "snippet")
        self.assertEqual(
            self.web.request.await_args.args[1]["include_domains"], ["example.org"]
        )

    async def test_open_find_pagination_and_citation(self) -> None:
        text = "Synthetic traceable web evidence.\n" * 30
        self.web.request = AsyncMock(return_value={"results": [{"raw_content": text}]})
        opened = await self.web.open("https://example.org/paper", length=100)
        snapshot = opened["snapshot_id"]
        matches = self.web.find(snapshot, "traceable")
        self.assertTrue(matches["positions"])
        next_page = await self.web.open(
            "https://example.org/paper", start=100, length=100, snapshot_id=snapshot
        )
        self.assertEqual(self.web.request.await_count, 1)
        self.assertNotEqual(
            opened["passage"]["chunk_id"], next_page["passage"]["chunk_id"]
        )
        evidence = capture_evidence({}, opened, ["unrelated-local-paper"])
        passage = opened["passage"]
        draft = AnswerDraft.model_validate(
            {
                "claims": [
                    {
                        "text": "合成网页引用示例。",
                        "citations": [
                            {
                                "chunk_id": passage["chunk_id"],
                                "quote": "Synthetic traceable web evidence.",
                            }
                        ],
                    }
                ]
            }
        )
        result = validate_answer(draft, evidence, [passage["paper_id"]])
        self.assertEqual(result["status"], "cited")
        self.assertIsNone(result["references"][0]["page"])

    async def test_missing_key_and_failed_extraction_are_explicit(self) -> None:
        with self.assertRaisesRegex(ValueError, "TAVILY_API_KEY"):
            await self.web.search("alignment")
        self.web.request = AsyncMock(
            return_value={"results": [], "failed_results": [{"error": "blocked"}]}
        )
        with self.assertRaisesRegex(ValueError, "正文"):
            await self.web.open("https://example.org/paper")

    async def test_public_url_and_window_validation(self) -> None:
        for url in (
            "file:///etc/passwd",
            "http://example.org",
            "https://127.0.0.1",
            "https://localhost/a",
            "https://user:password@example.org",
        ):
            with self.assertRaises(ValueError):
                public_url(url)
        with self.assertRaises(ValueError):
            await self.web.open("https://example.org", start=-1)
        with self.assertRaises(ValueError):
            self.web.find("missing", "alignment")

    async def test_real_mcp_discovers_web_tools_and_missing_key_error(self) -> None:
        async with connect_scholarly(self.settings) as client:
            names = {tool.name for tool in await client.tools()}
            self.assertTrue(
                {"search_web", "open_webpage", "find_in_webpage"}.issubset(names)
            )
            with self.assertRaisesRegex(ValueError, "TAVILY_API_KEY"):
                await client.call("search_web", {"query": "alignment"})

    async def test_http_contract_uses_fixed_endpoint_and_authorization(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(str(request.url), "https://api.tavily.com/search")
            self.assertEqual(
                request.headers["Authorization"], "Bearer synthetic-web-key"
            )
            return httpx.Response(200, json={"results": []})

        self.web.settings = Settings(
            data_dir=self.settings.data_dir, tavily_api_key="synthetic-web-key"
        )
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with patch("papertrail.web_search.httpx.AsyncClient", return_value=client):
            self.assertEqual((await self.web.search("fixture"))["matches"], [])

    async def test_provider_error_does_not_echo_response_body(self) -> None:
        self.web.settings = Settings(
            data_dir=self.settings.data_dir, tavily_api_key="synthetic-web-key"
        )
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(429, text="synthetic-web-key")
            )
        )
        with patch("papertrail.web_search.httpx.AsyncClient", return_value=client):
            with self.assertRaisesRegex(ValueError, "429") as failure:
                await self.web.search("fixture")
        self.assertNotIn("synthetic-web-key", str(failure.exception))
