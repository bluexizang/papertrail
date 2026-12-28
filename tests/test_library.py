"""验证 PDF 来源、持久化、模型隔离与向量检索。"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pypdf._page import PageObject

from papertrail.citations import AnswerDraft, validate_answer
from papertrail.config import ROOT, Settings
from papertrail.embeddings import normalized_vectors
from papertrail.errors import error_summary
from papertrail.library import PaperLibrary, lexical_tokens, reciprocal_rank_fusion
from tests.helpers import FakeEmbedder, write_fixture_pdf


class LibraryTests(unittest.TestCase):
    """验证具有持久化副作用的论文库操作。"""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.root = Path(self.temporary.name)
        self.settings = Settings(data_dir=self.root / "data", embedding_dimensions=4)
        self.pdf = self.root / "test.pdf"
        write_fixture_pdf(
            self.pdf,
            [
                "Synthetic fixture. Domain alignment uses source labels only.",
                "Synthetic fixture. Supervision requires target labels.",
            ],
        )
        self.library = PaperLibrary(self.settings)

    def tearDown(self) -> None:
        self.library.close()
        self.temporary.cleanup()

    def test_pdf_page_provenance_and_restart(self) -> None:
        self.library.ingest(self.pdf, keyword_only=True)
        self.library.close()
        self.library = PaperLibrary(self.settings)
        result = self.library.search("Supervision", mode="keyword")
        self.assertEqual(result["matches"][0]["page"], 2)
        passage = result["matches"][0]
        self.assertEqual(
            self.library.read_passage(passage["chunk_id"])["text"], passage["text"]
        )

    def test_pdf_default_parser_uses_layout(self) -> None:
        original = PageObject.extract_text
        with patch.object(PageObject, "extract_text", autospec=True, side_effect=original) as extract:
            result = self.library.ingest(self.pdf, keyword_only=True)
        self.assertTrue(extract.call_args_list)
        self.assertTrue(
            all(call.kwargs.get("extraction_mode") == "layout" for call in extract.call_args_list)
        )
        paper = self.library.get_paper(result["paper_id"])
        self.assertEqual(paper["parser_version"], "pypdf-layout-v2")
        self.assertTrue(self.library.search("alignment", mode="keyword")["matches"])

    def test_reingest_is_idempotent(self) -> None:
        first = self.library.ingest(self.pdf, keyword_only=True)
        second = self.library.ingest(self.pdf, keyword_only=True)
        self.assertEqual(first["paper_id"], second["paper_id"])
        self.assertEqual(second["status"], "already_indexed")
        self.assertEqual(self.library.list_papers()[0]["chunk_count"], 2)

    def test_unknown_query_and_empty_selection(self) -> None:
        self.library.ingest(self.pdf, keyword_only=True)
        self.assertEqual(self.library.search("zzzz-not-present")["matches"], [])
        self.assertEqual(self.library.search("alignment", paper_ids=[])["matches"], [])

    def test_reupload_filename_does_not_overwrite_existing_title(self) -> None:
        self.library.ingest(self.pdf, keyword_only=True, title="Curated paper title")
        self.library.ingest(
            self.pdf, keyword_only=True, fallback_title="uploaded-file-name"
        )
        self.assertEqual(self.library.list_papers()[0]["title"], "Curated paper title")

    def test_paper_scope_does_not_leak_other_papers(self) -> None:
        first = self.library.ingest(self.pdf, keyword_only=True)
        other = self.root / "other.pdf"
        write_fixture_pdf(
            other, ["Unrelated synthetic fixture about alignment."], "Other fixture"
        )
        self.library.ingest(other, keyword_only=True)
        matches = self.library.search("alignment", paper_ids=[first["paper_id"]])[
            "matches"
        ]
        self.assertTrue(matches)
        self.assertTrue(all(item["paper_id"] == first["paper_id"] for item in matches))

    def test_missing_embedding_is_explicit(self) -> None:
        self.library.ingest(self.pdf, keyword_only=True)
        self.assertEqual(self.library.search("alignment")["mode"], "keyword")
        with self.assertRaises(ValueError):
            self.library.search("alignment", mode="hybrid")

    def test_scan_without_text_is_not_indexed(self) -> None:
        empty = self.root / "empty.pdf"
        write_fixture_pdf(empty, [""])
        with self.assertRaises(ValueError):
            self.library.ingest(empty, keyword_only=True)
        self.assertEqual(self.library.list_papers(), [])

    def test_vector_cache_restart_and_hybrid_search(self) -> None:
        fake = FakeEmbedder()
        self.library.close()
        self.library = PaperLibrary(self.settings, fake)
        first = self.library.ingest(self.pdf)
        count = fake.document_calls
        self.library.ingest(self.pdf)
        self.assertEqual(fake.document_calls, count)
        self.library.close()
        self.library = PaperLibrary(self.settings, fake)
        dense = self.library.search("alignment", mode="dense")
        self.assertEqual(dense["matches"][0]["page"], 1)
        hybrid = self.library.search(
            "alignment", mode="hybrid", paper_ids=[first["paper_id"]]
        )
        self.assertEqual(hybrid["mode"], "hybrid")
        self.assertEqual(fake.document_calls, count)

    def test_changed_embedding_profile_does_not_reuse_vectors(self) -> None:
        fake = FakeEmbedder()
        self.library.close()
        self.library = PaperLibrary(self.settings, fake)
        self.library.ingest(self.pdf)
        self.library.close()
        changed = replace(self.settings, embedding_model="different-test-model")
        self.library = PaperLibrary(changed, fake)
        with self.assertRaises(ValueError):
            self.library.search("alignment", mode="dense")
        self.assertEqual(self.library.search("alignment")["mode"], "keyword")
        self.library.embed_pending()
        self.assertTrue(self.library.search("alignment", mode="dense")["matches"])

    def test_bad_embedding_does_not_commit_paper(self) -> None:
        class InvalidEmbedder(FakeEmbedder):
            def embed_documents(self, texts: list[str]) -> list[list[float]]:
                return [[float("nan")] * 4 for _ in texts]

        self.library.close()
        self.library = PaperLibrary(self.settings, InvalidEmbedder())
        with self.assertRaises(ValueError):
            self.library.ingest(self.pdf)
        self.assertEqual(self.library.list_papers(), [])


class EvidenceTests(unittest.TestCase):
    """验证计算约束与不可信模型引用的处理。"""

    def test_vector_shape_and_zero_values(self) -> None:
        for vectors in ([[0.0] * 4], [[1.0, 2.0]], [[float("inf")] * 4]):
            with self.assertRaises(ValueError):
                normalized_vectors(vectors, 4)
        result = normalized_vectors([[3.0, 4.0]], 2)
        self.assertTrue(np.allclose(np.linalg.norm(result, axis=1), 1.0))
        large = normalized_vectors([[1e30, 1e30]], 2)
        self.assertTrue(np.allclose(np.linalg.norm(large, axis=1), 1.0))

    def test_rrf_uses_ranks_and_handles_duplicates(self) -> None:
        self.assertEqual(
            reciprocal_rank_fusion([["a", "b", "b"], ["b", "c"]], 3)[0], "b"
        )

    def test_chinese_query_has_shared_bigrams(self) -> None:
        self.assertIn("领域", lexical_tokens("高光谱领域对齐"))
        self.assertIn("领域", lexical_tokens("领域对齐方法"))

    def test_nested_async_errors_keep_cause_and_redact_secret(self) -> None:
        from exceptiongroup import ExceptionGroup

        error = ExceptionGroup("outer", [ValueError("request failed: demo-secret")])
        summary = error_summary(error, ("demo-secret",))
        self.assertIn("request failed", summary)
        self.assertNotIn("demo-secret", summary)

    def test_invalid_citations_preserve_full_draft_and_explain_errors(self) -> None:
        evidence = {
            "real": {
                "paper_id": "p",
                "page": 1,
                "title": "Fixture",
                "text": "Original evidence contains source labels.",
            }
        }
        for chunk_id, quote in [
            ("fake", "source labels"),
            ("real", "invented source text"),
        ]:
            draft = AnswerDraft.model_validate(
                {
                    "claims": [
                        {
                            "text": "Untrusted claim",
                            "citations": [{"chunk_id": chunk_id, "quote": quote}],
                        }
                    ]
                }
            )
            result = validate_answer(draft, evidence)
            self.assertEqual(result["status"], "needs_revision")
            self.assertFalse(result["valid"])
            self.assertEqual(result["invalid_claims"], 1)
            self.assertEqual(result["claims"][0]["text"], "Untrusted claim")
            self.assertEqual(result["markdown"], "")
            error = result["validation_errors"][0]
            self.assertEqual(error["chunk_id"], chunk_id)
            self.assertEqual(error["quote"], quote)
            self.assertIn("facts[0].citations[0]", error["path"])

    def test_valid_quote_and_selected_paper_scope(self) -> None:
        evidence = {
            "real": {
                "chunk_id": "real",
                "paper_id": "p",
                "page": 2,
                "title": "Fixture",
                "text": "Original evidence contains source labels.",
            }
        }
        draft = AnswerDraft.model_validate(
            {
                "claims": [
                    {
                        "text": "A test claim",
                        "citations": [{"chunk_id": "real", "quote": "source labels"}],
                    }
                ]
            }
        )
        self.assertEqual(validate_answer(draft, evidence, ["p"])["status"], "cited")
        self.assertEqual(
            validate_answer(draft, evidence, ["other"])["status"],
            "needs_revision",
        )
        scoped = validate_answer(draft, evidence, ["other"])
        self.assertEqual(scoped["validation_errors"][0]["reason"], "outside_scope")
        self.assertNotIn("evidence_excerpt", scoped["validation_errors"][0])

    def test_whitespace_quote_cannot_bypass_validation(self) -> None:
        evidence = {
            "real": {
                "chunk_id": "real",
                "paper_id": "p",
                "page": 1,
                "title": "Fixture",
                "text": "Original evidence contains source labels.",
            }
        }
        draft = AnswerDraft.model_validate(
            {
                "claims": [
                    {
                        "text": "Untrusted claim",
                        "citations": [{"chunk_id": "real", "quote": " " * 20}],
                    }
                ]
            }
        )
        self.assertEqual(validate_answer(draft, evidence)["invalid_claims"], 1)
