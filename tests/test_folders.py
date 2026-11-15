"""验证文件夹递归同步、文本行号与知识库范围。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from papertrail.config import ROOT, Settings
from papertrail.folders import FolderLibrary
from papertrail.library import PaperLibrary
from tests.helpers import write_fixture_pdf


class FolderTests(unittest.TestCase):
    """全部使用独立合成文件，不调用云端接口。"""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.root = Path(self.temporary.name)
        self.source = self.root / "知识库"
        self.source.mkdir()
        self.settings = Settings(data_dir=self.root / "data")
        self.registry = FolderLibrary(self.settings)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_recursive_pdf_and_text_retain_real_locations(self) -> None:
        nested = self.source / "子目录"
        nested.mkdir()
        write_fixture_pdf(
            nested / "paper.pdf", ["Synthetic PDF evidence about alignment."]
        )
        (self.source / "note.md").write_text(
            "# 合成笔记\n\n向量模型使用独立的云端接口。", encoding="utf-8"
        )
        (nested / "中文.txt").write_bytes("中文编码测试资料。".encode("gb18030"))
        result = self.registry.sync(str(self.source), keyword_only=True)
        self.assertEqual(result["indexed"], 3)
        library = PaperLibrary(self.settings)
        try:
            hits = library.search("向量模型", mode="keyword")["matches"]
            self.assertIsNone(hits[0]["page"])
            self.assertEqual(hits[0]["location"], "第 1–3 行")
            self.assertEqual(hits[0]["source_type"], "text")
        finally:
            library.close()
        self.assertEqual(self.registry.sync(str(self.source), True)["reused"], 3)

    def test_modified_and_deleted_files_leave_current_scope(self) -> None:
        note = self.source / "note.txt"
        note.write_text("Synthetic old version.", encoding="utf-8")
        first = self.registry.sync(str(self.source), True)
        old_id = self.registry.current_ids(first["folder_id"])[0]
        note.write_text("Synthetic revised version.", encoding="utf-8")
        self.registry.sync(str(self.source), True)
        self.assertNotIn(old_id, self.registry.current_ids(first["folder_id"]))
        note.unlink()
        self.registry.sync(str(self.source), True)
        self.assertEqual(self.registry.current_ids(first["folder_id"]), [])
        self.assertEqual(self.registry.list()[0]["files"][0]["status"], "missing")
        library = PaperLibrary(self.settings)
        self.assertEqual(len(library.list_papers()), 2)
        library.close()

    def test_invalid_file_does_not_discard_other_files(self) -> None:
        (self.source / "broken.pdf").write_bytes(b"not-pdf")
        (self.source / "valid.txt").write_text(
            "Synthetic valid evidence.", encoding="utf-8"
        )
        ignored = self.source / ".git"
        ignored.mkdir()
        (ignored / "secret.txt").write_text("Must not be indexed", encoding="utf-8")
        result = self.registry.sync(str(self.source), True)
        self.assertEqual(result["total"], 2)
        self.assertEqual(result["failed"], 1)
        self.assertEqual(len(self.registry.current_ids(result["folder_id"])), 1)

    def test_folder_scope_does_not_retrieve_other_folder(self) -> None:
        (self.source / "one.txt").write_text("alignment alpha source", encoding="utf-8")
        first = self.registry.sync(str(self.source), True)
        other = self.root / "other"
        other.mkdir()
        (other / "two.txt").write_text("alignment beta source", encoding="utf-8")
        self.registry.sync(str(other), True)
        allowed = self.registry.current_ids(first["folder_id"])
        library = PaperLibrary(self.settings)
        try:
            matches = library.search("alignment", paper_ids=allowed)["matches"]
            self.assertTrue(matches)
            self.assertTrue(all(item["paper_id"] in allowed for item in matches))
        finally:
            library.close()

    def test_nonexistent_folder_and_oversized_text_are_explicit(self) -> None:
        with self.assertRaises(ValueError):
            self.registry.sync(str(self.root / "missing"), True)
        (self.source / "huge.txt").write_bytes(b"a" * (5 * 1024 * 1024 + 1))
        result = self.registry.sync(str(self.source), True)
        self.assertEqual(result["failed"], 1)
