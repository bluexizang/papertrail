"""验证桌面批次限制、独立引用库、旧库迁移与会话范围隔离。"""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from starlette.testclient import TestClient

from papertrail.config import ROOT, Settings
from papertrail.desktop import DesktopApi
from papertrail.folders import FolderLibrary
from papertrail.knowledge_bases import KnowledgeBaseRegistry
from papertrail.library import PaperLibrary
from papertrail.web import create_app

HEADERS = {"X-PaperTrail-Client": "1"}


class CollectionTests(unittest.TestCase):
    """仅使用临时文本文件，不读取用户论文或请求云端。"""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.root = Path(self.temporary.name)
        self.settings = Settings(data_dir=self.root / "data")
        self.registry = FolderLibrary(self.settings)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def sources(self, count: int, folder: str = "sources") -> list[str]:
        """创建内容各不相同的合成笔记，返回绝对路径。"""
        directory = self.root / folder
        directory.mkdir()
        paths = []
        for index in range(count):
            path = directory / f"笔记-{index:03d}.txt"
            path.write_text(f"Synthetic alignment evidence {folder} {index}.")
            paths.append(str(path))
        return paths

    def test_fifty_files_import_and_fifty_one_rejected_without_partial_write(
        self,
    ) -> None:
        paths = self.sources(50)
        folder = self.registry.create_collection("RAG 学习")
        result = self.registry.import_files(paths, folder["id"], keyword_only=True)
        self.assertEqual(result["indexed"], 50)
        self.assertEqual(len(self.registry.current_ids(folder["id"])), 50)
        self.assertTrue(all(Path(path).is_file() for path in paths))
        with self.assertRaisesRegex(ValueError, "50"):
            self.registry.import_files(paths + [paths[0]], folder["id"], True)
        self.assertEqual(len(self.registry.get(folder["id"])["files"]), 50)
        self.assertEqual(self.registry.get(folder["id"])["name"], "RAG 学习")

    def test_independent_libraries_keep_same_filename_and_separate_retrieval(
        self,
    ) -> None:
        ids = []
        for label in ("alpha", "beta"):
            directory = self.root / label
            directory.mkdir()
            source = directory / "same.txt"
            source.write_text(f"Synthetic alignment {label} evidence.")
            folder = self.registry.create_collection(label)
            self.registry.import_files([str(source)], folder["id"], True)
            ids.append(self.registry.current_ids(folder["id"]))
            self.assertIn(label, source.read_text())
        library = PaperLibrary(self.settings)
        try:
            for selected in ids:
                matches = library.search("alignment", paper_ids=selected)["matches"]
                self.assertTrue(matches)
                self.assertTrue(all(item["paper_id"] in selected for item in matches))
            self.assertNotEqual(ids[0], ids[1])
        finally:
            library.close()

    def test_folder_import_cap_and_display_name_survive_sync(self) -> None:
        paths = self.sources(51)
        with self.assertRaisesRegex(ValueError, "50"):
            self.registry.sync(str(Path(paths[0]).parent), True, max_files=50)
        self.assertEqual(self.registry.list(), [])
        Path(paths[-1]).unlink()
        result = self.registry.sync(
            str(Path(paths[0]).parent), True, max_files=50, name="独立文件夹库"
        )
        self.registry.sync(str(Path(paths[0]).parent), True)
        self.assertEqual(self.registry.get(result["folder_id"])["name"], "独立文件夹库")

    def test_managed_import_never_writes_into_linked_source_folder(self) -> None:
        paths = self.sources(1)
        folder = self.registry.sync(str(Path(paths[0]).parent), True)
        other = self.sources(1, "other")
        with self.assertRaisesRegex(ValueError, "应用管理"):
            self.registry.import_files(other, folder["folder_id"], True)
        self.assertEqual(len(list(Path(paths[0]).parent.iterdir())), 1)

    def test_deleting_managed_rag_library_preserves_indexed_paper_source(self) -> None:
        source = self.sources(1)[0]
        folder = self.registry.create_collection("删除行为验证")
        imported = self.registry.import_files([source], folder["id"], True)
        paper_id = imported["files"][0]["paper_id"]
        managed_root = self.registry.collection_target(folder["id"])
        library = PaperLibrary(self.settings)
        try:
            indexed_paper = library.get_paper(paper_id)
        finally:
            library.close()
        preserved_source = self.settings.data_dir / "papers" / indexed_paper["filename"]

        result = self.registry.delete_collection(folder["id"])

        self.assertEqual(result["preserved_papers"], 1)
        self.assertFalse(managed_root.exists())
        self.assertTrue(Path(source).is_file())
        self.assertTrue(preserved_source.is_file())

    def test_knowledge_base_membership_deletes_to_default_without_deleting_papers(
        self,
    ) -> None:
        registry = KnowledgeBaseRegistry(self.settings.data_dir)
        created = registry.create("终端与桌面共享库")
        registry.add_papers(created["id"], ["paper-a"])
        registry.list(["paper-a", "paper-b"])
        registry.add_papers(created["id"], ["paper-c"])
        registry.list(["paper-a", "paper-b", "paper-c"])

        self.assertEqual(registry.paper_ids(created["id"]), ["paper-a", "paper-c"])
        self.assertEqual(registry.paper_ids("default"), ["paper-b"])
        result = registry.delete(created["id"])

        self.assertEqual(result["preserved_papers"], 2)
        self.assertEqual(registry.paper_ids("default"), ["paper-a", "paper-b", "paper-c"])
        with self.assertRaisesRegex(ValueError, "默认知识库"):
            registry.delete("default")

    def test_native_selector_accepts_fifty_and_rejects_fifty_one(self) -> None:
        paths = self.sources(50)
        picker = DesktopApi()
        choose = Mock(return_value=paths)
        picker._window = SimpleNamespace(create_file_dialog=choose)
        module = SimpleNamespace(FileDialog=SimpleNamespace(OPEN=10))
        with patch.dict("sys.modules", {"webview": module}):
            self.assertEqual(len(picker.choose_files()), 50)
            self.assertTrue(choose.call_args.kwargs["allow_multiple"])
            choose.return_value = paths + [paths[0]]
            with self.assertRaisesRegex(ValueError, "50"):
                picker.choose_files()
            choose.return_value = None
            self.assertEqual(picker.choose_files(), [])

    def test_desktop_api_enforces_batch_and_persists_target_library(self) -> None:
        paths = self.sources(50)
        with TestClient(create_app(self.settings)) as client:
            rejected = client.post(
                "/api/collections/import",
                json={"paths": paths + [paths[0]], "collection_name": "拒绝的库"},
                headers=HEADERS,
            )
            self.assertEqual(rejected.status_code, 400)
            self.assertEqual(self.registry.list(), [])
            self.assertEqual(client.get("/api/jobs").json()["jobs"], [])
            created = client.post(
                "/api/folders", json={"name": "桌面文件库"}, headers=HEADERS
            )
            self.assertEqual(created.status_code, 201)
            folder = created.json()["folder"]
            response = client.post(
                "/api/collections/import",
                json={"paths": paths, "folder_id": folder["id"], "keyword_only": True},
                headers=HEADERS,
            )
            self.assertEqual(response.status_code, 202, response.text)
            self.assertNotIn("paths", response.json()["payload"])
            identifier = response.json()["id"]
            for _ in range(200):
                job = client.get(f"/api/jobs/{identifier}").json()
                if job["status"] in {"completed", "failed"}:
                    break
                time.sleep(0.03)
            self.assertEqual(job["status"], "completed", job.get("error"))
            self.assertEqual(len(self.registry.current_ids(folder["id"])), 50)

    def test_knowledge_base_and_rag_deletion_preserve_indexed_literature(self) -> None:
        source = self.sources(1)[0]
        with TestClient(create_app(self.settings)) as client:
            created = client.post(
                "/api/knowledge-bases",
                json={"name": "实习面试阅读"},
                headers=HEADERS,
            )
            self.assertEqual(created.status_code, 201, created.text)
            knowledge_base_id = created.json()["knowledge_base"]["id"]
            folder_response = client.post(
                "/api/folders",
                json={"name": "Agent 论文 RAG"},
                headers=HEADERS,
            )
            folder_id = folder_response.json()["folder"]["id"]
            imported = client.post(
                "/api/collections/import",
                json={
                    "paths": [source],
                    "folder_id": folder_id,
                    "knowledge_base_id": knowledge_base_id,
                    "keyword_only": True,
                },
                headers=HEADERS,
            )
            self.assertEqual(imported.status_code, 202, imported.text)
            job_id = imported.json()["id"]
            for _ in range(200):
                job = client.get(f"/api/jobs/{job_id}").json()
                if job["status"] in {"completed", "failed"}:
                    break
                time.sleep(0.03)
            self.assertEqual(job["status"], "completed", job.get("error"))
            scoped = client.get(
                f"/api/papers?knowledge_base_id={knowledge_base_id}"
            ).json()["papers"]
            self.assertEqual(len(scoped), 1)
            paper_path = self.settings.data_dir / "papers" / scoped[0]["filename"]
            self.assertTrue(paper_path.is_file())

            deleted_rag = client.delete(
                f"/api/folders/{folder_id}", headers=HEADERS
            )
            self.assertEqual(deleted_rag.status_code, 200, deleted_rag.text)
            self.assertEqual(client.get("/api/folders").json()["folders"], [])
            self.assertTrue(paper_path.is_file())
            self.assertEqual(len(client.get("/api/papers").json()["papers"]), 1)

            deleted_base = client.delete(
                f"/api/knowledge-bases/{knowledge_base_id}", headers=HEADERS
            )
            self.assertEqual(deleted_base.status_code, 200, deleted_base.text)
            default_papers = client.get(
                "/api/papers?knowledge_base_id=default"
            ).json()["papers"]
            self.assertEqual([item["paper_id"] for item in default_papers], [scoped[0]["paper_id"]])
            self.assertTrue(paper_path.is_file())

    def test_web_import_rejects_unknown_knowledge_base(self) -> None:
        source = self.sources(1)[0]
        with TestClient(create_app(self.settings)) as client:
            response = client.post(
                "/api/collections/import",
                json={
                    "paths": [source],
                    "collection_name": "不应创建",
                    "knowledge_base_id": "f" * 24,
                },
                headers=HEADERS,
            )
            self.assertEqual(response.status_code, 400)
            self.assertEqual(self.registry.list(), [])
