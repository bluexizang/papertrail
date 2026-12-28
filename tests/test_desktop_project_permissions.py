"""用隔离的真实 HTTP 路由核对桌面列表、来源、索引和 PDF 的授权范围。"""

from __future__ import annotations

import hashlib
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from httpx import Response
from starlette.testclient import TestClient

from papertrail.config import ROOT, Settings
from papertrail.project_branches import fork
from papertrail.project_claims import claim_command
from papertrail.projects import ProjectStore
from papertrail.user_memory import memory_command, profile_snapshot
from papertrail.web import create_app
from tests.helpers import write_fixture_pdf


class DesktopProjectPermissions(unittest.TestCase):
    """甲乙共享项目，但只有甲授权的快照使用了甲的资料。"""

    def setUp(self) -> None:
        """仅使用临时项目，不启动后台任务。"""
        temp = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.path = self.folder / "projects.sqlite3"
        self.store = ProjectStore(self.path)
        self.pid = self.store.create("合成项目", thread_id="a")["id"]
        self.store.bind("b", self.pid)
        self.client = TestClient(create_app(Settings(data_dir=self.folder)))
        self.addCleanup(self.client.close)
        self.normal = self.store.add(self.pid, "progress", "普通进度", "a")["id"]

    def get(self, thread: str, **params: str) -> Response:
        """走本机窗口实际使用的会话路由。"""
        return self.client.get(
            f"/api/sessions/{thread}/project",
            headers={"X-PaperTrail-Client": "1"},
            params=params,
        )

    def grant(self, thread: str) -> list[str]:
        """显式确认同一合成字段，返回当前授权摘要。"""
        _, pending = memory_command(self.folder, thread, "use 偏好")
        memory_command(self.folder, thread, "confirm", pending)
        return profile_snapshot(self.folder, thread)[1]

    def snapshot(self, private: bool = True, paper: str = "synthetic") -> str:
        """构造首版记录，按需绑定资料批次。"""
        grants = []
        if private:
            memory_command(self.folder, "a", "set 偏好 合成值")
            grants = self.grant("a")
        text = "Synthetic excerpt"
        entry = {
            "paper_id": paper,
            "page": 1,
            "chunk_id": "chunk",
            "text": text,
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
        }
        return self.store.save_snapshot(
            self.pid,
            "a",
            "finding",
            "合成发现",
            {
                "scope_id": "scope",
                "turn_id": "turn",
                "tool_call_id": "call",
                "index": 1,
                "evidence": [entry],
                "payload": {},
            },
            profile_grants=grants,
        )["id"]

    def downstream(self, source: str, version: int = 1) -> str:
        """让当前决策的第二版依据指定来源。"""
        item = self.store.add(self.pid, "decision", "下游判断", "a")["id"]
        claim_command(self.store, "a", "link", f"{item} 1 限定 {source} {version} 测试")
        return item

    def test_pagination_excludes_private_chain(self) -> None:
        """受限记录不占名额，也不能由总数或末页判断存在。"""
        for i in range(39):
            self.store.add(self.pid, "progress", f"普通进度 {i}", "a")
        key = self.snapshot()
        child = self.downstream(key)
        self.downstream(child, 2)
        self.assertEqual(self.get("a").json()["project"]["total"], 43)
        self.grant("b")
        project = self.get("b").json()["project"]
        self.assertEqual((project["total"], project["pages"]), (40, 1))
        self.assertEqual(len(project["items"]), 40)
        self.assertTrue(all(i["kind"] == "progress" for i in project["items"]))
        self.assertEqual(self.get("b", page="2").json()["project"]["items"], [])

    def test_source_compare_preview(self) -> None:
        """受限来源与未知来源同样返回 404，正常授权可读原文及真实页图。"""
        folder = self.folder / "papers"
        folder.mkdir()
        pdf = folder / "fixture.pdf"
        write_fixture_pdf(pdf, ["Synthetic excerpt"])
        paper = hashlib.sha256(pdf.read_bytes()).hexdigest()
        pdf.rename(folder / f"{paper}.pdf")
        with closing(sqlite3.connect(self.folder / "library.sqlite3")) as db, db:
            db.execute("CREATE TABLE papers(paper_id,filename,page_count)")
            db.execute("CREATE TABLE passages(paper_id,chunk_id,page,text)")
            db.execute("INSERT INTO papers VALUES (?,?,1)", (paper, f"{paper}.pdf"))
            db.execute("INSERT INTO passages VALUES (?,'chunk',1,'current')", (paper,))
        key = self.snapshot(paper=paper)
        self.grant("b")
        excerpt = self.get("a", source=key).json()["excerpts"][0]
        self.assertEqual(excerpt["text"], "Synthetic excerpt")
        record = self.get("a", source=key, compare="0").json()["excerpts"][0]
        self.assertEqual(record["comparison"]["current"], "current")
        page = self.get("a", source=key, preview="0")
        self.assertTrue(page.content.startswith(b"\x89PNG"))
        self.assertEqual(self.get("a", source=key, compare="1").status_code, 400)
        missing = self.get("b", source="0" * 12)
        for params in (
            {},
            {"compare": "0"},
            {"preview": "0"},
            {"compare": "1"},
            {"preview": "x"},
        ):
            with self.subTest(params=params):
                denied = self.get("b", source=key, **params)
                self.assertEqual(denied.status_code, 404)
                self.assertEqual(denied.content, missing.content)

    def test_revocation_and_same_value_new_grant(self) -> None:
        """撤销后再确认原字段也不恢复旧批。"""
        key = self.snapshot()
        self.downstream(key)
        memory_command(self.folder, "a", "off")
        for granted in (False, True):
            if granted:
                self.grant("a")
            for thread in ("a", "b"):
                self.assertEqual(self.get(thread).json()["project"]["total"], 1)
                self.assertEqual(self.get(thread, source=key).status_code, 404)

    def test_ordinary_pending_keeps_history(self) -> None:
        """一般来源修订产生的复核提示不影响桌面查看，且无需资料库。"""
        key = self.snapshot(private=False)
        self.downstream(key)
        self.store.revise(self.pid, key, 1, "新版本", "a")
        self.assertEqual(self.get("b").json()["project"]["total"], 3)
        self.assertEqual(self.get("b", source=key).status_code, 200)
        self.assertFalse((self.folder / "user_memory.sqlite3").exists())

    def test_detached_copy_and_revision(self) -> None:
        """解绑沿用原文和分支复制都不应恢复权限，独立改写后可查看新版本。"""
        key = self.snapshot()
        child = self.downstream(key)
        claim_command(self.store, "a", "link", f"{child} 2 移除 {key} 1 复核")
        fork(self.store, "child", self.pid, len(self.store.timeline(self.pid)), "分支")
        for thread in ("b", "child"):
            self.assertNotIn("下游判断", self.get(thread).text)
        self.store.revise(self.pid, child, 3, "独立新判断", "a")
        self.assertIn("独立新判断", self.get("b").text)

    def test_legacy_without_access_is_read_only(self) -> None:
        """没有授权记录结构的旧项目仅显示可确认的普通条目。"""
        key = self.snapshot()
        self.downstream(key)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript("""
                DROP VIEW pending_claims;
                DROP VIEW blocked_snapshots;
                DROP TABLE snapshot_access;
                DROP VIEW detached_claims;
                DROP VIEW detached_claim_revisions;
                DROP TABLE detached_claim_copies;
            """)
        before = self.path.read_bytes()
        for thread in ("a", "b"):
            project = self.get(thread).json()["project"]
            self.assertEqual([i["id"] for i in project["items"]], [self.normal])
            self.assertEqual(self.get(thread, source=key).status_code, 404)
        self.assertEqual(before, self.path.read_bytes())

    def test_legacy_pending_and_branch(self) -> None:
        """较早的视图不认识已解绑版本，仍须复原复制时的限制。"""
        key = self.snapshot()
        child = self.downstream(key)
        claim_command(self.store, "a", "link", f"{child} 2 移除 {key} 1 复核")
        fork(self.store, "child", self.pid, len(self.store.timeline(self.pid)), "分支")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript("""
                DROP VIEW pending_claims;
                DROP VIEW blocked_snapshots;
                DROP TABLE snapshot_access;
                DROP VIEW detached_claims;
                DROP VIEW detached_claim_revisions;
                DROP TABLE detached_claim_copies;
                CREATE VIEW pending_claims AS
                    SELECT project_id,id FROM research_items WHERE 0;
            """)
        before = self.path.read_bytes()
        for thread in ("a", "b", "child"):
            result = self.get(thread).json()["project"]
            self.assertEqual([i["text"] for i in result["items"]], ["普通进度"])
        self.assertEqual(before, self.path.read_bytes())

    def test_legacy_before_snapshots(self) -> None:
        """尚无快照结构的项目仍能跨会话读取手记。"""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript("""
                DROP VIEW pending_claims;
                DROP VIEW blocked_snapshots;
                DROP TABLE snapshot_access;
                DROP VIEW detached_claims;
                DROP VIEW detached_claim_revisions;
                DROP TABLE detached_claim_copies;
                DROP VIEW current_claim_links;
                DROP TABLE claim_links;
                DROP TABLE item_snapshots;
            """)
        before = self.path.read_bytes()
        project = self.get("b").json()["project"]
        self.assertEqual(project["items"][0]["text"], "普通进度")
        self.assertFalse(project["items"][0]["has_source"])
        self.assertEqual(self.get("b", source=self.normal).status_code, 404)
        self.assertEqual(before, self.path.read_bytes())
