"""使用独立临时目录验证并发、归档、范围过滤和向量故障恢复。"""

from __future__ import annotations

import hashlib
import sqlite3
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
    messages_to_dict,
)
from qdrant_client import QdrantClient

from papertrail.config import ROOT, Settings
from papertrail.context import build_context
from papertrail.jobs import JobStore
from papertrail.library import PaperLibrary
from papertrail.library_vectors import vector_coverage
from papertrail.sessions import SessionStore
from papertrail.storage import open_sqlite
from tests.helpers import FakeEmbedder


class StorageTests(unittest.TestCase):
    """覆盖冷启动竞争、连接超时，以及失败事务重试。"""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_concurrent_first_open(self) -> None:
        """不预热 WAL，四个线程同时打开同一批新库。"""
        with ThreadPoolExecutor(max_workers=4) as pool:
            for n in range(6):
                directory = self.root / str(n)
                start = threading.Barrier(4, timeout=10)

                def open_both(index: int) -> None:
                    start.wait()
                    JobStore(directory).create("test", {"index": index})
                    SessionStore(directory).acquire(str(index), "owner")

                list(pool.map(open_both, range(4)))
                jobs = JobStore(directory)
                self.assertEqual(len(jobs.list()), 4)
                with closing(jobs.connect()) as db:
                    self.assertEqual(
                        db.execute("PRAGMA journal_mode").fetchone()[0], "wal"
                    )
                    self.assertEqual(
                        db.execute("PRAGMA busy_timeout").fetchone()[0], 15000
                    )
                    self.assertEqual(
                        db.execute("PRAGMA integrity_check").fetchone()[0], "ok"
                    )

    def test_timeout_preserves_old_database(self) -> None:
        """持锁时普通连接仍可读，切换超时后可重试。"""
        file = self.root / "locked.db"
        with closing(sqlite3.connect(file)) as writer:
            writer.execute("CREATE TABLE example(id INTEGER)")
            writer.execute("BEGIN IMMEDIATE")
            with closing(open_sqlite(file)) as reader:
                self.assertIsNone(reader.execute("SELECT * FROM example").fetchone())
            with self.assertRaisesRegex(sqlite3.OperationalError, "locked"):
                open_sqlite(file, wal=True, timeout=0.02)
            writer.rollback()
        with closing(open_sqlite(file, wal=True)) as db:
            self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "wal")

    def test_archive_rollback(self) -> None:
        """回滚不能吞掉待写事件，成功后相同历史不重新哈希。"""
        store = SessionStore(self.root)
        store.acquire("s", "owner")
        state = {
            "scope_id": "a",
            "messages": messages_to_dict([HumanMessage(content="one")]),
            "context_events_pending": [
                {
                    "target_id": "x",
                    "action": "compact",
                    "original": "origin",
                    "payload": {"text": "summary"},
                }
            ],
        }
        with self.assertRaises(RuntimeError):
            store.save("s", "expired", state)
        self.assertEqual(len(state["context_events_pending"]), 1)
        self.assertEqual(store.context_action_history("s", "a", "x"), [])
        store.save("s", "owner", state)
        with patch(
            "papertrail.sessions.hashlib.sha256", wraps=hashlib.sha256
        ) as digest:
            store.save("s", "owner", state)
            self.assertEqual(digest.call_count, 0)
            state["messages"][0]["data"]["content"] = "two"
            store.save("s", "owner", state)
            self.assertEqual(digest.call_count, 1)
        self.assertEqual(len(store.context_action_history("s", "a", "x")), 1)
        self.assertEqual(
            store.context_original("s", "a", state["messages"][0]["data"]["id"]), "one"
        )
        self.assertIsNone(store.context_original("s", "b", "x"))

    def test_recall_not_immediately_recompressed(self) -> None:
        """明确请求的长回读窗口保留末尾证据。"""
        messages = messages_to_dict(
            [
                HumanMessage(content="re-read"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "manage_context",
                            "id": "c",
                            "args": {"action": "recall"},
                        }
                    ],
                ),
                ToolMessage(
                    content="data " * 3800 + "TAIL",
                    name="manage_context",
                    tool_call_id="c",
                ),
            ]
        )
        packed, _ = build_context(
            dict(
                messages=messages,
                scope={},
                notes={},
                evidence={},
                search_calls=0,
                tool_calls=1,
                model_rounds=1,
            ),
            Settings(),
            [],
        )
        self.assertTrue(packed[-2].content.endswith("TAIL"))


class RetrievalTests(unittest.TestCase):
    """验证索引迁移、复用、冷启动恢复和范围语义。"""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.settings = Settings(data_dir=self.root / "data", embedding_dimensions=4)
        self.lib = PaperLibrary(self.settings, FakeEmbedder())
        self.addCleanup(self.lib.close)
        self.path = self.root / "article.txt"
        self.path.write_text("alignment with source", encoding="utf-8")
        self.paper = self.lib.ingest(self.path)["paper_id"]

    def test_validate_once_and_preserve_scope(self) -> None:
        self.path.write_text("alignment on other", encoding="utf8")
        other = self.lib.ingest(self.path, keyword_only=True)["paper_id"]
        with patch.object(self.lib, "list_papers", side_effect=AssertionError):
            results = self.lib.search("alignment", [self.paper] * 100)
            self.assertEqual([r["paper_id"] for r in results["matches"]], [self.paper])
            self.assertEqual(self.lib.search("alignment", [])["matches"], [])
            with self.assertRaises(ValueError):
                self.lib.search("alignment", [other, "absent"])
            with self.assertRaises(ValueError):
                self.lib.search("alignment", [other] * 501)
            self.assertEqual(
                [
                    p["paper_id"]
                    for p in self.lib.read_full_papers([other, self.paper, other])[
                        "papers"
                    ]
                ],
                [other, self.paper],
            )
        self.assertEqual(
            vector_coverage(self.lib._connect, self.settings, [other]), (1, 0)
        )
        self.assertEqual(
            vector_coverage(self.lib._connect, self.settings, None), (2, 1)
        )
        self.lib.embed_pending(other)
        self.assertEqual(
            vector_coverage(self.lib._connect, self.settings, [other]), (1, 1)
        )

    def test_reuse_and_invalidate(self) -> None:
        wanted = self.lib.search("alignment", mode="dense")["matches"]
        self.lib.close()
        with patch.object(QdrantClient, "upsert", side_effect=AssertionError):
            self.assertEqual(
                self.lib.search("alignment", mode="dense")["matches"], wanted
            )
            self.lib.search("alignment alternate query", mode="dense")
        self.path.write_text("alignment from a new paper", encoding="utf8")
        other = self.lib.ingest(self.path)["paper_id"]
        self.assertEqual(
            self.lib.search("alignment", [other], mode="dense")["matches"][0][
                "paper_id"
            ],
            other,
        )
        self.lib.vector_client.delete_collection(self.lib.collection)
        self.lib.close()
        self.assertTrue(self.lib.search("alignment", mode="dense")["matches"])

    def test_interrupted_index_rebuilt(self) -> None:
        """首次写入异常不留下错误的完成标记。"""
        with patch.object(QdrantClient, "upsert", side_effect=OSError("disk")):
            result = self.lib.search("alignment", [self.paper])
            self.assertEqual(result["mode"], "keyword")
        self.assertIsNone(self.lib.vector_client)
        self.assertTrue(self.lib.search("alignment", mode="dense")["matches"])

    def test_legacy_hash_backfill(self) -> None:
        """没有哈希辅助表的老库，在打开后用原始正文补齐。"""
        legacy = self.root / "legacy"
        legacy.mkdir()
        with closing(sqlite3.connect(legacy / "library.sqlite3")) as db, db:
            db.execute(
                "CREATE TABLE passages(chunk_id TEXT PRIMARY KEY,"
                "paper_id TEXT,page INTEGER,text TEXT)"
            )
            db.execute("INSERT INTO passages VALUES ('id','p',1,'abc')")
            db.execute("INSERT INTO passages VALUES ('aa','a',1,'other')")
            db.execute("PRAGMA user_version=1")
        old = PaperLibrary(Settings(data_dir=legacy))
        self.addCleanup(old.close)
        with closing(old._connect()) as db:
            self.assertEqual(
                db.execute(
                    "SELECT text_hash FROM passage_hashes WHERE chunk_id='id'"
                ).fetchone()[0],
                hashlib.sha256(b"abc").hexdigest(),
            )
            self.assertEqual(
                [
                    r[0]
                    for r in db.execute(
                        "SELECT chunk_id FROM passage_hashes ORDER BY rowid"
                    )
                ],
                ["id", "aa"],
            )
