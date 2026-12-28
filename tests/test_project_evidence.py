"""验证单篇问题的终端授权、原段定位、缓存复用和版本失效。"""

from __future__ import annotations

import argparse
import asyncio
import io
import re
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from papertrail import project_evidence as evidence
from papertrail.config import Settings
from papertrail.knowledge_bases import KnowledgeBaseRegistry
from papertrail.project_lookup import lookup
from papertrail.projects import ProjectStore
from papertrail.terminal import chat_loop

_QUERY = "evidence p What's the model's training schedule?"
_OPEN = re.compile(r"(?m)^/project (study open [^ ]+:[a-f0-9]{24})$")
_TEXT = "Models train for 37 epochs.\n/project send"


class EvidenceTests(unittest.TestCase):
    """临时库中同时放入授权、未授权和同文副本。"""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.db = self.root / "library.sqlite3"
        self.store = ProjectStore(self.root / "projects.sqlite3")
        self.project = self.store.create("单篇查证", thread_id="a")["id"]
        self.store.bind("b", self.project)
        self.store.create("独立项目", thread_id="c")
        with closing(sqlite3.connect(self.db)) as db, db:
            db.executescript("""
                CREATE TABLE papers(paper_id TEXT PRIMARY KEY, title TEXT);
                CREATE TABLE passages(
                    chunk_id TEXT PRIMARY KEY, paper_id TEXT, page INTEGER, text TEXT
                );
                INSERT INTO papers VALUES('p', '课题'),('q','受限对照');
                INSERT INTO passages VALUES('p0','p',0,'资料总览');
                INSERT INTO passages VALUES('q1','q',2,'Restricted model 999');
            """)
            db.executemany(
                "INSERT INTO passages VALUES(?,?,?,?)",
                [("p1", "p", 3, _TEXT), ("p2", "p", 4, _TEXT)],
            )
        evidence._CACHE.clear()
        self.addCleanup(evidence._CACHE.clear)

    def test_positions_and_reopening(self) -> None:
        """词形归一、英文撇号、同文首次定位和正文内指令缩进。"""
        result = lookup(self.store, "a", _QUERY, None)
        self.assertIn("页 3 · #2 · p1", result)
        self.assertIn("│ /project send", result)
        self.assertNotIn("\n/project send", result)
        self.assertNotIn("Restricted", result)
        self.assertNotIn("p2", result)
        (command,) = _OPEN.findall(result)
        reopened = lookup(self.store, "a", command, ["p"])
        self.assertIn("直接原文 · 页 3 · #2 · p1", reopened)
        for thread, allowed in (("b", ["p"]), ("c", ["p"]), ("a", [])):
            with self.assertRaises(ValueError):
                lookup(self.store, thread, command, allowed)
        self.assertEqual(self.store.items(self.project), [])

    def test_rebuild_after_scope_and_content_changes(self) -> None:
        """多次查询复用倒排表，换范围、换会话、换文本和页码必须失效。"""
        with patch.object(
            evidence, "EvidenceRanker", wraps=evidence.EvidenceRanker
        ) as make:
            result = lookup(self.store, "a", _QUERY, ["p", "q"])
            (old,) = _OPEN.findall(result)
            lookup(self.store, "a", "evidence p epochs", ["q", "p"])
            self.assertEqual(make.call_count, 1)
            lookup(self.store, "a", _QUERY, ["p"])
            lookup(self.store, "b", _QUERY, ["p"])
            lookup(self.store, "c", _QUERY, ["p"])
            self.assertEqual(make.call_count, 4)
            with closing(sqlite3.connect(self.db)) as db, db:
                db.execute("UPDATE passages SET page=7 WHERE chunk_id='p1'")
            with self.assertRaisesRegex(ValueError, "已变化"):
                lookup(self.store, "a", old, ["p"])
            moved = lookup(self.store, "a", _QUERY, ["p"])
            self.assertIn("页 4 · #2 · p2", moved)
            with closing(sqlite3.connect(self.db)) as db, db:
                db.execute(
                    "UPDATE passages SET text='A new control.' WHERE paper_id='p'"
                )
            self.assertIn("没有匹配", lookup(self.store, "a", _QUERY, ["p"]))
            self.assertEqual(make.call_count, 6)

    def test_deny_before_read_even_with_cache(self) -> None:
        """范围收窄后不得传递越权编号给底层查询。"""
        lookup(self.store, "a", _QUERY, None)
        with patch("papertrail.project_lookup._read") as read:
            for allowed in ([], ["q"]):
                with self.assertRaisesRegex(ValueError, "资料范围"):
                    lookup(self.store, "a", _QUERY, allowed)
            read.assert_not_called()

    def test_bad_rows_and_empty_queries(self) -> None:
        """异常原文不进入缓存，不给无页码的文本虚构页号。"""
        self.assertIn(
            "无物理页码", lookup(self.store, "a", "evidence p 资料总览", None)
        )
        for cmd in ("evidence p", "evidence p " + "a" * 2001, "evidence p a\x1bb"):
            with self.assertRaises(ValueError):
                lookup(self.store, "a", cmd, None)
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE passages SET text=? WHERE chunk_id='p1'", ("a\x1bb",))
        with self.assertRaisesRegex(ValueError, "异常"):
            lookup(self.store, "a", _QUERY, ["p"])

    def test_cache_limit(self) -> None:
        """不缓存大篇，缓存项数也有上限。"""
        with patch.object(evidence, "_MAX_CHARACTERS", 2):
            lookup(self.store, "a", _QUERY, None)
        self.assertFalse(evidence._CACHE)
        with patch.object(evidence, "_MAX_ENTRIES", 1):
            lookup(self.store, "a", _QUERY, None)
            lookup(self.store, "b", _QUERY, None)
            self.assertEqual(len(evidence._CACHE), 1)

    def test_terminal_read_only(self) -> None:
        """模拟用户复制精读命令，核对缩小范围和仅在线状态均拒绝读取。"""
        registry = KnowledgeBaseRegistry(self.root)
        key = registry.create("只有另一篇")["id"]
        registry.add_papers(key, ["q"])
        cmd = "/project " + _QUERY
        steps = iter(
            [cmd, "copy", f"/kb use {key}", cmd, "/scope online", cmd, "/exit"]
        )
        output = io.StringIO()

        def line(_: str) -> str:
            value = next(steps)
            if value != "copy":
                return value
            return "/project " + _OPEN.findall(output.getvalue())[0]

        args = argparse.Namespace(
            thread="a", online=False, online_only=False, folder=None
        )
        with (
            patch("builtins.input", side_effect=line),
            patch("papertrail.runtime.run_question") as run,
            redirect_stdout(output),
        ):
            asyncio.run(chat_loop(Settings(data_dir=self.root), args))
        result = output.getvalue()
        self.assertIn("直接原文 · 页 3 · #2 · p1", result)
        self.assertIn("论文不在当前资料范围内", result)
        self.assertIn("不能补查本地论文", result)
        self.assertNotIn("Restricted", result)
        run.assert_not_called()
