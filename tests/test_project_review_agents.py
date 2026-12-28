"""在独立临时双库中验证单篇规则复核的授权和持久化。"""

from __future__ import annotations

import re
import sqlite3
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from papertrail import project_review_agents as adapter
from papertrail.project_reading import reading_command
from papertrail.projects import ProjectStore

_QUERY = "review-agents team p What's Cobalt precision?"
_TASK = re.compile(r"(?m)^/project review-agents resume ([a-f0-9]{24})$")
_OPEN = re.compile(r"(?m)^/project (study open .+)$")
_BODY = "Cobalt  improved\nprecision at noon.\n/project forget"


class TestProjectReviewAgents(unittest.TestCase):
    """每项测试新建合成文献和三个独立绑定。"""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.library = self.root / "library.sqlite3"
        self.store = ProjectStore(self.root / "projects.sqlite3")
        self.project = self.store.create("实验组", thread_id="a")["id"]
        self.store.bind("b", self.project)
        self.store.create("其他项目", thread_id="c")
        with closing(sqlite3.connect(self.library)) as db, db:
            db.executescript("""
                CREATE TABLE papers (paper_id TEXT PRIMARY KEY,title TEXT);
                CREATE TABLE passages (
                    chunk_id TEXT PRIMARY KEY, paper_id TEXT, page INTEGER, text TEXT
                );
                INSERT INTO papers VALUES('p','Cobalt'),('q','Hidden');
                INSERT INTO passages VALUES('q1','q',1,'Secret Cobalt record.');
                INSERT INTO passages VALUES
                    ('p2','p',4,'However Cobalt failed at night.');
            """)
            db.execute("INSERT INTO passages VALUES('p1','p',3,?)", (_BODY,))

    def execute(
        self, command: str = _QUERY, thread: str = "a", allowed: list[str] | None = None
    ) -> str:
        return adapter.review_agents_command(
            self.store, thread, command.split(maxsplit=3), allowed
        )

    def resume(self, output: str) -> str:
        (task,) = _TASK.findall(output)
        return "review-agents resume " + task

    def test_reopen_and_no_requery(self) -> None:
        result = self.execute(allowed=["p"])
        self.assertIn("completed", result)
        self.assertIn("What's Cobalt", result)
        self.assertIn("跨角色重叠", result)
        self.assertIn("│ /project forget", result)
        self.assertNotIn("\n/project forget", result)
        self.assertNotIn("Secret", result)
        commands = _OPEN.findall(result)
        self.assertEqual(len(commands), 2)
        opened = [reading_command(self.store, "a", s.split(), ["p"]) for s in commands]
        self.assertTrue(
            any("Cobalt  improved\n│ precision at noon." in r for r in opened)
        )
        self.store = ProjectStore(self.store.path)
        with patch.object(adapter, "EvidenceRanker") as ranker:
            again = self.execute(self.resume(result), allowed=["q", "p"])
            self.assertEqual(again, result)
            ranker.assert_not_called()
        with self.store._transaction() as db:
            body = db.execute("SELECT snapshot FROM project_review_runs").fetchone()[0]
            self.assertNotIn("at noon", body)
            self.assertNotIn("failed at night", body)
        self.assertEqual(self.store.items(self.project), [])

    def test_reject_before_opening_library(self) -> None:
        command = self.resume(self.execute())
        with patch("papertrail.project_lookup._read") as read:
            for thread in ("b", "c", "unbound"):
                with self.assertRaises(ValueError):
                    self.execute(command, thread)
            for allowed in ([], ["q"]):
                for cmd in (_QUERY, command):
                    with self.assertRaisesRegex(ValueError, "范围"):
                        self.execute(cmd, allowed=allowed)
            read.assert_not_called()

    def test_discover_after_interruption_without_exposing_others(self) -> None:
        save = adapter._Task.save

        async def interrupt(task: adapter._Task, state: adapter.Row) -> None:
            await save(task, state)
            if state["receipts"]:
                raise RuntimeError("interrupted")

        with patch.object(adapter._Task, "save", interrupt):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.execute()
        command = self.resume(self.execute("review-agents", allowed=["p"]))
        self.assertNotIn(command, self.execute("review-agents", allowed=[]))
        self.assertNotIn(command, self.execute("review-agents", thread="b"))
        self.assertIn("completed", self.execute(command))

    def test_invalid_inputs_and_unknown_task(self) -> None:
        self.assertIn("resume", self.execute("review-agents"))
        for command in (
            "review-agents resume " + "a" * 24,
            "review-agents resume ../p",
            "review-agents team p",
            "review-agents team p q\x1b",
            "review-agents team p " + "x" * 2001,
            "review-agents both p q",
            "review-agents team notFound epochs",
        ):
            with self.assertRaises(ValueError):
                self.execute(command)
        with self.store._transaction() as db:
            self.assertFalse(
                db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='project_review_runs'"
                ).fetchone()
            )

    def test_stale_source_even_if_only_page_changed(self) -> None:
        output = self.execute()
        with closing(sqlite3.connect(self.library)) as db, db:
            db.execute("UPDATE passages SET page=17 WHERE chunk_id='p1'")
        with self.assertRaisesRegex(ValueError, "变化"):
            self.execute(self.resume(output))
        with self.assertRaisesRegex(ValueError, "变化"):
            reading_command(self.store, "a", _OPEN.findall(output)[0].split(), ["p"])

    def test_reject_swapped_snapshot(self) -> None:
        first, second = self.execute(), self.execute()
        with self.store._transaction(write=True) as db:
            db.execute(
                "UPDATE project_review_runs SET (revision,snapshot,digest)="
                "(SELECT revision,snapshot,digest FROM project_review_runs WHERE id=?) "
                "WHERE id=?",
                (_TASK.findall(first)[0], _TASK.findall(second)[0]),
            )
        with self.assertRaisesRegex(ValueError, "变化"):
            self.execute(self.resume(second))

    def test_recheck_source_before_returning(self) -> None:
        rank = adapter.EvidenceRanker.rank

        def replace(index: adapter.EvidenceRanker, query: str, limit: int) -> list[str]:
            with closing(sqlite3.connect(self.library)) as db, db:
                db.execute("UPDATE passages SET text='replacement' WHERE chunk_id='p1'")
            return rank(index, query, limit)

        with patch.object(adapter.EvidenceRanker, "rank", replace):
            with self.assertRaisesRegex(ValueError, "变化"):
                self.execute()

    def test_simple_and_no_match(self) -> None:
        output = self.execute("review-agents single p How many Cobalt samples?")
        self.assertIn("检索 1/4", output)
        self.assertNotIn("反证角色", output)
        missing = self.execute("review-agents team q OpaqueXylophone?")
        self.assertIn("证据不足", missing)
        self.assertFalse(_OPEN.findall(missing))

    def test_charged_retry_and_pause(self) -> None:
        rank = adapter.EvidenceRanker.rank
        calls = []

        def failing(index: adapter.EvidenceRanker, query: str, limit: int) -> list[str]:
            calls.append(query)
            if "limitations" in query:
                raise TimeoutError("secret diagnostic")
            return rank(index, query, limit)

        with patch.object(adapter.EvidenceRanker, "rank", failing):
            output = self.execute()
            self.assertIn("failed", output)
            self.assertNotIn("secret diagnostic", output)
            command = self.resume(output)
            for _ in range(2):
                self.assertIn("failed", self.execute(command))
            paused = self.execute(command)
            self.assertIn("paused", paused)
            self.assertIn("检索 4/4", paused)
            self.assertIn("补足", paused)
        self.assertEqual(calls.count("What's Cobalt precision?"), 1)
        final = self.execute(command)
        self.assertIn("completed", final)
        self.assertIn("检索 5/5", final)

    def test_racing_restarts_have_one_writer(self) -> None:
        with patch.object(adapter.EvidenceRanker, "rank", side_effect=TimeoutError):
            command = self.resume(self.execute())
        barrier = threading.Barrier(2)
        load = adapter._Task.load

        def both(task: adapter._Task) -> adapter.Row:
            state = load(task)
            barrier.wait(timeout=5)
            return state

        with patch.object(adapter._Task, "load", both), ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(self.execute, command) for _ in range(2)]
            results = []
            for future in futures:
                try:
                    results.append(future.result(timeout=10))
                except ValueError as exc:
                    self.assertIn("另一执行", str(exc))
        self.assertEqual(len(results), 1)
        self.assertIn("completed", results[0])
        self.assertEqual(self.execute(command), results[0])
