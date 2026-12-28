"""用合成来源和修订历史验证密集版本、非连续恢复与多分支汇合。"""

from __future__ import annotations

import sqlite3
import statistics
import subprocess
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from papertrail.projects import ProjectStore

_LINK = "INSERT INTO claim_links VALUES ('p',?,?,?,1,'支持','test',0,0)"
_HISTORY = "SELECT id,version FROM detached_claim_revisions ORDER BY id,version"
_PENDING = "SELECT id FROM pending_claims ORDER BY id"


def _seed(db: sqlite3.Connection, texts: list[str], width: int) -> None:
    """为单个判断建立两个来源、独立同文记录和可选的菱形复制链。"""
    db.execute("INSERT INTO projects VALUES ('p','synthetic')")
    db.execute("INSERT INTO project_threads(thread_id,project_id) VALUES ('t','p')")
    for key in ("a", "b", "main", "other", "end", *(f"x{i}" for i in range(width))):
        snapshot = key in ("a", "b")
        db.execute(
            "INSERT INTO research_items VALUES (?,'p',?)",
            (key, "finding" if snapshot else "decision"),
        )
        db.executemany(
            "INSERT INTO item_revisions(project_id,id,version,text,thread_id)"
            " VALUES ('p',?,?,?,'t')",
            (
                (key, n, body)
                for n, body in enumerate(texts if key == "main" else texts[:1], 1)
            ),
        )
        if snapshot:
            db.execute(
                "INSERT INTO item_snapshots VALUES "
                "(?,'p','t','s',?,?,'finding',1,'{}')",
                (key, key, key),
            )
            db.execute("INSERT INTO snapshot_access VALUES (?,'[]')", (key,))
    db.execute(_LINK, ("main", 1, "a"))
    for i in range(width):
        db.execute(
            "INSERT INTO detached_claim_copies VALUES ('main',?,?,1)",
            (len(texts), f"x{i}"),
        )
        db.execute(_LINK, ("end", 1, f"x{i}"))


def measure_density() -> None:
    """手动对比同一临时库旧、新视图的结果与五次中位耗时。

    Notes
    -----
    从 Git 读取旧版 SQL 文本，不执行旧版 Python。每个查询预热一次，
    完整比较各版本和当前待复核集合，计时不含建库、写入和迁移。
    """
    old = (
        subprocess.check_output(
            ["git", "show", "7e12c71:papertrail/project_lineage.py"], encoding="utf-8"
        )
        .split('_DETACHED = """')[1]
        .split('"""')[0]
    )
    for size, period, width in ((8, 2, 0), (650, 1, 0), (652, 3, 640), (650, 650, 0)):
        with TemporaryDirectory() as temp:
            store = ProjectStore(Path(temp) / "projects.sqlite3")
            with store._transaction(write=True) as db:
                _seed(db, [f"body{i % period}" for i in range(size)], width)
                db.execute("DROP VIEW detached_claim_revisions")
                db.execute("CREATE VIEW detached_claim_revisions AS " + old)
            expected = {}
            for phase in ("old", "new"):
                if phase == "new":
                    store = ProjectStore(store.path)
                with store._transaction() as db:
                    for query in (_HISTORY, _PENDING):
                        rows = db.execute(query).fetchall()
                        assert expected.setdefault(query, rows) == rows
                        times = []
                        for _ in range(5):
                            start = time.perf_counter()
                            actual = db.execute(query).fetchall()
                            times.append(1000 * (time.perf_counter() - start))
                            assert actual == rows
                        print(
                            size,
                            period,
                            width,
                            phase,
                            len(rows),
                            round(statistics.median(times), 3),
                        )


class DensityTests(unittest.TestCase):
    """来源限制按可达版本和来源分别传播。"""

    def setUp(self) -> None:
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = ProjectStore(Path(self.temp.name) / "projects.sqlite3")

    def test_dense_diamond_and_cycle(self) -> None:
        """所有同文后继均受限，菱形复制后回指不得重复展开。"""
        with self.store._transaction(write=True) as db:
            _seed(db, ["A"] * 650, 640)
            db.row_factory = None
            db.execute("INSERT INTO detached_claim_copies VALUES ('end',1,'main',2)")
            expected = {("main", v) for v in range(2, 651)}
            expected.update((f"x{i}", 1) for i in range(640))
            expected.add(("end", 1))
            self.assertEqual(set(db.execute(_HISTORY)), expected)
            self.assertEqual(set(db.execute(_PENDING)), {(k,) for k, _ in expected})

    def test_restore_after_intervening_text_and_relink(self) -> None:
        """后加的来源不污染早期版本；只重挂其中一项不能解除全部限制。"""
        with self.store._transaction(write=True) as db:
            _seed(db, list("ABACABAA"), 0)
            db.row_factory = None
            db.execute(_LINK, ("main", 3, "a"))
            db.execute(_LINK, ("main", 3, "b"))
            db.execute(_LINK, ("main", 7, "a"))
            for key in ("a", "b"):
                db.execute(_LINK, ("main", 8, key))
            self.assertEqual(list(db.execute(_HISTORY)), [("main", 5), ("main", 7)])
            self.assertEqual(list(db.execute(_PENDING)), [])
            db.execute(
                "UPDATE snapshot_access SET grants='[\"inactive\"]' WHERE item_id='b'"
            )
            self.assertEqual(list(db.execute(_PENDING)), [("b",), ("main",)])

    def test_replace_only_old_view_once(self) -> None:
        """已有复制映射原样保留，重复打开不再改写架构。"""
        with self.store._transaction(write=True) as db:
            _seed(db, ["A", "B", "A"], 1)
            db.execute("DROP VIEW detached_claim_revisions")
            db.execute(
                "CREATE VIEW detached_claim_revisions AS "
                "SELECT r.project_id,r.id,r.version FROM item_revisions x "
                "JOIN item_revisions old ON old.id=x.id AND old.version=x.version "
                "JOIN item_revisions r ON r.id=x.id "
                "AND r.version>x.version AND r.text=old.text"
            )
        prior = None
        for attempt in range(2):
            with ProjectStore(self.store.path)._transaction() as db:
                db.row_factory = None
                self.assertEqual(
                    list(db.execute(_HISTORY)), [("end", 1), ("main", 3), ("x0", 1)]
                )
                version = db.execute("PRAGMA schema_version").fetchone()[0]
                if attempt:
                    self.assertEqual(version, prior)
                prior = version
