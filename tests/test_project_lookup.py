"""以临时文献库验证单篇查找、确认收录与项目矩阵回查。"""

from __future__ import annotations

import argparse
import asyncio
import io
import re
import shlex
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from papertrail.config import ROOT, Settings
from papertrail.project_commands import project_command
from papertrail.project_lookup import lookup
from papertrail.projects import ProjectStore
from papertrail.terminal import chat_loop

_FIND = "find p 训练轮数 epochs"
_HIT = "The model ran for 120 EPOCHS with fixed seeds."


class ProjectLookupTests(unittest.TestCase):
    """任一预览均只读取临时数据，确认时应重新核对来源和权限。"""

    def setUp(self) -> None:
        """绑定项目会话，文献库由用例按需创建。"""
        temp = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.addCleanup(temp.cleanup)
        self.library = Path(temp.name) / "library.sqlite3"
        self.store = ProjectStore(Path(temp.name) / "projects.sqlite3")
        self.pid = self.store.create("训练对照", thread_id="a")["id"]

    def _seed(self) -> None:
        """相邻行故意穿插其他论文，命中词大小写与查询不同。"""
        with closing(sqlite3.connect(self.library)) as db, db:
            db.executescript(
                """
                CREATE TABLE papers(paper_id TEXT PRIMARY KEY, title TEXT);
                CREATE TABLE passages(
                    chunk_id TEXT PRIMARY KEY, paper_id TEXT, page INTEGER, text TEXT
                );
                INSERT INTO papers VALUES ('p', '训练研究'), ('q', '无关研究');
                """
            )
            db.executemany(
                "INSERT INTO passages VALUES (?, ?, ?, ?)",
                [
                    ("p1", "p", 1, "远处的背景信息"),
                    ("p2", "p", 2, "相邻前段提到超参数"),
                    ("q1", "q", 1, "外篇实验训练了 999 epochs。"),
                    ("p3", "p", 2, _HIT),
                    ("q2", "q", 2, "外篇的其他记录"),
                    ("p4", "p", 3, "相邻后段说明收敛情况"),
                    ("p5", "p", 3, "远处的结论"),
                ],
            )

    def _accept(self, preview: str) -> str:
        """从实际预览中提取可复制的确认命令，去掉终端前缀。"""
        match = re.search(r"(?m)^/project (accept [0-9a-f]{16} .+)$", preview)
        self.assertIsNotNone(match, preview)
        assert match is not None
        self.assertEqual(shlex.split(match.group(1))[2:], ["p", "训练轮数", "epochs"])
        return match.group(1)

    def test_preview_shows_only_same_paper_neighbors(self) -> None:
        """大小写无关查找只展示单篇命中与前后各一段，不预先写入。"""
        self._seed()
        preview = lookup(self.store, "a", _FIND, None)
        self._accept(preview)
        for text in ("相邻前段", _HIT, "相邻后段"):
            self.assertIn(text, preview)
        for text in ("远处", "外篇", "999 epochs"):
            self.assertNotIn(text, preview)
        self.assertEqual(self.store.items(self.pid), [])

    def test_tracking_survives_restart_and_scope_changes(self) -> None:
        """重启后只报变化，收窄范围不输出旧资料标识。"""
        self._seed()
        key = self.store.add(self.pid, "question", "训练多久", "a")["id"]
        rule = f"watch {key} 轮数 epochs"
        scan = f"scan {key}"
        lookup(self.store, "a", rule, None)
        initial = lookup(self.store, "a", scan, None)
        self.assertIn("训练研究", initial)
        self.assertIn("无关研究", initial)
        self.assertIn("/project read p 3", initial)
        reopened = ProjectStore(self.store.path)
        lookup(reopened, "a", rule, None)
        self.assertNotIn("/project read", lookup(reopened, "a", scan, None))
        limited = lookup(reopened, "a", scan + " all", ["p"])
        self.assertNotIn("无关研究", limited)
        self.assertNotIn("/project read q", limited)
        self.assertIn("已有", limited)
        with closing(sqlite3.connect(self.library)) as db, db:
            db.execute("UPDATE passages SET text='45 epochs' WHERE chunk_id='p3'")
        self.assertIn("变化 · 训练研究", lookup(reopened, "a", scan, ["p"]))
        self.assertNotIn("训练研究", lookup(reopened, "a", scan, []))
        self.assertIn("新增 · 训练研究", lookup(reopened, "a", scan, ["p"]))
        with closing(sqlite3.connect(self.library)) as db, db:
            db.execute("DELETE FROM passages WHERE paper_id='p'")
        removed = lookup(reopened, "a", scan, ["p"])
        self.assertIn("不再可见", removed)
        self.assertNotIn("训练研究", removed)
        self.assertEqual(len(reopened.timeline(self.pid)), 1)

    def test_watched_hit_after_top_five_can_be_confirmed(self) -> None:
        """追踪结果可直接定位第六处命中，不受普通预览上限影响。"""
        self._seed()
        with closing(sqlite3.connect(self.library)) as db, db:
            db.executemany(
                "INSERT INTO passages VALUES (?, 'p', 9, ?)",
                [(f"z{i}", f"Test {i} epochs") for i in range(5)],
            )
        item = self.store.add(self.pid, "question", "训练多久", "a")
        key = item["id"]
        lookup(self.store, "a", f"watch {key} 轮数 epochs", ["p"])
        output = lookup(self.store, "a", f"scan {key}", ["p"])
        query = output.splitlines()[-1].removeprefix("/project ")
        preview = lookup(self.store, "a", query, ["p"])
        self.assertIn("命中 #10", preview)
        command = preview.splitlines()[-1].removeprefix("/project ")
        lookup(self.store, "a", command, ["p"])
        self.assertIn("Test 4 epochs", self.store.items(self.pid)[0]["text"])

    def test_tracking_rule_is_bound_to_question_version(self) -> None:
        """修订问题后旧词不自动沿用，项目和会话边界分别校验。"""
        self._seed()
        key = self.store.add(self.pid, "question", "训练多久", "a")["id"]
        other = self.store.add(self.pid, "decision", "固定", "a")["id"]
        self.store.create("另一项目", thread_id="x")
        self.store.bind("b", self.pid)
        scan = f"scan {key}"
        rule = f"watch {key} 训练 epochs"
        lookup(self.store, "a", rule, None)
        for thread, cmd in (("x", scan), ("x", rule), ("a", f"watch {other} a b")):
            with self.assertRaises(ValueError):
                lookup(self.store, thread, cmd, None)
        for thread in ("a", "b"):
            self.assertIn("新增", lookup(self.store, thread, scan, ["p"]))
        self.store.revise(self.pid, key, 1, "新问题", "a")
        with self.assertRaises(ValueError):
            lookup(self.store, "b", scan, None)
        lookup(self.store, "a", rule, None)
        self.assertIn("新增", lookup(self.store, "a", scan, ["p"]))
        lookup(self.store, "a", f"unwatch {key}", None)
        self.assertNotIn(key, lookup(self.store, "a", "watches", None))
        with self.assertRaises(ValueError):
            lookup(self.store, "b", scan, None)

    def test_tracking_failure_preserves_progress(self) -> None:
        """模拟索引不可用和扫描期间改词，失败不能覆盖有效进度。"""
        self._seed()
        key = self.store.add(self.pid, "question", "问题", "a")["id"]
        scan = f"scan {key}"
        lookup(self.store, "a", f"watch {key} 训练 epochs", None)
        lookup(self.store, "a", scan, ["p"])
        with patch("papertrail.project_watch._matches", side_effect=ValueError):
            with self.assertRaises(ValueError):
                lookup(self.store, "a", scan, None)
        self.assertNotIn("/project read", lookup(self.store, "a", scan, ["p"]))

        def change(*_: object) -> dict:
            lookup(self.store, "a", f"watch {key} 训练 seeds", None)
            return {}

        with patch("papertrail.project_watch._matches", side_effect=change):
            with self.assertRaises(ValueError):
                lookup(self.store, "a", scan, None)
        self.assertIn("新增", lookup(self.store, "a", scan, ["p"]))

    def test_miss_never_proposes_accept(self) -> None:
        """只出现在外篇的词不得成为当前论文的候选。"""
        self._seed()
        missing = lookup(self.store, "a", "find p 训练轮数 外篇", None)
        self.assertIn("未命中", missing)
        self.assertNotIn("/project accept", missing)
        self.assertEqual(self.store.items(self.pid), [])

    def test_terminal_confirmation_and_online_rejection(self) -> None:
        """真实终端循环可复制命令，切至在线模式时禁止访问本地文献。"""
        self._seed()
        output = io.StringIO()
        args = argparse.Namespace(
            thread="a", online=False, online_only=False, folder=None
        )
        settings = Settings(data_dir=self.store.path.parent)
        steps = iter(
            [
                "/project " + _FIND,
                "confirm",
                "/scope online",
                "/project read p 1",
                "/exit",
            ]
        )

        def next_line(_: str) -> str:
            step = next(steps)
            if step == "confirm":
                return "/project " + self._accept(output.getvalue())
            return step

        with (
            patch("builtins.input", side_effect=next_line),
            patch("papertrail.runtime.run_question") as run,
            redirect_stdout(output),
        ):
            asyncio.run(chat_loop(settings, args))
        run.assert_not_called()
        self.assertIn("不能补查本地论文", output.getvalue())
        self.assertEqual(len(self.store.items(self.pid)), 1)

    def test_paging_does_not_cross_papers(self) -> None:
        """连续阅读按单篇顺序分页，越界不返回别的资料。"""
        self._seed()
        page = lookup(self.store, "a", "read p 1", ["p"])
        self.assertIn("/project read p 4", page)
        self.assertNotIn("外篇", page)
        self.assertNotIn("相邻后段", page)
        self.assertIn("相邻后段", lookup(self.store, "a", "read p 4", ["p"]))
        for arg, scope in (("read p 1", []), ("read p 0", None), ("read p 99", None)):
            with self.assertRaises(ValueError):
                lookup(self.store, "a", arg, scope)

    def test_section_navigation_and_fallback(self) -> None:
        """过滤中英文标题、同页去重、拒绝越界，识别失败时提供首段入口。"""
        self._seed()
        with closing(sqlite3.connect(self.library)) as db, db:
            db.execute("UPDATE passages SET text='第一章 引言' WHERE chunk_id='p1'")
            db.execute(
                "UPDATE passages SET text=? WHERE page=2 AND paper_id='p'",
                ("3.2 Experimental setup\nThe experiment is described below.",),
            )
            db.execute("UPDATE passages SET text='References' WHERE paper_id='q'")
        cmd = "read p sections"
        all_titles = lookup(self.store, "a", cmd, ["p"])
        self.assertEqual(all_titles.count("Experimental setup"), 1)
        self.assertIn("第一章 引言", all_titles)
        self.assertNotIn("References", all_titles)
        selected = lookup(self.store, "a", cmd + " SETUP", ["p"])
        self.assertNotIn("引言", selected)
        self.assertIn("/project read p 2", selected)
        fallback = lookup(self.store, "a", cmd + " method", ["p"])
        self.assertIn("/project read p 1", fallback)
        with self.assertRaises(ValueError):
            lookup(self.store, "a", cmd, [])
        self.assertFalse(self.store.items(self.pid))

    def test_confirmation_is_idempotent_and_visible_in_matrix(self) -> None:
        """重启后重复确认只生成一个版本，真实矩阵及单元格仍可定位依据。"""
        self._seed()
        command = self._accept(lookup(self.store, "a", _FIND, ["p"]))
        lookup(self.store, "a", command, ["p"])
        store = ProjectStore(self.store.path)
        lookup(store, "a", command, ["p"])
        items = store.items(self.pid)
        self.assertEqual(len(items), 1)
        item = items[0]
        self.assertEqual(item["kind"], "finding")
        self.assertEqual(item["version"], 1)
        source = store.snapshot(self.pid, item["id"])
        self.assertEqual(source["payload"]["section"], "训练轮数")
        self.assertEqual({e["paper_id"] for e in source["evidence"]}, {"p"})
        self.assertEqual([e["chunk_id"] for e in source["evidence"]], ["p3"])
        matrix = project_command(store, "a", "matrix 训练轮数")
        cell = project_command(store, "a", "cell p 训练轮数")
        for value in ("训练轮数", "训练研究", item["id"]):
            self.assertIn(value, matrix)
        for value in (item["id"], "p3", _HIT):
            self.assertIn(value, cell)
        self.assertNotIn("外篇", cell)

    def test_changed_source_invalidates_confirmation(self) -> None:
        """原片段的查询词仍然匹配，但实验数字变化后必须重新预览。"""
        self._seed()
        command = self._accept(lookup(self.store, "a", _FIND, None))
        with closing(sqlite3.connect(self.library)) as db, db:
            db.execute(
                "UPDATE passages SET text=? WHERE chunk_id='p3'",
                (_HIT.replace("120", "240"),),
            )
        with self.assertRaises(ValueError):
            lookup(self.store, "a", command, None)
        self.assertEqual(self.store.items(self.pid), [])
        new_preview = lookup(self.store, "a", _FIND, None)
        self.assertIn("240", new_preview)
        self.assertNotEqual(self._accept(new_preview), command)

    def test_scope_and_thread_are_rechecked(self) -> None:
        """查找和确认均须检查范围，同项目的其他会话也不能复用确认码。"""
        self._seed()
        self.store.bind("sibling", self.pid)
        other = self.store.create("其他研究", thread_id="b")["id"]
        command = self._accept(lookup(self.store, "a", _FIND, None))
        for action in (_FIND, command):
            for allowed in ([], ["q"]):
                with self.subTest(action=action, allowed=allowed):
                    with self.assertRaises(ValueError):
                        lookup(self.store, "a", action, allowed)
            with self.assertRaises(ValueError):
                lookup(self.store, "unbound", action, None)
        for thread in ("sibling", "b"):
            with self.subTest(thread=thread), self.assertRaises(ValueError):
                lookup(self.store, thread, command, None)
        self.assertEqual(self.store.items(self.pid), [])
        self.assertEqual(self.store.items(other), [])

    def test_missing_library_is_not_created(self) -> None:
        """库缺失时只报错，不创建空数据库或项目记录。"""
        with self.assertRaises(ValueError):
            lookup(self.store, "a", _FIND, None)
        self.assertFalse(self.library.exists())
        self.assertEqual(self.store.items(self.pid), [])
