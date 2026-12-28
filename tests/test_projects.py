"""用独立临时数据库检查研究项目的隔离、版本与重启语义。"""

from __future__ import annotations

import sqlite3
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from papertrail.config import ROOT
from papertrail.project_commands import project_command
from papertrail.projects import ProjectStore


class ProjectStoreTests(unittest.TestCase):
    """项目存储不依赖模型、个人资料库或真实会话。"""

    def setUp(self) -> None:
        """每项测试从不存在的数据库文件开始。"""
        temp = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "projects.sqlite3"

    def test_create_and_bind_is_atomic_on_conflict(self) -> None:
        """已绑定会话无法借新建项目改绑，失败不应留下孤儿项目。"""
        store = ProjectStore(self.path)
        original = store.create("保留项目", thread_id="alpha")
        with self.assertRaises(ValueError):
            store.create("冲突项目", thread_id="alpha")
        reopened = ProjectStore(self.path)
        self.assertEqual(reopened.current("alpha"), original)
        self.assertEqual(reopened.list_projects(), [original])

    def test_project_commands_across_threads(self) -> None:
        """跨会话复核假设的各版来源，导出仅保留当前项目的最新记录。"""
        store = ProjectStore(self.path)
        created = project_command(store, "alpha", "create 光谱 研究")
        project = store.current("alpha")
        assert project is not None
        pid = project["id"]
        self.assertIn(pid, created)
        listing = project_command(store, "beta", "list")
        self.assertIn(pid, listing)
        self.assertIn("光谱 研究", listing)
        self.assertIsNone(store.current("beta"))
        added = project_command(store, "alpha", "add 假设 原始猜想")
        entry = store.items(pid)[0]
        key = entry["id"]
        self.assertEqual(entry["kind"], "hypothesis")
        self.assertIn(key, added)
        project_command(store, "beta", f"use {pid}")
        self.assertIn("原始猜想", project_command(store, "beta", "status"))
        revised = project_command(store, "beta", f"revise {key} 1 限定条件 A")
        self.assertIn("限定条件 A", revised)
        history = project_command(store, "alpha", f"history {key}")
        for fragment in ("原始猜想", "限定条件 A", "alpha", "beta", "v1", "v2"):
            self.assertIn(fragment, history)
        project_command(store, "gamma", "create 对照项目")
        project_command(store, "gamma", "add 问题 其他项目问题")
        exported = project_command(store, "alpha", "export")
        self.assertTrue(exported.startswith("# 光谱 研究"))
        self.assertIn("## 假设", exported)
        self.assertIn("未经核实", exported)
        self.assertIn("限定条件 A", exported)
        self.assertNotIn("原始猜想", exported)
        self.assertNotIn("其他项目问题", exported)

    def test_invalid_commands_preserve_records(self) -> None:
        """未绑定、参数错误及过期版本均不得写入项目或更改会话归属。"""
        store = ProjectStore(self.path)
        with self.assertRaises(ValueError):
            project_command(store, "alpha", "add 假设 未绑定")
        project = store.create("原项目", thread_id="alpha")
        item = store.add(project["id"], "question", "原问题", "alpha")
        key = item["id"]
        for command in (
            "create",
            "create 重复绑定",
            "list 多余",
            "export 多余",
            "use",
            "use 不存在",
            "add 未知类型 正文",
            "add 假设",
            "history",
            "history 不存在",
            f"revise {key} 1",
            f"revise {key} 0 正文",
            f"revise {key} abc 正文",
            f"revise {key} 2 超前版本",
            "unknown",
        ):
            with self.subTest(command=command), self.assertRaises(ValueError):
                project_command(store, "alpha", command)
        self.assertEqual(store.current("alpha"), project)
        self.assertEqual(store.list_projects(), [project])
        self.assertEqual(store.history(project["id"], key), [item])

    def test_timeline_uses_project_local_order(self) -> None:
        """同秒写入的多个项目版本仍可按各自序号回看。"""
        store = ProjectStore(self.path)
        a = store.create("甲", thread_id="a")["id"]
        b = store.create("乙", thread_id="b")["id"]
        item = store.add(a, "decision", "原决定", "a")["id"]
        store.add(b, "question", "其他项目", "b")
        store.add(a, "failure", "补充失败", "a")
        store.revise(a, item, 1, "修正决定", "a")
        prior = project_command(store, "a", "at 2")
        self.assertIn("原决定", prior)
        self.assertIn("补充失败", prior)
        self.assertNotIn("修正决定", prior)
        self.assertNotIn("其他项目", prior)
        self.assertNotIn("原决定", project_command(store, "a", "at 3"))
        self.assertIn("#3", project_command(store, "a", "timeline"))
        with self.assertRaises(ValueError):
            project_command(store, "a", "at 4")

    def test_concurrent_first_open(self) -> None:
        """多个独立实例同时建库和写入，所有项目均可恢复。"""
        start = threading.Barrier(4, timeout=10)

        def create(index: int) -> str:
            start.wait()
            store = ProjectStore(self.path)
            project_id = store.create(f"项目 {index}")["id"]
            store.bind(f"thread-{index}", project_id)
            return project_id

        with ThreadPoolExecutor(max_workers=4) as pool:
            ids = list(pool.map(create, range(4)))
        reopened = ProjectStore(self.path)
        self.assertEqual(len(set(ids)), 4)
        self.assertCountEqual([p["id"] for p in reopened.list_projects()], ids)
        for index, project_id in enumerate(ids):
            self.assertEqual(reopened.current(f"thread-{index}")["id"], project_id)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")

    def test_binding_and_project_isolation(self) -> None:
        """跨项目读写、无绑定写入和改绑均不得污染原项目。"""
        store = ProjectStore(self.path)
        a = store.create("第一项目")["id"]
        b = store.create("第二项目")["id"]
        store.bind("alpha", a)
        store.bind("beta", b)
        item = store.add(a, "question", "如何验证？", "alpha")
        key = item["id"]
        with self.assertRaises(ValueError):
            store.bind("alpha", b)
        for thread in ("beta", "unknown"):
            with self.subTest(thread=thread):
                with self.assertRaises(ValueError):
                    store.add(a, "decision", "越界新增", thread)
                with self.assertRaises(ValueError):
                    store.revise(a, key, 1, "越界修订", thread)
        with self.assertRaises(ValueError):
            store.revise(b, key, 1, "错误项目", "beta")
        with self.assertRaises(ValueError):
            store.history(b, key)
        reopened = ProjectStore(self.path)
        self.assertIsNone(reopened.current("unknown"))
        self.assertEqual(reopened.current("alpha")["id"], a)
        self.assertEqual(reopened.items(b), [])
        self.assertEqual(reopened.items(a), [item])
        self.assertEqual(len(reopened.history(a, key)), 1)

    def test_invalid_first_revision_rolls_back_item(self) -> None:
        """正文校验失败时不能留下无版本的孤立条目，重启后可正常写入。"""
        store = ProjectStore(self.path)
        project_id = store.create("回滚检查")["id"]
        store.bind("source", project_id)
        with self.assertRaises(ValueError):
            store.add(project_id, "failure", "   ", "source")
        with closing(sqlite3.connect(self.path)) as db:
            count = db.execute("SELECT COUNT(*) FROM research_items").fetchone()[0]
            self.assertEqual(count, 0)
        reopened = ProjectStore(self.path)
        item = reopened.add(project_id, "failure", "未能复现", "source")
        self.assertEqual(reopened.items(project_id), [item])

    def test_rejection_then_retry_after_restart(self) -> None:
        """无效写入和过期修订不占版本号，同项目另一会话可接续。"""
        store = ProjectStore(self.path)
        project_id = store.create("分类实验")["id"]
        with self.assertRaises(ValueError):
            store.create("分类实验")
        store.bind("first", project_id)
        store.bind("second", project_id)
        with self.assertRaises(ValueError):
            store.add(project_id, "invalid", "无效类型", "first")
        item = store.add(project_id, "hypothesis", "初始假设", "first")
        key = item["id"]
        self.assertEqual(item["version"], 1)
        store.revise(project_id, key, 1, "补充条件", "second")
        with self.assertRaises(ValueError):
            store.revise(project_id, key, 1, "过期修改", "first")
        reopened = ProjectStore(self.path)
        self.assertEqual([p["name"] for p in reopened.list_projects()], ["分类实验"])
        self.assertEqual(reopened.items(project_id)[0]["text"], "补充条件")
        latest = reopened.revise(project_id, key, 2, "限定范围", "first")
        self.assertEqual(latest["version"], 3)
        self.assertEqual(latest["id"], key)
        self.assertEqual(latest["kind"], "hypothesis")
        self.assertEqual(reopened.items(project_id), [latest])
        self.assertEqual(
            [
                (r["version"], r["text"], r["thread_id"])
                for r in reopened.history(project_id, key)
            ],
            [
                (1, "初始假设", "first"),
                (2, "补充条件", "second"),
                (3, "限定范围", "first"),
            ],
        )

    def test_competing_revisions_have_one_winner(self) -> None:
        """同一版本的并发修订只能提交一次，失败方不得改变历史。"""
        store = ProjectStore(self.path)
        project_id = store.create("对照实验")["id"]
        for thread in ("left", "right"):
            store.bind(thread, project_id)
        key = store.add(project_id, "finding", "待复核", "left")["id"]
        start = threading.Barrier(2, timeout=10)

        def revise(thread: str) -> str | None:
            writer = ProjectStore(self.path)
            start.wait()
            try:
                writer.revise(project_id, key, 1, f"结果-{thread}", thread)
            except ValueError:
                return None
            return thread

        with ThreadPoolExecutor(max_workers=2) as pool:
            winners = [t for t in pool.map(revise, ("left", "right")) if t]
        self.assertEqual(len(winners), 1)
        reopened = ProjectStore(self.path)
        latest = reopened.items(project_id)[0]
        self.assertEqual(latest["version"], 2)
        self.assertEqual(latest["thread_id"], winners[0])
        self.assertEqual(latest["text"], f"结果-{winners[0]}")
        history = reopened.history(project_id, key)
        self.assertCountEqual([r["version"] for r in history], [1, 2])
