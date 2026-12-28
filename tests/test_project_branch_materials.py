"""用隔离库验证历史派生、材料预览、来源停用和重开后的版本边界。"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import re
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from papertrail.config import Settings
from papertrail.project_branches import fork, merge
from papertrail.project_commands import project_command
from papertrail.project_lookup import lookup
from papertrail.projects import ProjectStore
from papertrail.terminal import chat_loop


class BranchMaterialTests(unittest.TestCase):
    """主线先登记条件，只在临时项目内增加材料和合并关系。"""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = ProjectStore(self.root / "projects.sqlite3")
        self.main = self.store.create("主线", thread_id="m")["id"]
        self.constraint = self.store.add(self.main, "constraint", "仅限域A", "m")["id"]
        self.path = self.root / "private log.csv"
        self.path.write_text(
            "method,dataset,dataset_version,split,epochs,metric,seed,value\n"
            "A,T,v1,val,50,F1,7,80\n",
            encoding="utf8",
        )

    def cmd(self, raw: str, thread: str = "m") -> str:
        return project_command(self.store, thread, raw.removeprefix("/project "))

    def register(self, thread: str = "m") -> str:
        preview = self.cmd(f'record-run "{self.path}" 2', thread)
        response = self.cmd(preview.splitlines()[-1], thread)
        return re.findall(r"show-run ([a-f0-9]{12})", response)[0]

    def child(self, through: int = 1) -> str:
        return fork(self.store, "b", self.main, through, "独立分支")["id"]

    def record(self, thread: str = "b") -> str:
        with closing(sqlite3.connect(self.root / "library.sqlite3")) as db, db:
            db.executescript("""
               CREATE TABLE papers(paper_id TEXT PRIMARY KEY,title TEXT);
               CREATE TABLE passages(chunk_id TEXT PRIMARY KEY,paper_id TEXT,
                    page INTEGER,text TEXT);
               INSERT INTO papers VALUES('P','合成短文');
               INSERT INTO passages VALUES('C','P',1,'保密原文 结果 8');
            """)
        preview = lookup(self.store, thread, "find P 观察 结果", ["P"])
        accept = preview.splitlines()[-1].removeprefix("/project ")
        result = lookup(self.store, thread, accept, ["P"])
        return re.findall(r"摘录 ([a-f0-9]{12})", result)[0]

    def with_dependency(self) -> str:
        branch = self.child()
        source = self.store.items(branch)[0]["id"]
        target = self.store.add(branch, "decision", "按计划执行", "b")["id"]
        self.cmd(f"link {target} 1 限定 {source} 1 条件不可改变", "b")
        return branch

    def test_parent_dependency_changes_expire_confirmation(self) -> None:
        """分支只改决策，父项目更新上游条件也必须改变签名。"""
        branch = self.with_dependency()
        plan = merge(self.store, "m", branch)
        command = f"merge {branch}"
        original = self.cmd(command)
        self.assertIn("条件不可改变", original)
        self.assertIn("适用条件 · 仅限域A", original)
        self.store.revise(self.main, self.constraint, 1, "限制改成域B", "m")
        with self.assertRaisesRegex(ValueError, "过期"):
            merge(self.store, "m", branch, plan["token"])
        self.assertEqual(len(self.store.items(self.main)), 1)
        fresh = self.cmd(command)
        self.assertIn("已从 v1 改为 v2", fresh)
        self.assertIn("限制改成域B", fresh)
        self.cmd(f"{command} {fresh.split()[-1]}")
        self.store = ProjectStore(self.store.path)
        decision = next(
            r["id"] for r in self.store.items(self.main) if r["kind"] == "decision"
        )
        self.assertIn(decision, self.cmd("pending"))
        self.assertIn("跨分支待确认", self.cmd(f"basis {decision}"))
        self.assertIn("条件不可改变", self.cmd("materials"))

    def test_parent_retired_dependency_blocks_retry(self) -> None:
        branch = self.with_dependency()
        old = merge(self.store, "m", branch)["token"]
        self.cmd(f"retire {self.constraint} 1 不适用")
        for token in (None, old):
            with self.assertRaisesRegex(ValueError, "已停用"):
                merge(self.store, "m", branch, token)
        self.assertEqual(len(self.store.items(self.main)), 1)

    def test_branch_retirement_after_preview(self) -> None:
        branch = self.with_dependency()
        old = merge(self.store, "m", branch)["token"]
        source = next(
            r["id"] for r in self.store.items(branch) if r["kind"] == "constraint"
        )
        self.cmd(f"retire {source} 1 取消", "b")
        with self.assertRaisesRegex(ValueError, "已停用"):
            merge(self.store, "m", branch, old)
        self.assertEqual(len(self.store.items(self.main)), 1)

    def test_unrelated_parent_note_does_not_cancel(self) -> None:
        branch = self.with_dependency()
        token = merge(self.store, "m", branch)["token"]
        self.store.add(self.main, "goal", "无关后续事项", "m")
        self.assertTrue(merge(self.store, "m", branch, token)["applied"])

    def test_revised_experiment_stays_revised_after_fork(self) -> None:
        run = self.register()
        self.store.revise(self.main, run, 1, "有误需暂缓使用", "m")
        branch = self.child(3)
        mapped = next(r for r in self.store.items(branch) if r["kind"] == "experiment")
        key = mapped["id"]
        self.assertEqual(mapped["version"], 2)
        self.assertEqual(
            self.store.history(branch, key)[0]["text"],
            self.store.history(self.main, run)[0]["text"],
        )
        self.assertIn("当前手记 v2", self.cmd("show-run " + key, "b"))
        self.assertIn("手记已修订", self.cmd("materials", "b"))
        self.assertNotIn("show-run", self.cmd("weekly", "b"))
        self.assertFalse(merge(self.store, "m", branch)["changes"])
        self.store.revise(branch, key, 2, "保留修订", "b")
        plan = merge(self.store, "m", branch)
        merge(self.store, "m", branch, plan["token"])
        self.assertIn("当前手记 v3", self.cmd("show-run " + run))

    def test_revised_experiment_stays_revised_after_merge(self) -> None:
        branch = self.child()
        run = self.register("b")
        self.store.revise(branch, run, 1, "修改说明", "b")
        self.path.rename(self.root / "offline.csv")
        preview = self.cmd("merge " + branch)
        self.assertNotIn("private", preview)
        self.assertIn("登记实验 v1", preview)
        self.assertIn("手记已修订", preview)
        result = self.cmd("merge " + branch + " " + preview.split()[-1])
        key = re.findall(r"→ 父项目 ([0-9a-f]{12}) v2", result)[0]
        self.store = ProjectStore(self.store.path)
        self.assertIn("F1 80", self.cmd("show-run " + key))
        self.assertIn("当前手记 v2", self.cmd("show-run " + key))
        self.assertNotIn("show-run", self.cmd("weekly"))
        self.assertIn("暂无待合并", self.cmd("merge " + branch))

    def test_corrupt_experiment_blocks_entire_merge(self) -> None:
        branch = self.child()
        run = self.register("b")
        self.store.add(branch, "progress", "独立内容", "b")
        token = merge(self.store, "m", branch)["token"]
        with self.store._transaction(write=True) as db:
            db.execute("UPDATE experiment_snapshots SET line=3 WHERE item_id=?", (run,))
        with self.assertRaisesRegex(ValueError, "损坏"):
            merge(self.store, "m", branch, token)
        self.assertEqual(len(self.store.items(self.main)), 1)

    def test_paper_permissions_and_tamper(self) -> None:
        branch = self.child()
        source = self.record()
        preview = self.cmd("merge " + branch)
        self.assertNotIn("保密原文", preview)
        self.assertIn("论文 P · 片段 C", preview)
        self.assertIn("论文摘录已隐藏", preview)
        self.assertNotIn("保密原文", self.cmd("materials", "b"))
        with self.assertRaisesRegex(ValueError, "范围"):
            lookup(self.store, "m", "read P 1", [])
        with self.assertRaisesRegex(ValueError, "绑定"):
            self.cmd("materials", "other")
        with self.store._transaction(write=True) as db:
            row = db.execute(
                "SELECT source_json FROM item_snapshots WHERE item_id=?", (source,)
            ).fetchone()
            data = json.loads(row[0])
            data["evidence"][0]["text"] = "替换后的片段"
            db.execute(
                "UPDATE item_snapshots SET source_json=? WHERE item_id=?",
                (json.dumps(data), source),
            )
        with self.assertRaisesRegex(ValueError, "摘要"):
            self.cmd(f"merge {branch} {preview.split()[-1]}")
        with self.assertRaisesRegex(ValueError, "未找到"):
            self.store.snapshot(self.main, source)
        self.assertEqual(self.store.evidence_index(self.main), [])
        self.assertEqual(len(self.store.items(self.main)), 1)

    def test_historical_paper_and_conflict(self) -> None:
        source = self.record("m")
        self.store.revise(self.main, source, 1, "当前私有文本", "m")
        branch = self.child(3)
        copy = next(r for r in self.store.items(branch) if r["kind"] == "finding")
        self.assertEqual(copy["version"], 2)
        self.store.revise(branch, copy["id"], 2, "分支私有文本", "b")
        self.store.revise(self.main, source, 2, "主线私有文本", "m")
        preview = self.cmd(f"merge {branch}")
        self.assertIn("整批暂停", preview)
        self.assertNotIn("私有文本", preview)
        self.cmd(f"resolve {copy['id']} 3 3 人工核实", "b")
        plan = merge(self.store, "m", branch)
        merge(self.store, "m", branch, plan["token"])
        self.assertEqual(self.store.history(self.main, source)[-1]["text"], "人工核实")
        self.assertEqual(
            self.store.snapshot(self.main, source),
            self.store.snapshot(branch, copy["id"]),
        )
        with self.assertRaisesRegex(ValueError, "范围"):
            lookup(self.store, "m", "read P 1", [])

    def test_terminal_materials_and_merge(self) -> None:
        branch = self.child()
        run = self.register("b")
        self.record()
        output = io.StringIO()
        steps = iter(
            [f"/project merge {branch}", "confirm", "/project materials", "/exit"]
        )

        def keyboard(_: str) -> str:
            text = next(steps)
            if text != "confirm":
                return text
            return re.findall(
                r"/project merge [0-9a-f]{12} [0-9a-f]{16}", output.getvalue()
            )[-1]

        with (
            patch("builtins.input", side_effect=keyboard),
            patch("papertrail.runtime.run_question") as model,
            redirect_stdout(output),
        ):
            args = argparse.Namespace(
                thread="m", online=False, online_only=False, folder=None
            )
            asyncio.run(chat_loop(Settings(data_dir=self.root), args))
        model.assert_not_called()
        text = output.getvalue()
        self.assertIn("已合并 2 条", text)
        self.assertIn("项目材料", text)
        self.assertIn(f"分支 {run}", text)
        self.assertNotIn("保密原文", text)
        self.assertNotIn("private log", text)
