"""在独立本机索引验证来源漂移的预览、停用与跨会话传播。"""

from __future__ import annotations

import argparse
import asyncio
import io
import re
import sqlite3
import unittest
from contextlib import closing, redirect_stdout
from unittest.mock import patch

from papertrail.config import Settings
from papertrail.project_branches import fork
from papertrail.project_commands import project_command
from papertrail.project_lookup import lookup
from papertrail.project_memory import note_prompt
from papertrail.project_source_audit import source_audit_command
from papertrail.project_visibility import visible_messages
from papertrail.projects import ProjectStore
from papertrail.terminal import chat_loop
from tests import test_project_transfer as fixtures


class ProjectSourceAuditTests(unittest.TestCase):
    """真实收录命令创建发现，再登记一级决策和二级失败。"""

    def setUp(self) -> None:
        """每个用例均使用临时 SQLite 文件和合成论文。"""
        fixture = fixtures.ProjectTransferTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.store = fixture.store
        self.pid = fixture.pid
        self.source = fixture.finding
        self.library = fixture.library
        self.store.bind("b", self.pid)
        self.first = self.store.add(self.pid, "decision", "固定训练轮数", "a")["id"]
        self.second = self.store.add(self.pid, "failure", "旧条件不适用", "a")["id"]
        self.cmd(f"link {self.first} 1 支持 {self.source} 1 依照原文")
        self.cmd(f"link {self.second} 1 限定 {self.first} 2 实验设定")
        self.snapshot = self.store.snapshot(self.pid, self.source)
        self.original = self.snapshot["evidence"][0]["text"]

    def cmd(self, command: str) -> str:
        """复用项目命令检查实际关联与历史。"""
        return project_command(self.store, "a", command)

    def audit(
        self,
        command: str = "audit-source all",
        allowed: list[str] | None = None,
        thread: str = "a",
    ) -> str:
        """调用终端边界下的核查接口，每次传入当前授权。"""
        action, rest = command.split(maxsplit=1)
        return source_audit_command(self.store, thread, action, rest, allowed)

    def edit(self, text: str | None) -> None:
        """仅变更夹具中被引用的片段，不动项目快照。"""
        with closing(sqlite3.connect(self.library)) as db, db:
            if text is None:
                db.execute("DELETE FROM passages WHERE chunk_id='p3'")
            else:
                db.execute("UPDATE passages SET text=? WHERE chunk_id='p3'", (text,))

    def confirm_line(self, allowed: list[str] | None = None) -> str:
        """预览确认行必须可复制，预览本身不改变状态。"""
        output = self.audit(allowed=allowed)
        self.assertIn(self.first, output)
        self.assertIn(self.second, output)
        self.assertNotIn(self.first, self.cmd("pending"))
        line = output.splitlines()[-1]
        self.assertRegex(line, r"^/project audit-source-save [a-f0-9]{16} all$")
        return line.removeprefix("/project ")

    def test_changed_source_blocks_old_prompt_even_after_restore(self) -> None:
        """索引恢复与重启均不能令旧提示再次可用，历史可读。"""
        self.assertIn("一致", self.audit(f"audit-source {self.source}"))
        question = note_prompt(self.store, "b", "重试吗", key=self.second)
        old = {"type": "human", "data": {"content": question}}
        fresh = {"type": "human", "data": {"content": "新问题"}}
        self.assertEqual(visible_messages(self.store.path, "b", [old]), [old])
        self.edit("已更新的实验条件")
        save = self.confirm_line()
        self.audit(save)
        self.edit(self.original)
        self.store = ProjectStore(self.store.path)
        pending = self.cmd("pending")
        self.assertIn(self.first, pending)
        self.assertIn(self.second, pending)
        self.assertIn("旧条件不适用", self.cmd(f"history {self.second}"))
        self.assertEqual(self.store.snapshot(self.pid, self.source), self.snapshot)
        self.assertEqual(visible_messages(self.store.path, "b", [old, fresh]), [fresh])
        with self.assertRaises(ValueError):
            visible_messages(self.store.path, "b", [old])
        with self.assertRaises(ValueError):
            note_prompt(self.store, "b", "重试吗", key=self.second)
        with self.store._transaction() as db:
            row = db.execute("SELECT * FROM source_invalidations").fetchone()
        self.assertEqual((row["item_id"], row["version"]), (self.source, 1))

    def test_restored_text_requires_a_new_snapshot_in_all_branches(self) -> None:
        """改正文、回到旧时点或复用旧确认码，都不能重新激活已停用的摘录。"""

        def preview() -> str:
            result = lookup(self.store, "a", "find p 训练轮数 epochs", ["p"])
            return re.findall(r"(?m)^/project (accept .+)$", result)[0]

        old = preview()
        self.edit("更正后的训练方案")
        self.audit(self.confirm_line())
        self.edit(self.original)
        with self.assertRaisesRegex(ValueError, "已停用"):
            self.store.revise(self.pid, self.source, 1, "手改依据", "a")
        with self.assertRaisesRegex(ValueError, "已停用"):
            self.cmd(f"link {self.first} 2 支持 {self.source} 1 新判断")
        self.assertNotIn(self.source, self.cmd("matrix"))
        branch = fork(self.store, "branch", self.pid, 1, "从历史版本派生")
        copy = self.store.items(branch["id"])[0]
        with self.assertRaisesRegex(ValueError, "已停用"):
            self.store.revise(branch["id"], copy["id"], 1, "恢复", "branch")
        with self.assertRaisesRegex(ValueError, "失效"):
            lookup(self.store, "a", old, ["p"])
        command = preview()
        result = lookup(self.store, "a", command, ["p"])
        self.assertEqual(lookup(self.store, "a", command, ["p"]), result)
        new_id = re.findall("[0-9a-f]{12}", result)[0]
        self.assertNotEqual(new_id, self.source)
        self.cmd(f"link {self.first} 2 移除 {self.source} 1 原文失效")
        self.cmd(f"link {self.first} 3 支持 {new_id} 1 已核实新摘录")
        self.assertNotIn(self.first, self.cmd("pending"))
        self.assertIn(self.second, self.cmd("pending"))

    def test_terminal_preview_and_confirmation(self) -> None:
        """真正的本机终端可以逐步确认，在线限定模式不访问论文。"""
        self.edit("改变后的正文")
        command = self.confirm_line()
        for online_only in (True, False):
            output = io.StringIO()
            args = argparse.Namespace(
                thread="a", online=False, online_only=online_only, folder=None
            )
            steps = ["/project audit-source all", "/project " + command, "/exit"]
            with (
                patch("builtins.input", side_effect=steps),
                patch("papertrail.runtime.run_question") as run,
                redirect_stdout(output),
            ):
                asyncio.run(chat_loop(Settings(data_dir=self.library.parent), args))
            run.assert_not_called()
            if online_only:
                self.assertIn("仅限在线", output.getvalue())
                self.assertNotIn(self.first, self.cmd("pending"))
            else:
                self.assertIn(command, output.getvalue())
                self.assertIn(self.second, self.cmd("pending"))

    def test_missing_passage_and_scope_change(self) -> None:
        """有效索引中缺失原片段可以确认，但授权范围或会话变化须重新预览。"""
        self.edit(None)
        save = self.confirm_line(["p"])
        for allowed in ([], ["q"], None, ["p", "q"]):
            with self.subTest(allowed=allowed), self.assertRaises(ValueError):
                self.audit(save, allowed)
        self.store.create("另一项目", thread_id="other")
        for thread in ("unknown", "other", "b"):
            with self.subTest(thread=thread), self.assertRaises(ValueError):
                self.audit(save, ["p"], thread)
        self.assertNotIn(self.first, self.cmd("pending"))
        self.assertIn("片段缺失", self.audit(save, ["p"]))
        self.assertIn(self.second, self.cmd("pending"))

    def test_recheck_index_and_downstream(self) -> None:
        """第二次变化、恢复原文或新增下游时，过期确认均须拒绝。"""
        self.edit("首次改写")
        save = self.confirm_line()
        for text in ("再次修改", self.original):
            self.edit(text)
            with self.assertRaises(ValueError):
                self.audit(save)
        self.edit("首次改写")
        self.store.revise(self.pid, self.second, 2, "人工修订", "b")
        with self.assertRaises(ValueError):
            self.audit(save)
        self.assertNotIn(self.second, self.cmd("pending"))

    def test_mixed_scope_never_reads_partial_source(self) -> None:
        """多论文同一快照若有未授权部分，不能依部分片段判定整条失效。"""
        mixed = self.snapshot
        mixed["turn_id"] = "mixed"
        mixed["evidence"].append(
            dict(mixed["evidence"][0], paper_id="q", chunk_id="q1")
        )
        key = self.store.save_snapshot(self.pid, "a", "finding", "合并来源", mixed)[
            "id"
        ]
        self.cmd(f"link {self.first} 2 限定 {key} 1 双论文")
        self.edit(None)
        seen: list[str] = []
        connect = sqlite3.connect

        def traced(*args: object, **kwargs: object) -> sqlite3.Connection:
            """只记录合成索引上实际执行的读取。"""
            conn = connect(*args, **kwargs)
            if kwargs.get("uri"):
                conn.set_trace_callback(seen.append)
            return conn

        with (
            patch("sqlite3.connect", side_effect=traced),
            self.assertRaises(ValueError),
        ):
            self.audit(f"audit-source {key}", ["p"])
        self.assertFalse(any("FROM passages" in statement for statement in seen))
        self.assertNotIn(key, self.cmd("retired"))
        self.assertIn("片段缺失", self.audit(f"audit-source {key}", ["p", "q"]))

    def test_unavailable_database_and_schema_are_not_missing_evidence(self) -> None:
        """数据库缺失不得建库，结构错误不得冒充片段消失。"""
        self.edit("一次修改")
        save = self.confirm_line()
        self.library.rename(self.library.with_name("offline.sqlite3"))
        with self.assertRaises(ValueError):
            self.audit(save)
        self.assertFalse(self.library.exists())
        with closing(sqlite3.connect(self.library)) as db:
            db.execute("CREATE TABLE placeholder(id TEXT)")
        with self.assertRaises(ValueError):
            self.audit(save)
        self.assertNotIn(self.first, self.cmd("pending"))

    def test_failed_second_write_rolls_back(self) -> None:
        """人为阻断永久失效记录写入，第一笔停用也必须回滚。"""
        self.edit("另一次修改")
        save = self.confirm_line()
        with self.store._transaction(write=True) as db:
            db.execute(
                "CREATE TRIGGER fail BEFORE INSERT ON source_invalidations "
                "BEGIN SELECT RAISE(ABORT, 'fault'); END"
            )
        with self.assertRaises(sqlite3.IntegrityError):
            self.audit(save)
        self.assertNotIn(self.source, self.cmd("retired"))
        self.assertNotIn(self.first, self.cmd("pending"))
