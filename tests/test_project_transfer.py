"""验证从真实本地检索发现到跨问题迁移假设的预览和确认边界。"""

from __future__ import annotations

import argparse
import asyncio
import io
import re
import shlex
import sqlite3
import unittest
from contextlib import closing, redirect_stdout
from unittest.mock import patch

from papertrail.config import Settings
from papertrail.project_commands import project_command
from papertrail.project_lookup import lookup
from papertrail.projects import ProjectStore
from papertrail.terminal import chat_loop
from tests import test_project_lookup as fixtures


class ProjectTransferTests(unittest.TestCase):
    """使用临时文献库和实际收录命令，避免直接伪造发现快照。"""

    def setUp(self) -> None:
        """从论文 p 收录训练轮数，再添加待解决的研究问题。"""
        fixture = fixtures.ProjectLookupTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture._seed()
        self.store = fixture.store
        self.pid = fixture.pid
        self.library = fixture.library
        found = lookup(self.store, "a", "find p 训练轮数 epochs", ["p"])
        lookup(self.store, "a", fixture._accept(found), ["p"])
        self.finding = self.store.items(self.pid)[0]["id"]
        question = self.store.add(self.pid, "question", "如何控制训练时长？", "a")
        self.question = question["id"]
        self.fields = [
            self.finding,
            self.question,
            "固定 120 轮比较模块差异",
            "数据划分与样本量相同",
            "同种子比较 A 和 B",
            "差异未超过 1 个百分点",
        ]
        self.command = shlex.join(["transfer", *self.fields])

    def _preview(self) -> str:
        """仅使用预览实际提供的可复制命令，检查带空格字段不丢失。"""
        before = self.store.timeline(self.pid)
        output = lookup(self.store, "a", self.command, ["p"])
        self.assertEqual(self.store.timeline(self.pid), before)
        commands = re.findall(r"(?m)^/project (transfer-save [0-9a-f]{16} .+)$", output)
        self.assertEqual(len(commands), 1, output)
        self.assertEqual(shlex.split(commands[0])[2:], self.fields)
        return commands[0]

    def test_restart_and_repeat_preserve_one_hypothesis_and_its_source(self) -> None:
        """预览后重启可确认，再重启重试不重复写入，首版原文可回查。"""
        command = self._preview()
        for _ in range(2):
            self.store = ProjectStore(self.store.path)
            lookup(self.store, "a", command, ["p"])
        rows = self.store.items(self.pid)
        self.assertEqual(len(rows), 3)
        hypotheses = [row for row in rows if row["kind"] == "hypothesis"]
        self.assertEqual(len(hypotheses), 1)
        item = hypotheses[0]
        self.assertEqual(item["version"], 1)
        for text in self.fields[2:]:
            self.assertIn(text, item["text"])
        source = project_command(self.store, "a", f"source {item['id']}")
        self.assertIn("p3", source)
        self.assertIn(fixtures._HIT, source)
        self.assertNotIn("外篇", source)

    def test_terminal_preview_is_copyable(self) -> None:
        """终端原样输出长确认命令，不向云模型传递输入。"""
        output = io.StringIO()
        args = argparse.Namespace(
            thread="a", online=False, online_only=False, folder=None
        )
        steps = iter(["/project " + self.command, "confirm", "/exit"])

        def next_line(_: str) -> str:
            step = next(steps)
            if step != "confirm":
                return step
            return next(
                line
                for line in output.getvalue().splitlines()
                if line.startswith("/project transfer-save ")
            )

        with (
            patch("builtins.input", side_effect=next_line),
            patch("papertrail.runtime.run_question") as run,
            redirect_stdout(output),
        ):
            asyncio.run(chat_loop(Settings(data_dir=self.library.parent), args))
        run.assert_not_called()
        self.assertEqual(len(self.store.items(self.pid)), 3)

    def _review(self, stance: str) -> None:
        """追加一条经过完整预览流程的人工意见。"""
        preview = project_command(
            self.store, "a", f"review {self.finding} 1 {stance} 对照条件需复查"
        )
        project_command(
            self.store, "a", preview.splitlines()[-1].removeprefix("/project ")
        )

    def test_new_opinion_invalidates_preview_but_not_identity(self) -> None:
        """复核改变时重看最新意见，不覆盖历史迁移或重复保存。"""
        before = self._preview()
        self._review("反驳")
        with self.assertRaisesRegex(ValueError, "人工复核"):
            lookup(self.store, "a", before, ["p"])
        preview = lookup(self.store, "a", self.command, ["p"])
        self.assertIn("反驳 · 对照条件需复查", preview)
        lookup(self.store, "a", self._preview(), ["p"])
        key = self.store.items(self.pid)[0]["id"]
        self._review("证据不足")
        lookup(self.store, "a", self._preview(), ["p"])
        self.assertEqual(len(self.store.items(self.pid)), 3)
        history = project_command(self.store, "a", f"source {key}")
        self.assertIn("迁移后人工复核已更新", history)
        self.assertIn("迁移时人工复核 #1", history)

    def test_review_after_confirmation_token_check(self) -> None:
        """提交事务内仍须拦截最新意见变化。"""
        command = self._preview()
        save = self.store.save_snapshot

        def review_first(*args: object, **kwargs: object) -> object:
            self._review("反驳")
            return save(*args, **kwargs)

        with patch.object(self.store, "save_snapshot", side_effect=review_first):
            with self.assertRaisesRegex(ValueError, "人工复核"):
                lookup(self.store, "a", command, ["p"])
        self.assertEqual(len(self.store.items(self.pid)), 2)

    def test_old_verdict_not_applied_to_rewritten_finding(self) -> None:
        """曾经审核通过不能代替对修订版的检查。"""
        self._review("支持")
        self.store.revise(self.pid, self.finding, 1, "新发现", "a")
        preview = lookup(self.store, "a", self.command, ["p"])
        self.assertIn("旧版本", preview)
        self.assertNotIn("支持 · 对照条件", preview)

    def test_race_after_preview(self) -> None:
        """模拟校验确认码后另一连接写入新问题版本。"""
        command = self._preview()
        save = self.store.save_snapshot

        def update_first(*args: object, **kwargs: object) -> object:
            other = ProjectStore(self.store.path)
            other.revise(self.pid, self.question, 1, "变更后的问题", "a")
            return save(*args, **kwargs)

        with patch.object(self.store, "save_snapshot", side_effect=update_first):
            with self.assertRaisesRegex(ValueError, "重新预览"):
                lookup(self.store, "a", command, ["p"])
        self.assertEqual(len(self.store.items(self.pid)), 2)

    def test_second_session_and_source_revision(self) -> None:
        """确认码不能跨会话，重新预览后复用原假设并保留用户修订。"""
        cmd = self._preview()
        self.store.bind("b", self.pid)
        with self.assertRaises(ValueError):
            lookup(self.store, "b", cmd, ["p"])
        lookup(self.store, "a", cmd, ["p"])
        item = self.store.items(self.pid)[0]["id"]
        self.store.revise(self.pid, item, 1, "修订后的假设", "a")
        preview = lookup(self.store, "b", self.command, ["p"])
        lookup(
            self.store, "b", preview.splitlines()[-1].removeprefix("/project "), ["p"]
        )
        self.assertEqual(len(self.store.items(self.pid)), 3)
        self.assertEqual(self.store.history(self.pid, item)[-1]["text"], "修订后的假设")
        self.store.revise(self.pid, self.question, 1, "另一个问题", "a")
        report = project_command(self.store, "a", "source " + item)
        self.assertIn("已修订至 v2", report)
        self.assertIn("如何控制训练时长", report)

    def test_shrinking_scope_blocks_preview_and_confirmation(self) -> None:
        """确认时重新检查实际权限，空范围不能视为不限制。"""
        confirmation = self._preview()
        for command in (self.command, confirmation):
            for allowed in ([], ["q"]):
                with self.subTest(command=command, allowed=allowed):
                    with self.assertRaises(ValueError):
                        lookup(self.store, "a", command, allowed)
        self.assertEqual(len(self.store.timeline(self.pid)), 2)

    def test_manual_finding_without_snapshot_is_rejected(self) -> None:
        """手工发现即使包含正确原文，也不能替代首版来源。"""
        manual = self.store.add(self.pid, "finding", fixtures._HIT, "a")
        command = shlex.join(["transfer", manual["id"], *self.fields[1:]])
        with self.assertRaises(ValueError):
            lookup(self.store, "a", command, ["p"])
        self.assertEqual(len(self.store.timeline(self.pid)), 3)

    def test_revised_question_invalidates_preview(self) -> None:
        """问题在预览后发生变化，旧确认码不得用于新问题版本。"""
        confirmation = self._preview()
        self.store.revise(self.pid, self.question, 1, "如何判断是否收敛？", "a")
        with self.assertRaises(ValueError):
            lookup(self.store, "a", confirmation, ["p"])
        self.assertEqual(len(self.store.timeline(self.pid)), 3)

    def test_changed_source_invalidates_preview(self) -> None:
        """保留原片段编号但改变实验数字，拒绝依赖过时证据的确认。"""
        confirmation = self._preview()
        with closing(sqlite3.connect(self.library)) as db, db:
            db.execute(
                "UPDATE passages SET text=? WHERE chunk_id='p3'",
                (fixtures._HIT.replace("120", "200"),),
            )
        with self.assertRaises(ValueError):
            lookup(self.store, "a", confirmation, ["p"])
        self.assertEqual(len(self.store.timeline(self.pid)), 2)

    def test_token_binds_all_four_proposed_fields(self) -> None:
        """任意迁移字段被改写时，原确认码均应失效。"""
        original = shlex.split(self._preview())
        for index in range(4, 8):
            changed = original.copy()
            changed[index] += " 新增条件"
            with self.subTest(index=index), self.assertRaises(ValueError):
                lookup(self.store, "a", shlex.join(changed), ["p"])
        self.assertEqual(len(self.store.timeline(self.pid)), 2)
