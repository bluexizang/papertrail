"""从实际单篇摘录验证研究发现的人工复核、版本隔离和并发确认。"""

from __future__ import annotations

import argparse
import asyncio
import io
import shlex
import sqlite3
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, redirect_stdout
from unittest.mock import patch

from papertrail.claim_review import passage_digest
from papertrail.config import Settings
from papertrail.project_capture import capture_answer
from papertrail.project_commands import project_command
from papertrail.projects import ProjectStore
from papertrail.terminal import chat_loop
from tests import test_project_transfer as fixtures
from tests.test_project_capture import _answer_state

_REASON = "原文明确记录了训练轮数"


class FindingReviewTests(unittest.TestCase):
    """组合真实临时文献库夹具，不重复收集迁移测试。"""

    def setUp(self) -> None:
        """使用有来源快照的真实发现和本地会话绑定。"""
        fixture = fixtures.ProjectTransferTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.store = fixture.store
        self.pid = fixture.pid
        self.key = fixture.finding
        self.library = fixture.library

    def _history(self) -> str:
        """读取全部人工复核记录。"""
        return project_command(self.store, "a", f"reviews {self.key}")

    def _preview(self, stance: str = "支持", reason: str = _REASON) -> str:
        """预览不改变复核记录，确认命令须完整保留输入。"""
        before = self._history()
        args = [self.key, "1", stance, reason]
        output = project_command(self.store, "a", "review " + " ".join(args))
        self.assertEqual(self._history(), before)
        line = output.strip().splitlines()[-1]
        self.assertRegex(line, r"^/project review-save [0-9a-f]{16} ")
        self.assertEqual(shlex.split(line)[3:], args)
        return line.removeprefix("/project ")

    def test_new_review_suspends_linked_decision_without_rewriting_text(self) -> None:
        """发现正文版本未改，人工作出新的复核意见也要暂停相关判断。"""
        decision = self.store.add(self.pid, "decision", "先保持当前训练轮数", "a")["id"]
        project_command(
            self.store, "a", f"link {decision} 1 支持 {self.key} 1 参考当前论文"
        )
        self.assertNotIn(decision, project_command(self.store, "a", "pending"))
        confirmation = self._preview("证据不足", "尚未确认数据划分")
        project_command(self.store, "a", confirmation)
        self.assertIn(decision, project_command(self.store, "a", "pending"))
        self.assertIn(
            "复核意见已更新", project_command(self.store, "a", f"basis {decision}")
        )
        project_command(
            self.store, "a", f"link {decision} 2 限定 {self.key} 1 仅作为待核前提"
        )
        self.assertNotIn(decision, project_command(self.store, "a", "pending"))

    def test_terminal_confirmation(self) -> None:
        """长理由含空格时可直接复制终端命令，不触发模型。"""
        output = io.StringIO()
        reason = "需要核查 A 与 B 的训练条件 " * 6
        steps = iter(
            [f"/project review {self.key} 1 证据不足 {reason}", "save", "/exit"]
        )

        def next_line(_: str) -> str:
            step = next(steps)
            if step == "save":
                return next(
                    line
                    for line in output.getvalue().splitlines()
                    if line.startswith("/project review-save ")
                )
            return step

        args = argparse.Namespace(
            thread="a", online=False, online_only=False, folder=None
        )
        with (
            patch("builtins.input", side_effect=next_line),
            patch("papertrail.runtime.run_question") as run,
            redirect_stdout(output),
        ):
            asyncio.run(chat_loop(Settings(data_dir=self.library.parent), args))
        run.assert_not_called()
        self.assertIn(reason.strip(), self._history())

    def test_model_opinions_are_bound_to_exact_source(self) -> None:
        """只附带同片段同正文的模型意见，人工判断可以不同。"""
        state = _answer_state()
        key = "p:1"
        digest = passage_digest(state["evidence"][key])
        state["plan"] = {
            label: {
                "claim": label,
                "reviews": {
                    key: {
                        "chunk_id": key,
                        "call_id": "a",
                        "stance": "refutes",
                        "reason": "缺少条件",
                    }
                },
                "receipts": [{"call_id": "a", "digests": {key: value}}],
            }
            for label, value in (("原主张", digest), ("另一版本", "wrong"))
        }
        self.key = capture_answer(self.store, "a", state, "finding", 1)["id"]
        project_command(self.store, "a", self._preview("支持", "仅限验证集"))
        report = self._history()
        self.assertIn("模型意见", report)
        self.assertIn("反驳", report)
        self.assertIn("支持 · 仅限验证集", report)
        self.assertNotIn("另一版本", report)

    def test_preview_restart_and_retry_are_idempotent(self) -> None:
        """重启前后重复确认只记一次判断，不改正文版本或来源快照。"""
        timeline = self.store.timeline(self.pid)
        source = self.store.snapshot(self.pid, self.key)
        confirmation = self._preview()
        self.assertNotIn(_REASON, self._history())
        for _ in range(2):
            self.store = ProjectStore(self.store.path)
            project_command(self.store, "a", confirmation)
        history = self._history()
        self.assertEqual(history.count(_REASON), 1)
        self.assertIn("支持", history)
        self.assertEqual(self.store.timeline(self.pid), timeline)
        self.assertEqual(self.store.snapshot(self.pid, self.key), source)

    def test_revised_finding_rejects_stale_confirmation(self) -> None:
        """当前正文版本变更后，不允许将此前预览应用到新版本。"""
        confirmation = self._preview("反驳", "与本次实验设置不一致")
        self.store.revise(self.pid, self.key, 1, "新增比较条件", "a")
        with self.assertRaises(ValueError):
            project_command(self.store, "a", confirmation)
        self.assertNotIn("与本次实验设置不一致", self._history())

    def test_review_remains_attached_to_historical_version(self) -> None:
        """修订前的复核仍可见，明确属于早期版本。"""
        project_command(self.store, "a", self._preview())
        self.store.revise(self.pid, self.key, 1, "修订后增加了新结论", "a")
        self.store = ProjectStore(self.store.path)
        history = self._history()
        self.assertIn(_REASON, history)
        self.assertRegex(history, r"(?:v1(?!\d)|版本\s*1(?!\d)|第\s*1\s*版)")

    def test_other_project_cannot_access_or_confirm(self) -> None:
        """即使掌握原条目编号和确认码，其他项目也不能查看或写入。"""
        self.store.create("对照研究", thread_id="other")
        confirmation = self._preview()
        for command in (
            f"review {self.key} 1 支持 {_REASON}",
            confirmation,
            f"reviews {self.key}",
        ):
            with self.subTest(command=command), self.assertRaises(ValueError):
                project_command(self.store, "other", command)
        self.assertNotIn(_REASON, self._history())

    def test_source_change_between_preview_and_confirmation(self) -> None:
        """原文定位不变但数字变化时，旧确认不能落库。"""
        confirmation = self._preview()
        with closing(sqlite3.connect(self.library)) as db, db:
            db.execute(
                "UPDATE passages SET text='Changed to 40 epochs' WHERE chunk_id='p3'"
            )
        with self.assertRaises(ValueError):
            project_command(self.store, "a", confirmation)
        self.assertNotIn(_REASON, self._history())

    def test_competing_previews_allow_one_confirmation(self) -> None:
        """两个连接同时提交不同判断，后到的旧预览须被拒绝。"""
        reasons = (_REASON, "尚未确定训练数据划分")
        commands = [
            self._preview("支持", reasons[0]),
            self._preview("证据不足", reasons[1]),
        ]
        start = threading.Barrier(2, timeout=10)

        def confirm(command: str) -> bool:
            store = ProjectStore(self.store.path)
            start.wait()
            try:
                project_command(store, "a", command)
            except ValueError:
                return False
            return True

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(confirm, commands))
        self.assertEqual(results.count(True), 1)
        history = self._history()
        for reason, success in zip(reasons, results, strict=True):
            self.assertEqual(history.count(reason), int(success))
