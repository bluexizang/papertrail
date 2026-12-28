"""通过临时文献库检查组会及答辩材料的预览、确认和文件保护。"""

from __future__ import annotations

import argparse
import asyncio
import io
import shlex
import sqlite3
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from papertrail.config import Settings
from papertrail.project_commands import project_command
from papertrail.projects import ProjectStore
from papertrail.terminal import chat_loop
from tests import test_project_transfer as fixtures


class ProjectBriefTests(unittest.TestCase):
    """使用真实收录的发现、研究问题和一条未选中的项目记录。"""

    def setUp(self) -> None:
        """创建隔离项目并复用实际单篇检索的证据快照。"""
        fixture = fixtures.ProjectTransferTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.store = fixture.store
        self.pid = fixture.pid
        self.finding = fixture.finding
        self.question = fixture.question
        self.library = fixture.library
        self.exports = self.store.path.parent / "exports"
        self.excluded = self.store.add(self.pid, "decision", "未获选的内部讨论", "a")

    def _files(self) -> list[Path]:
        """检查当前项目库同级导出目录。"""
        return sorted(self.exports.glob("*.md"))

    def _preview(self, mode: str = "meeting") -> str:
        """从真实命令的最后一行提取确认指令，预览不生成文件。"""
        selection = [mode, self.finding, self.question]
        before = self.store.timeline(self.pid)
        output = project_command(self.store, "a", "brief " + " ".join(selection))
        self.assertEqual(self.store.timeline(self.pid), before)
        self.assertEqual(self._files(), [])
        self.assertNotIn(self.excluded["text"], output)
        line = output.strip().splitlines()[-1]
        self.assertRegex(line, r"^/project brief-save [0-9a-f]{16} ")
        self.assertEqual(shlex.split(line)[3:], selection)
        return line.removeprefix("/project ")

    def test_real_terminal_selection(self) -> None:
        """按原样复制终端确认行，不触发模型，也不导出未选项目。"""
        args = argparse.Namespace(
            thread="a", online=False, online_only=False, folder=None
        )
        output = io.StringIO()
        steps = iter(
            [
                f"/project brief defense {self.finding} {self.question}",
                "confirm",
                "/exit",
            ]
        )

        def next_line(_: str) -> str:
            step = next(steps)
            if step == "confirm":
                return next(
                    line
                    for line in output.getvalue().splitlines()
                    if line.startswith("/project brief-save ")
                )
            return step

        with (
            patch("builtins.input", side_effect=next_line),
            patch("papertrail.runtime.run_question") as run,
            redirect_stdout(output),
        ):
            asyncio.run(chat_loop(Settings(data_dir=self.library.parent), args))
        run.assert_not_called()
        self.assertEqual(len(self._files()), 1)
        text = self._files()[0].read_text(encoding="utf8")
        self.assertIn("**追问**", text)
        self.assertNotIn(self.excluded["text"], text)

    def test_history_and_literal_formatting(self) -> None:
        """修订后的发现不能沿用旧结论，Markdown 特殊字符作为普通正文保存。"""
        preview = project_command(
            self.store, "a", f"review {self.finding} 1 支持 初版判断"
        )
        project_command(
            self.store, "a", preview.splitlines()[-1].removeprefix("/project ")
        )
        self.store.revise(self.pid, self.finding, 1, "# 变化\n\n![图](image.png)", "a")
        manual = self.store.add(self.pid, "hypothesis", "未验证", "a")
        report = project_command(
            self.store, "a", f"brief meeting {self.finding} {manual['id']}"
        )
        self.assertIn("历史意见，需重新复核", report)
        self.assertIn("未附原文依据", report)
        self.assertIn("\n    # 变化", report)
        self.assertIn("\n    ![图](image.png)", report)
        self.assertNotIn("\n![", report)

    def test_meeting_export_and_retry_after_restart(self) -> None:
        """导出只含选中记录和原文定位，重启确认不新增或改写文件。"""
        confirmation = self._preview()
        project_command(self.store, "a", confirmation)
        self.assertEqual(len(self._files()), 1)
        path = self._files()[0]
        text = path.read_text(encoding="utf-8")
        for expected in ("如何控制训练时长？", "p3", "120 EPOCHS"):
            self.assertIn(expected, text)
        self.assertNotIn(self.excluded["text"], text)
        self.assertNotIn(self.excluded["id"], text)
        self.assertNotIn("999 epochs", text)
        original = path.read_bytes()
        timestamp = path.stat().st_mtime_ns
        reopened = ProjectStore(self.store.path)
        project_command(reopened, "a", confirmation)
        self.assertEqual(self._files(), [path])
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(path.stat().st_mtime_ns, timestamp)

    def test_defense_export_never_overwrites_author_edits(self) -> None:
        """作者补充答辩笔记后，重复确认不得覆盖或另写副本。"""
        confirmation = self._preview("defense")
        project_command(self.store, "a", confirmation)
        self.assertEqual(len(self._files()), 1)
        path = self._files()[0]
        updated = path.read_bytes() + "\n作者追加答辩笔记。".encode()
        path.write_bytes(updated)
        with self.assertRaises(ValueError):
            project_command(ProjectStore(self.store.path), "a", confirmation)
        self.assertEqual(path.read_bytes(), updated)
        self.assertEqual(self._files(), [path])

    def test_explicit_project_scoped_selection_required(self) -> None:
        """空选择与跨项目混选均应拒绝，其他项目不能复用确认码。"""
        other = self.store.create("独立研究", thread_id="b")["id"]
        foreign = self.store.add(other, "question", "外部问题", "b")
        for command in (
            "brief meeting",
            "brief defense",
            f"brief meeting {self.finding} {foreign['id']}",
        ):
            with self.subTest(command=command), self.assertRaises(ValueError):
                project_command(self.store, "a", command)
        confirmation = self._preview()
        with self.assertRaises(ValueError):
            project_command(self.store, "b", confirmation)
        self.assertEqual(self._files(), [])

    def test_upstream_revision_blocks_brief_without_changing_decision(self) -> None:
        """仅上游实验修订时，原决策版本未变也须拦截旧确认和新预览。"""
        source = self.store.add(self.pid, "experiment", "一次观测", "a")["id"]
        target = self.excluded["id"]
        project_command(self.store, "a", f"link {target} 1 支持 {source} 1 初始结果")
        command = f"brief meeting {target}"
        preview = project_command(self.store, "a", command)
        save = preview.splitlines()[-1].removeprefix("/project ")
        before = self.store.history(self.pid, target)
        self.store.revise(self.pid, source, 1, "更正观测", "a")
        reopened = ProjectStore(self.store.path)
        self.assertIn(target, project_command(reopened, "a", "pending"))
        for request in (save, command):
            with (
                self.subTest(request=request),
                self.assertRaisesRegex(ValueError, "待复核"),
            ):
                project_command(reopened, "a", request)
        self.assertEqual(reopened.history(self.pid, target), before)
        self.assertEqual(self._files(), [])

    def test_retirement_blocks_export_and_preserves_existing_file(self) -> None:
        """停用后拒绝再次导出或生成提纲，已保存的历史文件仍可查看。"""
        target = self.excluded["id"]
        command = f"brief defense {target}"
        preview = project_command(self.store, "a", command)
        save = preview.splitlines()[-1].removeprefix("/project ")
        project_command(self.store, "a", save)
        (path,) = self._files()
        original = path.read_bytes()
        project_command(self.store, "a", f"retire {target} 1 不再采用")
        for request in (save, command):
            with (
                self.subTest(request=request),
                self.assertRaisesRegex(ValueError, "停用"),
            ):
                project_command(self.store, "a", request)
        self.assertEqual(self._files(), [path])
        self.assertEqual(path.read_bytes(), original)

    def test_selected_revision_change_invalidates_confirmation(self) -> None:
        """选中问题改版后，旧预览不得直接导出。"""
        confirmation = self._preview()
        self.store.revise(self.pid, self.question, 1, "如何选择对照实验？", "a")
        with self.assertRaises(ValueError):
            project_command(self.store, "a", confirmation)
        self.assertEqual(self._files(), [])

    def test_changed_original_invalidates_confirmation(self) -> None:
        """发现的冻结快照未变，原文数字变化仍应阻止旧确认。"""
        confirmation = self._preview()
        with closing(sqlite3.connect(self.library)) as db, db:
            db.execute(
                "UPDATE passages SET text='Changed to 40 EPOCHS' WHERE chunk_id='p3'"
            )
        with self.assertRaises(ValueError):
            project_command(self.store, "a", confirmation)
        self.assertEqual(self._files(), [])

    def test_new_review_invalidates_confirmation(self) -> None:
        """正文版本不变，但作者新增复核时须重新预览。"""
        confirmation = self._preview()
        review = project_command(
            self.store, "a", f"review {self.finding} 1 证据不足 仍需定位训练集"
        )
        command = review.strip().splitlines()[-1]
        self.assertTrue(command.startswith("/project review-save "))
        project_command(self.store, "a", command.removeprefix("/project "))
        with self.assertRaises(ValueError):
            project_command(self.store, "a", confirmation)
        self.assertEqual(self._files(), [])
        self.assertNotEqual(self._preview(), confirmation)
