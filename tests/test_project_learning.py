"""验证项目学习列表的会话隔离、版本失效与分页优先级。"""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path

from papertrail.config import ROOT
from papertrail.project_commands import project_command
from papertrail.projects import ProjectStore


class ProjectLearningTests(unittest.TestCase):
    """在独立临时项目库中通过终端命令管理学习状态。"""

    def setUp(self) -> None:
        """两个会话共享研究条目，另一个项目提供隔离对照。"""
        temp = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "projects.sqlite3"
        self.store = ProjectStore(self.path)
        self.pid = self.store.create("算法研究", thread_id="a")["id"]
        self.store.bind("b", self.pid)
        self.key = self._add("对比损失的含义")
        other = self.store.create("组会", thread_id="other")["id"]
        self.foreign = self.store.add(other, "question", "独立项目问题", "other")["id"]

    def _add(self, text: str) -> str:
        """向主项目添加学习条目并返回编号。"""
        return self.store.add(self.pid, "question", text, "a")["id"]

    def _command(self, argument: str = "learn", thread: str = "a") -> str:
        """通过真实项目命令入口读取或更新学习状态。"""
        return project_command(self.store, thread, argument)

    def _assert_status(self, text: str, status: str, thread: str = "a") -> None:
        """只检查对应条目行，避免误用帮助文本中的状态词。"""
        lines = self._command(thread=thread).splitlines()
        rows = [line for line in lines if text in line]
        self.assertEqual(len(rows), 1)
        self.assertIn(status, rows[0])

    def test_marks_are_per_thread_and_survive_restart(self) -> None:
        """同项目不同会话各自学习，重启保持进度，研究时间线不增加事件。"""
        before = self.store.timeline(self.pid)
        text = "对比损失的含义"
        self._assert_status(text, "待学习")
        self._command(f"learn mark {self.key} 1 已掌握")
        self._assert_status(text, "待学习", "b")
        self._command(f"learn mark {self.key} 1 待复习", "b")
        self.store = ProjectStore(self.path)
        self._assert_status(text, "已掌握")
        self._assert_status(text, "待复习", "b")
        self._command(f"learn mark {self.key} 1 待学习")
        self._assert_status(text, "待学习")
        self._assert_status(text, "待复习", "b")
        self.assertEqual(before, self.store.timeline(self.pid))

    def test_revised_item_requires_new_version(self) -> None:
        """另一会话修订条目后旧标记失效，过期命令不得覆盖当前状态。"""
        self._command(f"learn mark {self.key} 1 已掌握")
        text = "对比损失的适用条件"
        self.store.revise(self.pid, self.key, 1, text, "b")
        self.store = ProjectStore(self.path)
        self._assert_status(text, "版本更新")
        self.assertNotIn("对比损失的含义", self._command())
        with self.assertRaises(ValueError):
            self._command(f"learn mark {self.key} 1 已掌握")
        self._assert_status(text, "版本更新")
        self._command(f"learn mark {self.key} 2 待复习")
        self._assert_status(text, "待复习")

    def test_priority_is_applied_before_pagination(self) -> None:
        """优先级跨页生效，每页十项，重复浏览不漏项或重叠。"""
        self._command(f"learn mark {self.key} 1 已掌握")
        keys = [self._add(f"学习资料{index:02d}") for index in range(21)]
        self._command(f"learn mark {keys[9]} 1 待复习")
        self._command(f"learn mark {keys[10]} 1 已掌握")
        pages = [self._command(cmd) for cmd in ("learn", "learn 2", "learn 3")]
        self.assertEqual(pages[0], self._command("learn 1"))
        contents = [
            re.findall(r"学习资料[0-9]{2}|对比损失的含义", page) for page in pages
        ]
        self.assertEqual([len(page) for page in contents], [10, 10, 2])
        self.assertEqual(contents[0][0], "学习资料09")
        self.assertCountEqual(contents[-1], ["学习资料10", "对比损失的含义"])
        self.assertCountEqual(
            [text for page in contents for text in page],
            ["对比损失的含义", *(f"学习资料{i:02d}" for i in range(21))],
        )

    def test_cross_project_and_unbound_commands_are_rejected(self) -> None:
        """未绑定会话不能学习，跨项目条目既不可见也不可写。"""
        self.assertNotIn("独立项目问题", self._command())
        self.assertNotIn("对比损失的含义", self._command(thread="other"))
        for thread, command in (
            ("unbound", "learn"),
            ("unbound", f"learn mark {self.key} 1 已掌握"),
            ("other", f"learn mark {self.key} 1 待复习"),
            ("a", f"learn mark {self.foreign} 1 已掌握"),
        ):
            with self.subTest(thread=thread, command=command):
                with self.assertRaises(ValueError):
                    self._command(command, thread)
        self.assertIsNone(self.store.current("unbound"))
        self._assert_status("对比损失的含义", "待学习")
        self._assert_status("独立项目问题", "待学习", "other")

    def test_invalid_arguments_leave_progress_unchanged(self) -> None:
        """拒绝非法页码、伪造编号、越界版本、未知状态与额外参数。"""
        self._command(f"learn mark {self.key} 1 待复习")
        before = self._command()
        mark = f"learn mark {self.key}"
        for command in (
            "learn 0",
            "learn -1",
            "learn 1.5",
            "learn 1 extra",
            "learn mark",
            "learn mark unknown 1 已掌握",
            "learn mark ../../项目 1 待复习",
            "learn mark ' OR 1=1 -- 1 已掌握",
            f"{mark} 1",
            f"{mark} 0 已掌握",
            f"{mark} 2 已掌握",
            f"{mark} 1.0 已掌握",
            f"{mark} 999999999999999999999999 已掌握",
            f"{mark} 1 版本更新",
            f"{mark} 1 已掌握 多余参数",
        ):
            with self.subTest(command=command), self.assertRaises(ValueError):
                self._command(command)
        self.assertEqual(self._command(), before)
