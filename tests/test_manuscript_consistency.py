"""用拆分表格、日志与嵌套子稿重放跨文件保存竞争。"""

from __future__ import annotations

import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import patch

from papertrail import (
    experiment_inputs,
    experiment_report,
    experiment_table,
    manuscript_review,
)
from papertrail.experiment_report import experiment_command
from scripts import check_manuscript
from tests.test_manuscript_review import _INTRO, _LOG, _MAIN, _TABLE


class ConsistencyTests(unittest.TestCase):
    """只使用本轮创建的临时输入与导出目录。"""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory(dir=".runtime")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).absolute() / "draft v3"
        (self.root / "results").mkdir(parents=True)
        self.output = self.root / "output"
        self.main = self.root / "main.tex"
        self.intro = self.root / "intro.tex"
        self.table = self.root / "results/data.tex"
        self.rows = self.root / "results/rows.tex"
        self.log = self.root / "raw.csv"
        self.bib = self.root / "refs.bib"
        lines = _TABLE.splitlines()
        self.inputs = {
            self.main: _MAIN,
            self.intro: _INTRO,
            self.table: "\n".join([*lines[:3], r"\input{results/rows}", lines[-1]]),
            self.rows: "\n".join(lines[3:5]),
            self.log: _LOG,
            self.bib: "@article{prior,title={test}}",
        }
        for path, content in self.inputs.items():
            path.write_text(content, encoding="utf8")
        self.command = (
            f'manuscript "{self.main}" "{self.log}" Ours test 50 OA 1,2 2 raw max'
        )
        self.single = f'table "{self.rows}" "{self.log}" 1,2 2 A test 50 OA 1,2 2 raw'

    def run_command(self, command: str) -> str:
        """运行终端实际分派的命令函数。"""
        return experiment_command(command, self.output, "test")

    def preview(self, command: str) -> str:
        """从预览原样复制确认指令。"""
        value = self.run_command("export " + command)
        return value.splitlines()[-1].removeprefix("/experiment ")

    def replace_file(self, path: Path) -> None:
        """模拟编辑器另存并替换，连内容和修改时间也保持一致。"""
        timestamp = path.stat().st_mtime_ns
        tmp = path.with_suffix(".new")
        tmp.write_bytes(path.read_bytes())
        os.utime(tmp, ns=(timestamp, timestamp))
        tmp.replace(path)

    def test_nested_counterexample_and_recovery(self) -> None:
        """嵌套行来自独立文件，每个依赖删除均阻止导出，恢复后重新确认。"""
        result = self.run_command(self.command)
        self.assertIn("6 个文件", result)
        self.assertIn("results/rows.tex:1 列 3 Ours=81.00", result)
        self.assertIn("Base 日志行 8,9", result)
        for path, content in self.inputs.items():
            with self.subTest(name=path.name):
                save = self.preview(self.command)
                path.unlink()
                with self.assertRaises(ValueError):
                    self.run_command(save)
                self.assertFalse(self.output.exists())
                path.write_text(content, encoding="utf8")
        self.assertIn("已保存", self.run_command(self.preview(self.command)))
        saved = next(self.output.glob("*.md")).read_text(encoding="utf8")
        self.assertIn("须人工核对", saved)
        self.assertNotIn("PT_PRIVATE", saved)

    def test_replace_between_preview_and_save(self) -> None:
        """同名同内容的文件替换也使旧确认失效。"""
        for command, files in (
            (self.command, list(self.inputs)),
            (self.single, [self.rows, self.log]),
        ):
            for path in files:
                with self.subTest(name=path.name, action=command.split()[0]):
                    save = self.preview(command)
                    self.replace_file(path)
                    with self.assertRaisesRegex(ValueError, "重新预览"):
                        self.run_command(save)
        self.assertFalse(self.output.exists())

    def test_change_during_analysis(self) -> None:
        """保留时间和长度的原地改写须由复读摘要检出。"""
        review = manuscript_review._review

        def edit(*args: object) -> list[str]:
            result = review(*args)
            stamp = self.log.stat().st_mtime_ns
            self.log.write_text(_LOG.replace("OA,88", "OA,90"), encoding="utf8")
            os.utime(self.log, ns=(stamp, stamp))
            return result

        with patch.object(manuscript_review, "_review", edit):
            with self.assertRaisesRegex(ValueError, "变化"):
                self.run_command(self.command)
        self.assertIn("复算 91.00", self.run_command(self.command))

    def test_replace_during_single_table_check(self) -> None:
        """读完原表后替换同名文件，不能继续展示旧结果。"""
        compare = experiment_table._compare_cell

        def edit(*args: object) -> tuple[str, list[str]]:
            result = compare(*args)
            self.replace_file(self.rows)
            return result

        with patch.object(experiment_table, "_compare_cell", edit):
            with self.assertRaisesRegex(ValueError, "变化"):
                self.run_command(self.single)
        self.assertIn("数值一致 2", self.run_command(self.single))

    def test_watch_overlapping_edit_recovers(self) -> None:
        """第二轮分析期间写入日志，观察不可用标记及第三轮自动恢复。"""
        review = manuscript_review._review
        stop = Event()
        count = 0

        def edit(*args: object) -> list[str]:
            nonlocal count
            count += 1
            result = review(*args)
            if count == 2:
                self.log.write_text(_LOG.replace("OA,88", "OA,90"), encoding="utf8")
            return result

        args = [str(self.main), str(self.log), *self.command.split()[-8:]]
        with (
            patch.object(manuscript_review, "_review", edit),
            patch.object(stop, "wait", side_effect=[False, False, True]),
        ):
            updates = list(check_manuscript.changes(args, 0.1, stop))
        self.assertEqual(len(updates), 3)
        self.assertIn("复算 90.00", updates[0])
        self.assertIn("旧结果暂不可用", updates[1])
        self.assertNotIn("复算", updates[1])
        self.assertIn("复算 91.00", updates[2])
        self.assertNotIn("复算 90.00", updates[2])

    def test_edit_during_render(self) -> None:
        """排版预览和保存时均不能跳过最后一次核验。"""
        render = experiment_report.literal

        def edit(text: str) -> str:
            self.replace_file(self.bib)
            return render(text)

        save = self.preview(self.command)
        for command in (save, "export " + self.command):
            with patch.object(experiment_report, "literal", edit):
                with self.assertRaisesRegex(ValueError, "变化"):
                    self.run_command(command)
        self.assertFalse(self.output.exists())

    def test_replace_after_first_recheck(self) -> None:
        """复读到最后一份日志时，让另一线程替换已复读的子稿。"""
        read = experiment_inputs._read
        log_reads = 0

        def edit(root: Path, path: Path) -> tuple[bytes, experiment_inputs._Stamp]:
            nonlocal log_reads
            current = read(root, path)
            if path == self.log:
                log_reads += 1
                if log_reads == 2:
                    worker.submit(self.replace_file, self.intro).result(timeout=5)
            return current

        with (
            ThreadPoolExecutor(max_workers=1) as worker,
            patch.object(experiment_inputs, "_read", edit),
            self.assertRaisesRegex(ValueError, "变化"),
        ):
            self.run_command(self.command)
        self.assertEqual(log_reads, 2)
        self.assertIn("需核对 2 项", self.run_command(self.command))

    def test_failed_second_read_recovers(self) -> None:
        """复核时文件无法打开，旧报告不可保存，稍后允许独立重试。"""
        save = self.preview(self.single)
        original = Path.open
        count = 0

        def denied(path: Path, mode: str = "r", **kwargs: object) -> object:
            nonlocal count
            if path == self.log:
                count += 1
                if count == 2:
                    raise PermissionError("PT_PRIVATE")
            return original(path, mode, **kwargs)

        with (
            patch.object(Path, "open", denied),
            self.assertRaisesRegex(ValueError, "无法读取") as error,
        ):
            self.run_command(save)
        self.assertNotIn("PT_PRIVATE", str(error.exception))
        self.assertFalse(self.output.exists())
        self.assertIn("已保存", self.run_command(self.preview(self.single)))

    def test_linked_directory_replacement(self) -> None:
        """用目录链接指回原文件也不能绕过链接检查。"""
        original = self.root / "original"
        directory = self.rows.parent
        directory.rename(original)
        try:
            directory.symlink_to(original, target_is_directory=True)
        except OSError as error:
            if getattr(error, "winerror", None) != 1314:
                raise
            # Windows 普通账户缺少创建符号链接特权时使用真实目录联接点。
            import _winapi

            _winapi.CreateJunction(str(original), str(directory))
        for command in (self.single, self.command):
            with self.assertRaisesRegex(ValueError, "链接"):
                self.run_command(command)
        if directory.is_symlink():
            directory.unlink()
        else:
            directory.rmdir()
        original.rename(directory)
        self.assertIn("数值一致 2", self.run_command(self.single))
