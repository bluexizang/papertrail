"""受控教学小实验的真实进程、输入和故障恢复测试。"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from papertrail.experiment_report import experiment_command, experiment_report


class ExperimentLabTests(unittest.TestCase):
    """以固定随机种子核对配对前缀，不读取实验日志。"""

    def test_real_worker_and_prefix_replay(self) -> None:
        """验证不同预算共享前缀，独立测试分不因验证集择优同步提高。"""
        with (
            patch.dict(os.environ, {"LAB_SECRET": "must-not-pass"}),
            patch(
                "papertrail.experiment_lab.subprocess.run", wraps=subprocess.run
            ) as runner,
        ):
            report = experiment_report("lab selection 16 100 42")
        args = runner.call_args.args[0]
        self.assertEqual(args[:4], [sys.executable, "-I", "-S", "-B"])
        opts = runner.call_args.kwargs
        self.assertFalse(Path(opts["cwd"]).exists())
        self.assertNotIn("LAB_SECRET", opts["env"])
        self.assertEqual(opts["timeout"], 10)
        self.assertEqual(opts["stdin"], subprocess.DEVNULL)
        self.assertFalse(opts.get("shell", False))
        self.assertEqual(report, experiment_report("lab selection 16 100 42"))
        shorter = experiment_report("lab selection 4 100 42")
        self.assertEqual(shorter.splitlines()[4:7], report.splitlines()[4:7])
        self.assertIn("16 | 58.90% | 49.97% | +8.93", report)
        self.assertIn("1 | 49.87% | 50.09% | -0.22", report)

    def test_no_custom_code_or_unbounded_work(self) -> None:
        """非法名称、路径、参数及工作量越界均不启动进程。"""
        with patch("papertrail.experiment_lab.subprocess.run") as runner:
            for params in (
                "",
                "other 1 100 42",
                "../custom.py 1 100 42",
                "selection 0 10 0",
                "selection 65 10 0",
                "selection 1 9 0",
                "selection 1 4097 0",
                "selection 2 10 -1",
                "selection 2 10 1000000",
                "selection 2 10 1 extra",
                "selection 2 10 0;exit",
                "selection 2 10 0.5",
            ):
                with self.subTest(params=params), self.assertRaises(ValueError):
                    experiment_report("lab " + params)
            runner.assert_not_called()

    def test_failure_does_not_leak_or_block_retry(self) -> None:
        """超时和子进程错误只返回简短诊断，后续可独立重试。"""
        for error in (
            subprocess.TimeoutExpired("private", 10),
            subprocess.CalledProcessError(1, "private"),
            OSError("private"),
        ):
            with patch("papertrail.experiment_lab.subprocess.run", side_effect=error):
                with self.assertRaises(ValueError) as caught:
                    experiment_report("lab selection 3 10 0")
                self.assertNotIn("private", str(caught.exception))
        self.assertIn("3 |", experiment_report("lab selection 3 10 0"))

    def test_export_preview_leaves_folder_empty(self) -> None:
        """走真实终端分发和导出预览，不自动保存或发送。"""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            command = "lab selection 64 4096 999999"
            report = experiment_command(command, root, "local")
            self.assertIn("64 |", report)
            preview = experiment_command("export " + command, root, "local")
            self.assertIn("export-save", preview)
            self.assertFalse(list(root.iterdir()))
