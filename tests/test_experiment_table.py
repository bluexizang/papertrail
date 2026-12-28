"""从真实终端入口核查合成 LaTeX 表格和实验日志。"""

import argparse
import asyncio
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from papertrail.config import ROOT, Settings
from papertrail.experiment_report import experiment_report
from papertrail.terminal import chat_loop


class TableTests(unittest.TestCase):
    """在临时目录中模拟论文数值和实验条件错误。"""

    def setUp(self) -> None:
        """创建含空格路径，复制随附示例供各用例独立修改。"""
        temp = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.tex = root / "结果 表.tex"
        self.log = root / "实验 日志.csv"
        self.tex.write_bytes((ROOT / "examples/results.tex").read_bytes())
        self.log.write_bytes((ROOT / "examples/paired_runs.csv").read_bytes())
        self.prefix = f'table "{self.tex}" "{self.log}" '
        self.args = "3,4 2 synthetic validation 50 accuracy 1,2 2 raw"

    def test_terminal(self) -> None:
        """终端给出原始行号、舍入和排除信息，不修改文件或调用模型。"""
        files = [self.tex, self.log]
        before = [f.read_bytes() for f in files]
        args = argparse.Namespace(
            thread="test", online=False, online_only=False, folder=None
        )
        output = io.StringIO()
        with (
            patch(
                "builtins.input",
                side_effect=[
                    "/experiment table",
                    "/experiment " + self.prefix + self.args,
                    "/exit",
                ],
            ),
            patch("papertrail.runtime.run_question") as run,
            redirect_stdout(output),
        ):
            asyncio.run(chat_loop(Settings(data_dir=self.tex.parent), args))
        run.assert_not_called()
        report = output.getvalue()
        self.assertIn("数值一致 2", report)
        self.assertIn("未纳入另外 1 个种子", report)
        self.assertIn("样本标准差 · 原表 2.83 · 复算 2.83", report)
        self.assertEqual(before, [f.read_bytes() for f in files])

    def test_wrong_numbers(self) -> None:
        """错均值和错标准差分别列出，仍能追溯全部种子。"""
        data = (
            self.tex.read_bytes().replace(b"83.00", b"93.00").replace(b"1.41", b"1.42")
        )
        self.tex.write_bytes(data)
        report = experiment_report(self.prefix + self.args)
        self.assertIn("数值不符 2", report)
        self.assertIn("原表行 4 列 2 · trial · 数值不符", report)
        self.assertIn("原表 93.00 · 复算 83.00", report)
        self.assertIn("原表 1.42 · 复算 1.41", report)
        self.assertIn("日志行 5 · 种子 2 · 85", report)
        self.assertEqual(self.tex.read_bytes(), data)

    def test_wrong_scope_and_duplicates(self) -> None:
        """跨划分、跨轮数或重复记录均不允许缩小分母后冒充一致。"""
        for original, changed in (
            ("validation", "test"),
            ("50", "80"),
            ("1,2", "1"),
        ):
            report = experiment_report(
                self.prefix + self.args.replace(original, changed)
            )
            self.assertIn("无法核对 2", report)
        report = experiment_report(self.prefix + self.args.replace("1,2", "1,3"))
        self.assertIn("base · 数值不符", report)
        self.assertIn("trial · 无法核对", report)
        data = self.log.read_bytes()
        self.log.write_bytes(data + b"\n".join([data.splitlines()[1], b""]))
        report = experiment_report(self.prefix + self.args)
        self.assertIn("种子 1 重复 2 条", report)
        self.assertIn("无法核对 1", report)

    def test_percent_and_rounding(self) -> None:
        """0.80005 转成百分数，恰在半分位时按四舍五入比较。"""
        self.tex.write_text(r"base & 80.01\% \\", encoding="utf8")
        self.log.write_bytes(self.log.read_bytes().replace(b",80,", b",0.80005,", 1))
        command = self.prefix + "1 2 synthetic validation 50 accuracy 1 2 "
        self.assertIn("数值一致 1", experiment_report(command + "ratio"))
        self.assertIn("数值不符 1", experiment_report(command + "percent"))
        self.assertIn("无法核对 1", experiment_report(command + "raw"))

    def test_invalid_row(self) -> None:
        """复杂宏与越界行列单列，禁止回显任意宏或重复种子。"""
        self.tex.write_text(r"base & \input{private-file} \\", encoding="utf8")
        report = experiment_report(self.prefix + self.args.replace("3,4", "1,2"))
        self.assertIn("无法核对 2", report)
        self.assertNotIn("private-file", report)
        with self.assertRaises(ValueError):
            experiment_report(self.prefix + self.args.replace("1,2", "1,1"))
