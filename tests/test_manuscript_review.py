"""跨稿诊断的行号、数字反例、监测恢复及本地文件边界回归。"""

from __future__ import annotations

import argparse
import asyncio
import io
import os
import re
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from queue import Queue
from threading import Event, Thread
from unittest.mock import patch

from papertrail.config import PYTHON, Settings
from papertrail.manuscript_review import manuscript_report
from scripts import check_manuscript

_MAIN = r"""\begin{document}
\input{intro}
\input{results/data.tex}
\bibliography{refs}
\end{document}
"""
_INTRO = r"""\begin{abstract}
在所有数据集都最优。见表 \ref{tab:test} 和 \cite{prior}。
A 的 OA 均值为 92.00。
\end{abstract}
"""
_TABLE = r"""\begin{tabular}{lcc}
\label{tab:test}
方法 & A & B \\
Ours & 90.00 & 81.00 \\
Base & 86.00 & \textbf{84.00} \\
\end{tabular}
"""
_LOG = """method,dataset,dataset_version,split,epochs,seed,metric,value,notes
Ours,A,r1,test,50,1,OA,92,PT_PRIVATE
Ours,A,r1,test,50,2,OA,88,PT_PRIVATE
Base,A,r1,test,50,1,OA,85,PT_PRIVATE
Base,A,r1,test,50,2,OA,87,PT_PRIVATE
Ours,B,r1,test,50,1,OA,80,PT_PRIVATE
Ours,B,r1,test,50,2,OA,82,PT_PRIVATE
Base,B,r1,test,50,1,OA,83,PT_PRIVATE
Base,B,r1,test,50,2,OA,85,PT_PRIVATE
"""


class ManuscriptTests(unittest.TestCase):
    """通过临时合成稿件检查全文与数据，不使用本地真实论文。"""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name) / "draft v2"
        (root / "results").mkdir(parents=True)
        self.root = root
        self.main = root / "main.tex"
        self.intro = root / "intro.tex"
        self.table = root / "results" / "data.tex"
        self.log = root / "raw.csv"
        for path, text in (
            (self.main, _MAIN),
            (self.intro, _INTRO),
            (self.table, _TABLE),
            (self.log, _LOG),
            (root / "refs.bib", "@article{prior,title={test}}"),
        ):
            path.write_text(text, encoding="utf8")
        self.args = [
            str(self.main),
            str(self.log),
            "Ours",
            "test",
            "50",
            "OA",
            "1,2",
            "2",
            "raw",
            "max",
        ]

    def report(self) -> str:
        """保留外连和命令执行断言。"""
        with patch("subprocess.Popen") as proc, patch("socket.socket.connect") as net:
            output = manuscript_report(self.args)
        proc.assert_not_called()
        net.assert_not_called()
        return output

    def test_cross_file_evidence(self) -> None:
        """同一份报告同时定位表中反例和摘要中被写作均值的单次结果。"""
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        result = self.report()
        for literal in (
            "5 个文件",
            "需核对 2 项",
            "intro.tex:2 · 全部最优存在反例",
            "results/data.tex:4 列 3 Ours=81.00",
            "results/data.tex:5 列 3 Base=84.00",
            "日志复算一致",
            "Ours 日志行 6,7；Base 日志行 8,9",
            "疑似单次结果误作均值",
            "intro.tex:3",
            "raw.csv",
            "日志行 2 · 种子 1 · 92",
            "原表 92.00 · 复算 90.00",
        ):
            self.assertIn(literal, result)
        self.assertNotIn("PT_PRIVATE", result)
        self.assertTrue(all(p.read_bytes() == data for p, data in before.items()))

    def test_single_value_in_table(self) -> None:
        """单元格误用单次值与标准差错误应能区分。"""
        self.table.write_text(
            _TABLE.replace("90.00", "92.00").replace("86.00", r"$86.00\pm0.02$"),
            encoding="utf8",
        )
        result = self.report()
        self.assertIn("日志行 2 的值相符 · results/data.tex:4 列 2", result)
        self.assertIn("样本标准差 · 原表 0.02 · 复算 1.41", result)

    def test_coverage_and_direction(self) -> None:
        """并列不当作反例，最小化指标交换比较方向。"""
        self.args[-1] = "min"
        report = self.report()
        self.assertIn("A · results/data.tex:4 列 2", report)
        self.assertNotIn("B · results/data.tex:4 列 3", report)
        self.table.write_text(_TABLE.replace("86.00", "90.00"), encoding="utf8")
        self.assertNotIn("全部最优存在反例", self.report())

    def test_unverified_conditions(self) -> None:
        """版本、种子数、重复实验和单位不完整时不宣称复算成功。"""
        self.log.write_text(
            _LOG.replace("Ours,B,r1,test,50,1", "Ours,B,r2,test,50,1"), encoding="utf8"
        )
        self.assertIn("条件混杂", self.report())
        self.args += ["--version", "r1"]
        self.assertIn("缺种子 1", self.report())
        self.log.write_text(_LOG + _LOG.splitlines()[1] + "\n", encoding="utf8")
        self.assertIn("重复 2 条", self.report())
        self.args[6] = "2"
        self.assertIn("仅有单次结果", self.report())
        self.args[8] = "ratio"
        self.assertIn("百分号与指定单位不一致", self.report())

    def test_refs_conditions_symbols(self) -> None:
        """跨文件跟踪标签、文献、简单符号宏和训练轮数。"""
        self.main.write_text(r"\newcommand{\gain}{x}" + "\n" + _MAIN, encoding="utf8")
        self.intro.write_text(
            _INTRO
            + r"""
\label{tab:test} \ref{missing} \cite{unknown}
\renewcommand{\gain}{y}
训练了 80 轮。""",
            encoding="utf8",
        )
        result = self.report()
        for label in (
            "重复标签 tab:test",
            "未定义标签 missing",
            "未找到文献键 unknown",
            "符号宏 gain",
            "正文 80 轮",
        ):
            self.assertIn(label, result)

    def test_literals(self) -> None:
        """表述否定、注释和逐字代码不能触发误报。"""
        self.intro.write_text(
            r"""并非所有数据集都最优。
We are not the best on all datasets.
% 所有数据集都最优。\input{../hidden}
\verb|\input{../hidden}|
\begin{verbatim}
\input{../hidden}
所有数据集均最优。
\end{verbatim}
""",
            encoding="utf8",
        )
        self.assertIn("全称主张 0 处 · 需核对 0 项", self.report())

    def test_subject_and_english(self) -> None:
        """其他方法的数字不能替代本文结果，英文主张仍须找到反例。"""
        self.intro.write_text(
            "Base 在所有数据集都最优。Base 在 A 的 OA 均值为 92。", encoding="utf8"
        )
        report = self.report()
        self.assertNotIn("全部最优存在反例", report)
        self.assertNotIn("单次结果误作均值", report)
        self.assertIn("核对主语", report)
        self.intro.write_text(
            "Ours achieves the best OA on all datasets.", encoding="utf8"
        )
        self.assertIn("全部最优存在反例", self.report())

    def test_path_escape_and_commands(self) -> None:
        """拒绝越界、伪造日志、动态文件、循环、硬链接和命令。"""
        private = self.root.parent / "hidden.tex"
        private.write_text("PT_PRIVATE", encoding="utf8")
        os.link(private, self.root / "hard.tex")
        for text in (
            r"\input{../hidden}",
            r"\input{hard}",
            r"\include{main}",
            r"\input{\dynamic}",
            r"\input{draft.py}",
            r"\input{D:/hidden.tex}",
            r"\immediate\write18{not-a-command}",
            r"\directlua{not-code}",
        ):
            self.main.write_text(text, encoding="utf8")
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.report()
        self.main.write_text(_MAIN, encoding="utf8")
        self.args[1] = str(self.root.parent / "else.csv")
        Path(self.args[1]).write_text(_LOG, encoding="utf8")
        with self.assertRaises(ValueError):
            self.report()

    def test_one_shot_script(self) -> None:
        """从实际子进程调用一次性脚本，无后台进程。"""
        result = subprocess.run(
            [
                str(PYTHON),
                "-B",
                str(Path(check_manuscript.__file__).resolve()),
                *self.args,
            ],
            capture_output=True,
            text=True,
            encoding="utf8",
            timeout=60,
            env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), self.report())

    def test_watch_process(self) -> None:
        """在真实前台子进程观察三次输出，达到上限自行结束。"""
        command = [
            str(PYTHON),
            "-B",
            str(Path(check_manuscript.__file__).resolve()),
            *self.args,
            "--watch",
            "--interval",
            "0.2",
            "--max-updates",
            "3",
        ]
        output: Queue[str] = Queue()
        with subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf8",
            env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
        ) as child:

            def read() -> None:
                assert child.stdout is not None
                for line in child.stdout:
                    output.put(line)

            def update() -> str:
                lines = []
                for _ in range(50):
                    line = output.get(timeout=10)
                    lines.append(line)
                    if line.startswith("SHA256 raw.csv"):
                        return "".join(lines)
                raise AssertionError("未收到完整报告")

            reader = Thread(target=read, daemon=True)
            reader.start()
            try:
                first = update()
                self.assertIn("需核对 2 项", first)
                self.intro.write_text(_INTRO.replace("92.00", "90.00"), encoding="utf8")
                second = update()
                self.assertIn("需核对 1 项", second)
                self.log.write_text(_LOG.replace(",88,", ",90,"), encoding="utf8")
                third = update()
                self.assertIn("第 3 次更新", third)
                self.assertIn("复算 91.00", third)
                self.assertEqual(child.wait(timeout=10), 0)
            finally:
                if child.poll() is None:
                    child.terminate()
                reader.join(timeout=5)

    def test_terminal_and_export(self) -> None:
        """真实终端接收带空格路径，核验过期确认码、导出、重试和作者编辑。"""
        from papertrail.terminal import chat_loop

        data = self.root.parent / "test_data"
        exports = data / "exports"
        request = (
            f'manuscript "{self.main}" "{self.log}" '
            "Ours test 50 OA 1,2 2 raw max --version r1"
        )
        steps = iter(
            [
                "/experiment manuscript",
                "/experiment export manuscript",
                "/experiment " + request,
                "/experiment export " + request,
                "stale",
                "/experiment export " + request,
                "save",
                "again",
                "modified",
                "/exit",
            ]
        )
        transcript = io.StringIO()
        responses = []
        command = ""
        previous = 0

        def keyboard(_: str) -> str:
            nonlocal command, previous
            response = transcript.getvalue()[previous:]
            previous = transcript.tell()
            responses.append(response)
            current = next(steps)
            if current in {"stale", "save"}:
                self.assertFalse(exports.exists())
                matches = re.findall(
                    r"^/experiment export-save [a-f0-9]{16} .+$", response, re.M
                )
                self.assertEqual(len(matches), 1, response)
                command = matches[0]
                if current == "stale":
                    self.intro.write_text(
                        _INTRO.replace("92.00", "90.00"), encoding="utf8"
                    )
                return command
            if current == "again":
                return command
            if current == "modified":
                files = list(exports.glob("*.md"))
                self.assertEqual(len(files), 1)
                text = files[0].read_text(encoding="utf8")
                self.assertIn("intro.tex:2 · 全部最优存在反例", text)
                self.assertNotIn("疑似单次结果", text)
                self.assertNotIn("PT_PRIVATE", text)
                files[0].write_text("PT_AUTHOR_EDIT", encoding="utf8")
                return command
            return current

        args = argparse.Namespace(
            thread="test", online=False, online_only=False, folder=None
        )
        with (
            patch("builtins.input", side_effect=keyboard),
            patch("papertrail.runtime.run_question") as run,
            redirect_stdout(transcript),
        ):
            self.assertEqual(asyncio.run(chat_loop(Settings(data_dir=data), args)), 0)
        run.assert_not_called()
        for index, expected in (
            (1, "主稿.tex"),
            (2, "请指定要导出的实际报告"),
            (3, "需核对 2 项"),
            (5, "请重新预览"),
            (7, "已保存本地 Markdown"),
            (8, "未重复写入"),
            (9, "已保留原文件"),
        ):
            self.assertIn(expected, responses[index])
        self.assertEqual(
            [p.read_text(encoding="utf8") for p in exports.glob("*.md")],
            ["PT_AUTHOR_EDIT"],
        )

    def test_watch_changes(self) -> None:
        """实际改写摘要、表格和日志，等待重报，故障恢复后显式停止。"""
        updates: Queue[str | None] = Queue()
        proceed = Event()

        class StepStop(Event):
            """在轮询间隔暂停，允许测试方在两轮之间完成一次确定的保存。"""

            def wait(self, timeout: float | None = None) -> bool:
                updates.put(None)
                if not proceed.wait(8):
                    return True
                proceed.clear()
                return self.is_set()

        stop = StepStop()

        def check_cycle(expected: str | None) -> None:
            """每轮必须恰好一项新报告，或在未编辑时没有输出。"""
            proceed.set()
            if expected is not None:
                self.assertIn(expected, updates.get(timeout=8) or "")
            self.assertIsNone(updates.get(timeout=8))

        def watch() -> None:
            for report in check_manuscript.changes(self.args, 0.1, stop):
                updates.put(report)

        worker = Thread(target=watch, daemon=True)
        worker.start()
        try:
            self.assertIn("需核对 2 项", updates.get(timeout=8))
            self.assertIsNone(updates.get(timeout=8))
            check_cycle(None)
            self.intro.write_text(_INTRO.replace("92.00", "90.00"), encoding="utf8")
            check_cycle("需核对 1 项")
            self.table.write_text(_TABLE.replace("81.00", "80.00"), encoding="utf8")
            check_cycle("疑似单次结果")
            self.log.write_text("bad", encoding="utf8")
            check_cycle("未完成")
            self.log.write_text(_LOG.replace(",82,", ",80,"), encoding="utf8")
            check_cycle("需核对 1 项")
        finally:
            stop.set()
            proceed.set()
            worker.join(5)
        self.assertFalse(worker.is_alive())
