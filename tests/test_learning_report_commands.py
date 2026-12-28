"""学习报告 PowerShell 静态检查，所有示例均不得执行。"""

from __future__ import annotations

import contextlib
import io
import unittest

from papertrail.cli import build_parser
from scripts.check_learning_reports import (
    EXPECTED,
    ROOT,
    check_powershell,
    code_examples,
)

PYTHON = f"& '{EXPECTED}'"


class ReportCommandTests(unittest.TestCase):
    """以实际 CLI 参数解析器检查文档示例，覆盖错误解释器与入口。"""

    def setUp(self) -> None:
        self.parser = build_parser()

    def test_options_and_windows_paths(self) -> None:
        """直接路径、不同引号、相对与绝对脚本路径均保留反斜杠。"""
        body = "\n".join(
            [
                rf"{EXPECTED} -B scripts\check_interview_memory.py",
                f'{PYTHON} -B -S -I -X utf8 "{ROOT / "run.py"}" chat',
                rf'& "{EXPECTED}" -S -B .\run.py test --suite failures',
                f"{PYTHON} -X utf8 -I -m unittest -v tests.test_interview_claims",
                f"{PYTHON} -B -m scripts.check_interview_flow",
                f"{PYTHON} -B -m run chat",
            ]
        )
        self.assertEqual(check_powershell(body, self.parser), 6)

    def test_indentation_variable_and_scope(self) -> None:
        """同一示例块内解析静态变量，不沿用上一段的解释器。"""
        body = (
            f"$py = '{EXPECTED}'\n"
            "foreach ($suite in $suites) {\n"
            "    & $py -B scripts/check_memory_transfer.py --suite $suite\n}"
        )
        self.assertEqual(check_powershell(body, self.parser), 1)
        with self.assertRaisesRegex(ValueError, "解释器不符"):
            check_powershell("& $py -B run.py chat", self.parser)

    def test_inline_and_stdin_are_not_executed(self) -> None:
        """代码只做语法分析，后续参数属于目标程序。"""
        body = (
            f"{PYTHON} -B -c \"raise RuntimeError('stop')\" tests.test_project_tutor\n"
            f"@'\nraise RuntimeError('stop')\n'@ | {PYTHON} -B -\n"
            f"{PYTHON} -I -"
        )
        self.assertEqual(check_powershell(body, self.parser), 3)

    def test_examples_and_resource_warning(self) -> None:
        """两种围栏都核对入口，警告选项后仍须检查代码和目标。"""
        command = f"{PYTHON} -B -W always::ResourceWarning -X utf8 -c $boot"
        body = f"""$boot = "raise RuntimeError('never execute')"
{command}"""
        text = f"~~~PowerShell\n{body}\n~~~\n\n```python\npass\n```"
        blocks = code_examples(text)
        self.assertEqual(blocks, [("powershell", body + "\n"), ("python", "pass\n")])
        self.assertEqual(check_powershell(blocks[0][1], self.parser), 1)
        for invalid in (
            command,
            f'$boot = "if :"\n{command}',
            f'$boot = "pass"\n$boot = $dynamic\n{command}',
            f'$boot = "print($value)"\n{command}',
            f"{PYTHON} -W always::ResourceWarning missing.py",
            f"{PYTHON} -W always::ResourceWarning",
            f"{PYTHON} -W run.py test",
            f"{PYTHON} -W",
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                check_powershell(invalid, self.parser)

    def test_reject_other_interpreters(self) -> None:
        """错误路径、未限定路径和错误变量均不能绕过检查。"""
        for command in (
            r"& 'C:\wrong\python.exe' -B -m unittest",
            r"C:\wrong\python.exe -B run.py chat",
            "python run.py chat",
            "$py = 'python.exe'\n    & $py -B run.py chat",
            "@'\npass\n'@ | & 'python.exe' -B -",
        ):
            with (
                self.subTest(command=command),
                self.assertRaisesRegex(ValueError, "解释器不符"),
            ):
                check_powershell(command, self.parser)

    def test_missing_or_malformed_targets(self) -> None:
        """缺失脚本、无效模块、代码语法错误及残缺选项必须报错。"""
        for suffix in (
            "-B",
            "-S -I -X",
            "-X run.py chat",
            "-B -m",
            "-B -m scripts.no_such_script",
            "-B -m -c",
            "-I -c",
            '-S -c "if :"',
            "-B scripts/no_such_script.py",
            "-B missing/run.py chat",
        ):
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                check_powershell(f"{PYTHON} {suffix}", self.parser)
        with self.assertRaises(ValueError):
            check_powershell(f"@'\nif :\n'@ | {PYTHON} -B -", self.parser)

    def test_reject_invalid_cli_after_options(self) -> None:
        """解释器选项不会遮蔽 run.py 子命令和参数错误。"""
        for entry in ("run.py", "-I -X utf8 -B run.py", "-m run"):
            with (
                self.subTest(entry=entry),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaisesRegex(ValueError, "run.py 参数无效"),
            ):
                check_powershell(f"{PYTHON} {entry} chat --no-such-flag", self.parser)
