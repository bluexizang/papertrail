"""在隔离的单文件中检查 LaTeX 静态扫描边界。"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from papertrail.config import ROOT
from papertrail.experiment_log import read_local_bytes
from papertrail.experiment_report import experiment_report


class LatexReviewTests(unittest.TestCase):
    """保留源码和物理行号，不依赖 TeX 安装。"""

    def setUp(self) -> None:
        """使用临时目录和含空格文件名。"""
        temp = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "论文 引用.tex"

    def report(self, text: str) -> str:
        """验证只读取一次指定文件，运行前后正文相同。"""
        data = text.encode("utf-8-sig")
        self.path.write_bytes(data)
        with (
            patch(
                "papertrail.latex_review.read_local_bytes", wraps=read_local_bytes
            ) as read,
            patch("subprocess.run") as execute,
        ):
            report = experiment_report(f'latex "{self.path}"')
        read.assert_called_once_with(self.path)
        execute.assert_not_called()
        self.assertEqual(data, self.path.read_bytes())
        return report

    def test_forward_duplicate_missing(self) -> None:
        """先引用后定义合法，重复和缺失标签标明行号。"""
        report = self.report(
            "\\cref{tab:1,fig:2}\r\n\\label{tab:1}\r\n\\label{tab:1}\r\n"
        )
        self.assertIn("行 3 · 重复标签 tab:1，首次在行 2", report)
        self.assertIn("行 1 · 本文件未找到标签 fig:2", report)
        self.assertIn("疑点 2", report)

    def test_literal_and_comment(self) -> None:
        """注释、转义、行内代码及代码块中的示例不进入引用计数。"""
        report = self.report(
            r"""50\% \ref{real} % \ref{ignored}
\verb|\label{real}| \verb*+\ref{absent}+
\begin{verbatim}
\begin{table}\ref{missing}
\end{verbatim}
\label{real}"""
        )
        self.assertIn("标签 1 个 · 引用 1 处 · 疑点 0", report)

    def test_scope_and_environment(self) -> None:
        """外部文件命令不泄露参数，交错环境不能算正确配对。"""
        report = self.report(
            r"""\input{private-name}
\begin{table}
\begin{tabular}{ll}
\end{table}
\ref{\custom{key}}"""
        )
        self.assertNotIn("private-name", report)
        self.assertIn("行 1 · 检测到外部文件命令", report)
        self.assertIn("行 4 · 结束 table 前需核对行 3 的 tabular", report)
        self.assertIn("行 5 · ref 参数复杂", report)

    def test_bad_input(self) -> None:
        """格式错误时不尝试解析未知二进制文件。"""
        self.path.write_bytes(b"\xff")
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            experiment_report(f'latex "{self.path}"')
        with self.assertRaises(ValueError):
            experiment_report("latex")
