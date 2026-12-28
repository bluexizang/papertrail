"""验证报告与作者编辑隔离，预览和确认都在临时目录完成。"""

import tempfile
import unittest
from pathlib import Path

from papertrail.config import ROOT
from papertrail.experiment_report import experiment_command
from papertrail.local_export import write_markdown


class ReportExportTests(unittest.TestCase):
    """本地实验与文稿报告的可复查交付边界。"""

    def setUp(self) -> None:
        """复制合成表格及其日志，保留含空格路径。"""
        folder = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.exports = root / "exports"
        self.log = root / "实验 结果.csv"
        self.tex = root / "原始 表.tex"
        self.log.write_bytes((ROOT / "examples/paired_runs.csv").read_bytes())
        self.tex.write_bytes((ROOT / "examples/results.tex").read_bytes())
        self.command = (
            f'export table "{self.tex}" "{self.log}" 3,4 2 '
            "synthetic validation 50 accuracy 1,2 2 raw"
        )

    def preview(self) -> str:
        """复制确认行；预览不创建输出目录。"""
        output = experiment_command(self.command, self.exports, "a")
        self.assertFalse(self.exports.exists())
        return output.splitlines()[-1].removeprefix("/experiment ")

    def test_author_changes(self) -> None:
        """重复确认复用文件，手工修订后再次确认不能覆盖内容。"""
        cmd = self.preview()
        experiment_command(cmd, self.exports, "a")
        (path,) = self.exports.glob("*.md")
        text = path.read_text(encoding="utf8")
        self.assertIn("原表行 4 列 2", text)
        self.assertIn("日志行 5", text)
        self.assertIn("日志 SHA256", text)
        self.assertNotIn(str(self.log), text)
        self.assertNotIn("export-save", text)
        self.assertIn("未重复", experiment_command(cmd, self.exports, "a"))
        path.write_text("作者修订", encoding="utf8")
        with self.assertRaises(ValueError):
            experiment_command(cmd, self.exports, "a")
        self.assertEqual(path.read_text(encoding="utf8"), "作者修订")

    def test_stale_or_wrong_thread(self) -> None:
        """跨会话确认和原稿变更均须重新预览。"""
        cmd = self.preview()
        with self.assertRaises(ValueError):
            experiment_command(cmd, self.exports, "b")
        self.tex.write_bytes(self.tex.read_bytes() + b"% new comment\n")
        with self.assertRaises(ValueError):
            experiment_command(cmd, self.exports, "a")
        self.assertFalse(self.exports.exists())

    def test_paged_report(self) -> None:
        """导出只包含当前页，不把含绝对路径的翻页命令带入文件。"""
        data = self.log.read_text(encoding="utf8").splitlines()
        rows = [data[0]]
        for seed in range(40):
            rows.extend(line.replace(",1,50,", f",{seed},50,") for line in data[1:3])
        self.log.write_text("\n".join(rows), encoding="utf8")
        self.command = f'export "{self.log}" base trial accuracy max'
        experiment_command(self.preview(), self.exports, "a")
        (path,) = self.exports.glob("*.md")
        text = path.read_text(encoding="utf8")
        self.assertNotIn(self.log.name, text)
        self.assertIn("后续页未包含", text)

    def test_invalid_name_and_help(self) -> None:
        """禁止目录穿越及误存帮助内容。"""
        with self.assertRaises(ValueError):
            write_markdown(self.exports, "../invalid.md", b"")
        with self.assertRaises(ValueError):
            experiment_command("export table", self.exports, "a")
        self.assertFalse(self.exports.exists())
