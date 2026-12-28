"""用真实合成日志和会话命令检查数据版本边界。"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from papertrail.config import Settings
from papertrail.experiment_compare import compare_runs
from papertrail.experiment_log import parse_log, read_log
from papertrail.experiment_report import experiment_command, experiment_report
from papertrail.experiment_sensitivity import sensitivity
from papertrail.manuscript_review import manuscript_report
from papertrail.project_commands import project_command
from papertrail.projects import ProjectStore
from papertrail.terminal import chat_loop

_HEADER = (
    "method,dataset,dataset_version,seed,split,epochs,metric,value,commit,config_hash\n"
)
_A = "A,D,r1,7,val,50,F1,80,abc,xyz\n"
_B = "B,D,r2,7,val,50,F1,82,abc,xyz\n"


class DatasetVersionTests(unittest.TestCase):
    """相同实验条件下，仅改变版本、重复项及来源完整性。"""

    def setUp(self) -> None:
        """使用独占临时目录，避免访问已有会话和研究数据。"""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "synthetic runs.csv"
        self.data = (_HEADER + _A + _B).encode()
        self.path.write_bytes(self.data)
        self.command = f'"{self.path}" A B F1 max'

    def test_versions_retained(self) -> None:
        """默认读取、严格解析、显式解析得到相同版本与摘要。"""
        actual = read_log(self.path)
        self.assertEqual(actual, parse_log(self.data, ".csv"))
        self.assertEqual(actual, parse_log(self.data, ".csv", include_version=True))
        self.assertEqual([r.dataset_version for r in actual[0]], ["r1", "r2"])
        groups = compare_runs(actual[0], "A", "B", "F1", "max")
        self.assertEqual([g.dataset_version for g in groups], ["r1", "r2"])
        for group in groups:
            self.assertFalse(group.pairs)
            self.assertIsNone(group.mean)
            self.assertIn("未跨版本配对", str(group.warnings))

    def test_one_missing_and_both_unknown(self) -> None:
        """单侧缺失不得配对，无版本旧日志给出明确提示。"""
        for left, right in (("", "r2"), ("r1", ""), ("R1", "r1"), ("unknown", "r1")):
            self.path.write_bytes(
                self.data.replace(b"r1", left.encode()).replace(b"r2", right.encode())
            )
            report = experiment_report(self.command)
            self.assertIn("0 对 · 排除 2", report)
            self.assertNotIn("平均改善", report)
        for raw in (
            self.data.replace(b"dataset_version,", b"")
            .replace(b"r1,", b"")
            .replace(b"r2,", b""),
            self.data.replace(b"r1", b" ").replace(b"r2", b"unknown"),
        ):
            self.path.write_bytes(raw)
            report = experiment_report(self.command)
            self.assertIn("数据集版本未知", report)
            self.assertIn("平均改善 2", report)
            self.assertIn("核实实际版本", experiment_report(self.command + " plan 0"))

    def test_repeated_seed_and_duplicate(self) -> None:
        """合法复用种子须分开计算，重复错误不能波及另一版本。"""
        a, b = read_log(self.path)[0]
        rows = [
            a,
            replace(b, dataset_version="r1"),
            b,
            replace(a, dataset_version="r2", value=b.value + 1),
        ]
        first, second = compare_runs(rows, "A", "B", "F1", "max")
        self.assertEqual([first.mean, second.mean], [2, -1])
        self.assertFalse(first.warnings or second.warnings)
        first, second = compare_runs(rows + [a], "A", "B", "F1", "max")
        self.assertIsNone(first.mean)
        self.assertIn("重复", str(first.excluded))
        self.assertEqual(second.mean, -1)

    def test_no_cross_version_reversal(self) -> None:
        """轮数和划分改变时不能跨版本拼出方向反转。"""
        a, b = read_log(self.path)[0]
        for axis, changes in (("轮数", {"epochs": 90}), ("划分", {"split": "test"})):
            rows = [
                a,
                replace(b, dataset_version="r1"),
                replace(a, dataset_version="r2", value=b.value + 1, **changes),
                replace(b, **changes),
            ]
            self.assertIn(
                "无法判断",
                sensitivity(compare_runs(rows, "A", "B", "F1", "max"), axis)[0],
            )
            same = [replace(r, dataset_version="r1") for r in rows]
            self.assertIn(
                "反转 1 组",
                sensitivity(compare_runs(same, "A", "B", "F1", "max"), axis)[0],
            )

    def test_json_and_bad_extension(self) -> None:
        """整数版本兼容等值字符串，非标扩展只允许通用读取忽略。"""
        path = self.root / "runs.jsonl"
        record = dict(dataset="D", seed=7, split="val", epochs=50, metric="F1")
        first = json.dumps(dict(record, method="A", dataset_version=2, value=80))
        second = json.dumps(dict(record, method="B", dataset_version="2", value=82))
        path.write_text(first + "\n" + second, encoding="utf8")
        command = f'"{path}" A B F1 max'
        self.assertIn("平均改善 2", experiment_report(command))
        path.write_text(first + "\n" + second.replace('"2"', "{}"), encoding="utf8")
        self.assertEqual(read_log(path)[0][1].dataset_version, "")
        with self.assertRaisesRegex(ValueError, "第 2 行"):
            experiment_report(command)

    def test_terminal_and_export(self) -> None:
        """实际终端和导出预览均不报告跨版均差，也不发起模型请求。"""
        commands = [
            "/experiment " + self.command,
            "/experiment " + self.command + " plan 100",
            "/exit",
        ]
        args = argparse.Namespace(
            thread="sample", online=False, online_only=False, folder=None
        )
        output = io.StringIO()
        with (
            patch("builtins.input", side_effect=commands),
            patch("papertrail.runtime.run_question") as run,
            redirect_stdout(output),
        ):
            asyncio.run(chat_loop(Settings(data_dir=self.root), args))
        run.assert_not_called()
        text = output.getvalue()
        self.assertIn("可补 2 对", text)
        self.assertIn("估算 100/100 轮", text)
        preview = experiment_command("export " + self.command, self.root, "sample")
        for report in (text, preview):
            self.assertIn("未跨版本配对", report)
            self.assertIn("数据集版本 r1", report)
            self.assertIn("数据集版本 r2", report)
            self.assertNotIn("平均改善 2", report)
        self.assertEqual(self.path.read_bytes(), self.data)

    def test_table_mixed_seeds(self) -> None:
        """已选种子混版须拒绝，未选版本不改变单元格统计。"""
        tex = self.root / "numbers.tex"
        tex.write_text(r"A & 81 \\", encoding="utf8")
        command = f'table "{tex}" "{self.path}" 1 2 D val 50 F1 7,8 0 raw'
        second = _B.replace("B,D", "A,D").replace(",7,", ",8,")
        for version in ("r2", ""):
            self.path.write_text(
                _HEADER + _A + second.replace("r2", version), encoding="utf8"
            )
            report = experiment_report(command)
            self.assertIn("无法核对 1", report)
            self.assertIn("不合并种子", report)
        self.path.write_text(
            _HEADER + _A + second.replace("r2", "r1") + second.replace(",8,", ",9,"),
            encoding="utf8",
        )
        self.assertIn("数值一致 1", experiment_report(command))

    def test_weekly_registered_records(self) -> None:
        """实际登记、确认并重开会话，跨版周报与日志比较都不应配对。"""
        store = ProjectStore(self.root / "projects.sqlite3")
        store.create("合成项目", thread_id="sample")
        for line in (2, 3):
            preview = project_command(
                store, "sample", f'record-run "{self.path}" {line}'
            )
            command = preview.splitlines()[-1].removeprefix("/project ")
            project_command(store, "sample", command)
        with store._transaction(write=True) as db:
            db.execute("UPDATE item_revisions SET created_at='2026-12-15 12:00:00'")
        report = project_command(
            ProjectStore(store.path), "sample", "weekly 2026-12-16"
        )
        for marker in ("D 版本 r1", "D 版本 r2", "没有满足条件的可比配对"):
            self.assertIn(marker, report)
        self.assertIn("无可比记录", experiment_report(self.command))

    def _weekly(self, db_name: str, version: str, manual: str = "") -> str:
        """登记两条记录，重开数据库，并校验冻结快照未被周报改写。"""
        store = ProjectStore(self.root / db_name)
        store.create("合成实验", thread_id="sample")
        self.path.write_text(
            _HEADER + _A.replace("r1", version) + _B.replace("r2", version),
            encoding="utf8",
        )
        for line in (2, 3):
            command = f'record-run "{self.path}" {line}'
            if version:
                with self.assertRaisesRegex(ValueError, "不能人工覆盖"):
                    project_command(store, "sample", command + " v3")
            preview = project_command(store, "sample", (command + " " + manual).strip())
            confirm = preview.splitlines()[-1].removeprefix("/project ")
            project_command(store, "sample", confirm)
        sql = "SELECT source_json FROM experiment_snapshots ORDER BY line"
        with store._transaction(write=True) as db:
            db.execute("UPDATE item_revisions SET created_at='2026-12-15 12:00:00'")
            before = [row[0] for row in db.execute(sql)]
        self.assertEqual(len(before), 2)
        for raw in before:
            snap = json.loads(raw)
            self.assertEqual(snap["fields"]["dataset_version"], version)
            self.assertEqual(snap["manual_version"], manual)
        report = project_command(
            ProjectStore(store.path), "sample", "weekly 2026-12-16"
        )
        with store._transaction(write=False) as db:
            self.assertEqual(before, [row[0] for row in db.execute(sql)])
        return report

    def test_weekly_placeholders(self) -> None:
        """相同的非空占位符不能证明同版，也不能用手填覆盖。"""
        for i, marker in enumerate(("N/A", "unknown", "?", "未指定", "UNkNown")):
            with self.subTest(marker=marker):
                report = self._weekly(f"raw{i}.sqlite3", marker)
                self.assertIn(f"D 版本 {marker}", report)
                self.assertIn("没有满足条件的可比配对", report)
                self.assertNotIn("平均差", report)

    def test_weekly_manual_version(self) -> None:
        """空字段可手填，真实版本生效，手填占位符仍保留原文但不配对。"""
        known = self._weekly("known.sqlite3", "", "r3")
        self.assertIn("r3（人工补录）", known)
        self.assertIn("平均差 2", known)
        unknown = self._weekly("manual.sqlite3", "", "N/A")
        self.assertIn("N/A（人工补录）", unknown)
        self.assertNotIn("平均差", unknown)

    def test_corrected_copy(self) -> None:
        """另行登记已核实的新文件，旧快照保留原值且不进入新配对。"""
        self._weekly("corrected.sqlite3", "N/A")
        store = ProjectStore(self.root / "corrected.sqlite3")
        path = self.root / "corrected.csv"
        original = self.path.read_bytes()
        path.write_bytes(original.replace(b"N/A", b"r3"))
        for line in (2, 3):
            preview = project_command(store, "sample", f'record-run "{path}" {line}')
            confirm = preview.splitlines()[-1].removeprefix("/project ")
            project_command(store, "sample", confirm)
        with store._transaction(write=True) as db:
            db.execute("UPDATE item_revisions SET created_at='2026-12-15 12:00:00'")
            versions = [
                json.loads(row[0])["fields"]["dataset_version"]
                for row in db.execute("SELECT source_json FROM experiment_snapshots")
            ]
        self.assertCountEqual(versions, ["N/A", "N/A", "r3", "r3"])
        report = project_command(
            ProjectStore(store.path), "sample", "weekly 2026-12-16"
        )
        self.assertIn("配对 1 · 平均差 2", report)
        self.assertEqual(report.count("缺少数据版本，未配对"), 2)
        self.assertEqual(original, self.path.read_bytes())

    def test_manuscript_placeholders(self) -> None:
        """同一占位符不能成为已核验的表内反例，真版本保留原有结论。"""
        tex = self.root / "draft.tex"
        tex.write_text(
            r"""\begin{document}
在所有数据集都最优。
\begin{tabular}{lc}
方法 & D \\
A & 80 \\
B & 82 \\
\end{tabular}
\end{document}
""",
            encoding="utf8",
        )
        args = [
            str(tex),
            str(self.path),
            "A",
            "val",
            "50",
            "F1",
            "7,8",
            "0",
            "raw",
            "max",
        ]
        for marker in ("r3", "", "N/A", "unknown", "?"):
            with self.subTest(marker=marker):
                pair = _A.replace("r1", marker) + _B.replace("r2", marker)
                self.path.write_text(
                    _HEADER + pair + pair.replace(",7,", ",8,"), encoding="utf8"
                )
                text = manuscript_report(args)
                if marker == "r3":
                    self.assertIn("日志复算一致", text)
                    continue
                self.assertIn("数据版本未知", text)
                self.assertIn("仅表内反例", text)
                self.assertNotIn("日志复算一致", text)
                if marker:
                    filtered = manuscript_report([*args, "--version", marker])
                    self.assertNotIn("日志复算一致", filtered)
                    self.assertIn("数据版本未知", filtered)
