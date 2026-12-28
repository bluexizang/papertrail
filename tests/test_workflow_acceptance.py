"""检查离线验收本身能否保留失败及缺失证据，不把跳过算作成功。"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from papertrail.cli import main
from papertrail.local_export import write_markdown
from papertrail.project_commands import project_command
from papertrail.projects import ProjectStore
from scripts.verify_research_workflow import verify


class WorkflowAcceptanceTests(unittest.TestCase):
    """使用临时合成论文、真实索引和独立故障注入。"""

    def test_end_to_end_and_distant_evidence(self) -> None:
        """联合验收可以通过，同时保留相邻窗口未覆盖的限制。"""
        result = verify()
        self.assertEqual(
            result["counts"], {"passed": 8, "failed": 0, "blocked": 0}, result
        )
        tasks = {row["name"]: row for row in result["tasks"]}
        search = tasks["search"]
        self.assertEqual(
            [search[key]["complete_cases"] for key in ("top1", "neighbors", "full")],
            [0, 2, 3],
        )
        self.assertEqual(search["cases"][2]["neighbors"]["covered"], [1])
        self.assertEqual(search["cases"][2]["full"]["covered"], [1, 6])
        self.assertEqual(tasks["drift"]["changed"], 1)
        self.assertEqual(tasks["experiment"]["pairs"], 2)
        self.assertTrue(all(not row["human_review"] for row in result["tasks"]))

    def test_retrieval_failure_blocks_only_dependent_tasks(self) -> None:
        """检索失败时仍核对独立实验，不能虚报后续收录和导出。"""
        with patch(
            "scripts.verify_research_workflow.PaperLibrary.search",
            side_effect=RuntimeError("预设检索失败"),
        ):
            result = verify()
        self.assertEqual(result["counts"], {"passed": 2, "failed": 1, "blocked": 5})
        tasks = {row["name"]: row for row in result["tasks"]}
        self.assertEqual(tasks["search"]["reason"], "预设检索失败")
        self.assertEqual(tasks["citations"]["dependencies"], ["search"])
        self.assertNotIn("elapsed_ms", tasks["publish"])
        self.assertEqual(tasks["experiment"]["status"], "passed")

    def test_drift_rejects_wrong_item_or_chunk_with_correct_counts(self) -> None:
        """只调换变化行和正常行的编号，原有状态计数完全不变。"""
        for field in (0, 1):
            with self.subTest(field=field):

                def misplaced(store: ProjectStore, thread: str, text: str) -> str:
                    """分别注入条目错配与原文片段错配。"""
                    report = project_command(store, thread, text)
                    if text != "check all" or "已变化" not in report:
                        return report
                    header, *lines = report.splitlines()
                    rows = [line.split(" · ") for line in lines]
                    wrong = next(row for row in rows if "已变化" in row[-1])
                    other = next(row for row in rows if "索引文本一致" in row[-1])
                    wrong[field], other[field] = other[field], wrong[field]
                    return "\n".join([header, *(" · ".join(row) for row in rows)])

                with patch(
                    "scripts.verify_research_workflow.project_command", misplaced
                ):
                    result = verify()
                tasks = {row["name"]: row for row in result["tasks"]}
                self.assertEqual(tasks["drift"]["status"], "failed")
                self.assertEqual(tasks["drift"]["reason"], "变化没有精确定位")
                self.assertEqual(tasks["experiment"]["status"], "passed")

    def test_experiment_rejects_misleading_numeric_prefixes(self) -> None:
        """篡改导出中的统计、版本或提示归属，验证实际文件被拒。"""
        for original, altered in (
            ("平均改善 2", "平均改善 20"),
            ("平均改善 2", "平均改善 2.9"),
            ("3 组 · 2 对", "3 组 · 12 对"),
            ("差值样本标准差 1.414213562", "差值样本标准差 1.4142135629"),
            (" / 数据集版本 未知", ""),
            ("数据集版本 未知 · 配对 2", "数据集版本 r1 · 配对 2"),
            ("需核实版本", "版本已核实"),
            (
                "validation / 80 轮 / 数据集版本 未知 · 提示 · 数据集版本未知",
                "validation / 50 轮 / 数据集版本 未知 · 提示 · 数据集版本未知",
            ),
        ):
            with self.subTest(altered=altered):

                def corrupt(folder: Path, name: str, data: bytes) -> str:
                    """仅改写临时目录中的实验报告内容。"""
                    damaged = data.replace(original.encode(), altered.encode())
                    self.assertNotEqual(damaged, data)
                    return write_markdown(folder, name, damaged)

                with patch("papertrail.experiment_report.write_markdown", corrupt):
                    result = verify()
                tasks = {row["name"]: row for row in result["tasks"]}
                self.assertEqual(tasks["experiment"]["status"], "failed")
                self.assertEqual(tasks["experiment"]["reason"], "同条件配对统计不符")
                self.assertEqual(tasks["drift"]["status"], "passed")

    def test_full_suite_prepares_empty_checkout(self) -> None:
        """新检出缺少运行及输出目录时，发现测试前建立目录，不读取配置。"""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)

            def discover(path: str) -> unittest.TestSuite:
                """模拟发现过程，要求临时文件的父目录存在。"""
                self.assertEqual(Path(path), root / "tests")
                for name in (".runtime", "outputs"):
                    self.assertTrue((root / name).is_dir())
                return unittest.TestSuite()

            with (
                patch("papertrail.cli.ROOT", root),
                patch("sys.argv", ["run.py", "test"]),
                patch("papertrail.cli.Settings.from_env") as settings,
                patch("unittest.defaultTestLoader.discover", side_effect=discover),
                patch("sys.stderr", new=io.StringIO()),
            ):
                self.assertEqual(main(), 0)
                self.assertEqual(main(), 0)
            settings.assert_not_called()

    def test_cli_signals_incomplete_work_without_loading_personal_settings(
        self,
    ) -> None:
        """命令行保留未完成项并以非零状态退出，不读个人模型配置。"""
        payload = {"tasks": [{"status": "blocked"}]}
        output = io.StringIO()
        with (
            patch("sys.argv", ["run.py", "test", "--suite", "workflow"]),
            patch("papertrail.cli.Settings.from_env") as settings,
            patch("scripts.verify_research_workflow.verify", return_value=payload),
            redirect_stdout(output),
        ):
            self.assertEqual(main(), 1)
        settings.assert_not_called()
        self.assertEqual(json.loads(output.getvalue()), payload)

    def test_invalid_citation_acceptance_is_detected(self) -> None:
        """若校验器误放行伪造摘录，验收应立即阻止收录链。"""
        with patch(
            "scripts.verify_research_workflow.render_response",
            return_value={"valid": True},
        ):
            result = verify()
        tasks = {row["name"]: row for row in result["tasks"]}
        self.assertEqual(tasks["citations"]["status"], "failed")
        self.assertFalse(tasks["citations"]["rejected_changed"])
        self.assertEqual(tasks["collect"]["status"], "blocked")
        self.assertEqual(tasks["experiment"]["status"], "passed")
