"""用合成实验日志检查单位疑点能否阻止不可靠的结论。"""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from papertrail.experiment_compare import compare_runs
from papertrail.experiment_log import read_log
from papertrail.experiment_report import experiment_command, experiment_report
from papertrail.experiment_sensitivity import sensitivity
from papertrail.manuscript_review import manuscript_report
from papertrail.project_commands import project_command
from papertrail.project_weekly import _chart
from papertrail.projects import ProjectStore
from tests import test_experiment_budget as budget

_HEADER = (
    "method,dataset,dataset_version,seed,split,epochs,metric,value,commit,config_hash\n"
)
_A = "A,D,r1,7,val,50,F1,0.91,abc,xyz\n"
_B = "B,D,r1,7,val,50,F1,92,abc,xyz\n"
_WARNING = "疑似比例与百分制混用"


class ExperimentUnitTests(unittest.TestCase):
    """各入口共享同一对数值，按实际选中范围独立作判断。"""

    def setUp(self) -> None:
        """隔离临时输入文件与项目数据库。"""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "runs.csv"
        self.path.write_text(_HEADER + _A + _B, encoding="utf8")
        self.command = f'"{self.path}" A B F1 max'
        self.a, self.b = read_log(self.path)[0]

    def test_report_and_export(self) -> None:
        """同种子混用时保留两条原始记录，拒绝推断换算或增幅。"""
        for text in (
            experiment_report(self.command),
            experiment_command("export " + self.command, self.root, "sample"),
        ):
            for marker in (
                _WARNING,
                "人工核实",
                "无可比记录",
                "行 2",
                "行 3",
                "0.91",
                "92",
            ):
                self.assertIn(marker, text)
            self.assertNotIn("改善 91.09", text)

    def test_group_and_ignored_rows(self) -> None:
        """种子内部均合法仍须核验整组，不引入缺项或重复种子。"""
        first = [self.a, replace(self.b, value=Decimal("0.92"))]
        second = [replace(self.a, seed=8, value=Decimal(91)), replace(self.b, seed=8)]
        for extra in [second[:1], [*second, second[0]]]:
            (group,) = compare_runs(first + extra, "A", "B", "F1", "max")
            self.assertEqual(group.mean, Decimal(".01"))
        (group,) = compare_runs(first + second, "A", "B", "F1", "max")
        self.assertIsNone(group.mean)
        self.assertEqual(len(group.excluded), 2)
        self.assertIn(_WARNING, str(group.warnings))
        other_version = [replace(r, dataset_version="r2") for r in second]
        groups = compare_runs(first + other_version, "A", "B", "F1", "max")
        self.assertEqual([g.mean for g in groups], [Decimal(".01"), Decimal(1)])

    def test_bounds_and_metrics(self) -> None:
        """常见写法明确匹配，未知指标、损失和整数边界保持兼容。"""
        for metric in (
            "F1-score",
            "macro_F1",
            "OA",
            "AA",
            "Accuracy",
            "ROC-AUC",
            "mIoU",
            "Dice",
            "准确率",
            "Recall",
            "Precision",
            "loss",
            "f1_loss",
        ):
            rows = [replace(r, metric=metric) for r in (self.a, self.b)]
            (group,) = compare_runs(rows, "A", "B", metric, "min")
            self.assertEqual(
                group.mean is None, metric not in {"loss", "f1_loss"}, metric
            )
        for x, y in [(0, 1), (1, 2), (0, 2), (1, 100), ("0.91", "1"), (91, 92)]:
            rows = [
                replace(self.a, value=Decimal(x)),
                replace(self.b, value=Decimal(y)),
            ]
            (group,) = compare_runs(rows, "A", "B", "F1", "max")
            self.assertEqual(group.mean, Decimal(y) - Decimal(x))

    def test_sensitivity(self) -> None:
        """同种子跨条件的方向判断需独立检查单位。"""
        for axis, changes in (("轮数", {"epochs": 80}), ("划分", {"split": "test"})):
            rows = [
                self.a,
                replace(self.b, value=Decimal("0.90")),
                replace(self.a, value=Decimal(91), **changes),
                replace(self.b, **changes),
            ]
            groups = compare_runs(rows, "A", "B", "F1", "max")
            text = "\n".join(sensitivity(groups, axis))
            self.assertIn(_WARNING, text)
            self.assertNotIn("反转 1 组", text)
            self.assertNotIn("反转示例", text)

    def test_table(self) -> None:
        """同列跨方法和单个单元格跨种子都需核验，仅选一行时不受干扰。"""
        tex = self.root / "table.tex"
        tex.write_text(r"A & 0.91 \\" + "\n" + r"B & 92.00 \\", encoding="utf8")
        prefix = f'table "{tex}" "{self.path}" '
        self.assertIn(
            "数值一致 1", experiment_report(prefix + "1 2 D val 50 F1 7 2 raw")
        )
        self.assertIn(_WARNING, experiment_report(prefix + "1,2 2 D val 50 F1 7 2 raw"))
        self.path.write_text(
            _HEADER + _A + _B.replace("B,D", "A,D").replace(",7,", ",8,"),
            encoding="utf8",
        )
        report = experiment_report(prefix + "1 2 D val 50 F1 7,8 2 raw")
        self.assertIn(_WARNING, report)
        self.assertIn("无法核对 1", report)
        self.assertNotIn("复算 46", report)

    def test_budget(self) -> None:
        """预算的预测区间只能与尺度可比的完整结果对照。"""
        plan = dict(
            dataset="demo",
            dataset_version="r1",
            split="dev",
            metric="F1",
            direction="max",
            device="gpu0",
            A="结构有效",
            B="仅训练效应",
            methods={
                k: dict(commit="v1", config_hash=k) for k in ("base", "probe", "ablate")
            },
            tests=[budget._test("probe", "test", 7), budget._test("ablate", "A")],
        )
        spec, log = self.root / "plan.json", self.root / "history.jsonl"
        spec.write_text(json.dumps(plan), encoding="utf8")
        rows = [
            budget._run("base", 7, 91, 3),
            budget._run("probe", 7, 92, 3),
            budget._run("ablate", 1, 88, 3),
        ]
        rows[0]["value"] = 0.91
        for mode in ("同组", "仅计时", "跨组"):
            if mode == "仅计时":
                rows[1]["value"] = 0.92
            if mode == "跨组":
                rows.extend(
                    [budget._run("base", 8, 91, 3), budget._run("ablate", 8, 92, 3)]
                )
            log.write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
            report = experiment_report(f'budget "{spec}" "{log}" 8')
            if mode == "仅计时":
                self.assertNotIn(_WARNING, report)
                self.assertIn("平均改善 0.01", report)
            else:
                self.assertIn(_WARNING, report)
                self.assertNotIn("可写结论", report)
                self.assertNotIn("平均改善", report)

    def test_manuscript(self) -> None:
        """两方法各自复算相符也不能据混用的单位宣称更优。"""
        tex = self.root / "draft.tex"
        tex.write_text(
            r"""\begin{document}
在所有数据集都最优。
\begin{tabular}{lc}
方法 & D \\
A & 0.91 \\
B & 92.00 \\
\end{tabular}
\end{document}
""",
            encoding="utf8",
        )
        self.path.write_text(
            _HEADER + _A + _B + (_A + _B).replace(",7,", ",8,"), encoding="utf8"
        )
        result = manuscript_report(
            [str(tex), str(self.path), "A", "val", "50", "F1", "7,8", "2", "raw", "max"]
        )
        self.assertIn(_WARNING, result)
        self.assertNotIn("更优", result)

    def test_registered_weekly(self) -> None:
        """真实登记并重开临时项目，周报保留原值但不画差值图。"""
        store = ProjectStore(self.root / "projects.sqlite3")
        store.create("合成项目", thread_id="sample")
        for line in (2, 3):
            preview = project_command(
                store, "sample", f'record-run "{self.path}" {line}'
            )
            project_command(
                store, "sample", preview.splitlines()[-1].removeprefix("/project ")
            )
        with store._transaction(write=True) as db:
            db.execute("UPDATE item_revisions SET created_at='2026-12-15 12:00:00'")
        text = project_command(ProjectStore(store.path), "sample", "weekly 2026-12-16")
        for marker in (_WARNING, "0.91", "92", "没有满足条件的可比配对"):
            self.assertIn(marker, text)
        self.assertNotIn("平均差", text)
        self.assertNotIn("█", text)

    def test_weekly_scope(self) -> None:
        """只阻断混用尺度的方法对，另一个正常对照照常显示。"""
        rows = [
            dict(vars(run), id=run.method, value=str(run.value))
            for run in (
                self.a,
                self.b,
                replace(self.b, method="C", value=Decimal("93")),
            )
        ]
        chart, count = _chart(rows)
        self.assertEqual(count, 1)
        self.assertEqual(chart.count(_WARNING), 2)
        self.assertIn("平均差 1", chart)
