"""使用合成日志核对条件、改善方向、复算和终端只读边界。"""

import argparse
import asyncio
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from papertrail.config import ROOT, Settings
from papertrail.experiment_compare import compare_runs
from papertrail.experiment_log import Run, read_log
from papertrail.experiment_plan import repair_plan
from papertrail.experiment_report import experiment_report
from papertrail.terminal import chat_loop

_DEMO = ROOT / "examples" / "paired_runs.csv"


class ExperimentTests(unittest.TestCase):
    """只读随附的合成示例和临时日志。"""

    def setUp(self) -> None:
        """建立两个训练设置及一个没有对照的测试划分。"""
        self.runs, self.digest = read_log(_DEMO)
        folder = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def report(self, rows: list[Run], direction: str = "max") -> list:
        """统一选择示例的比较方法与指标。"""
        return compare_runs(rows, "base", "trial", "accuracy", direction)

    def test_paired(self) -> None:
        """只用同种子、同轮数、同划分的 2 对计算差值。"""
        unmatched, group, longer = self.report(self.runs)
        self.assertIsNone(unmatched.mean)
        self.assertIsNone(longer.mean)
        self.assertEqual(group.mean, Decimal(2))
        self.assertAlmostEqual(group.sample_sd, Decimal(2).sqrt())
        self.assertEqual([p.gain for p in group.pairs], [1, 3])
        self.assertIn("划分不一致", str(group.warnings))
        self.assertIn("轮数覆盖不一致", str(group.warnings))
        self.assertEqual(self.report(self.runs, "min")[1].mean, -2)

    def test_duplicate_and_missing(self) -> None:
        """重复项整对排除，避免保留最优行。"""
        altered = replace(self.runs[1], line=12, value=Decimal("99.99"))
        group = self.report(self.runs + [altered])[1]
        self.assertEqual(group.mean, 3)
        self.assertIsNone(group.sample_sd)
        self.assertIn("重复 2 条，行 3,12", group.excluded[0])
        self.assertIn("缺少 trial", group.excluded[1])

    def test_different_seed_or_dataset(self) -> None:
        """单独改变种子、数据集或指标不能拼出对照。"""
        for changes in ({"seed": 99}, {"dataset": "other"}, {"split": "test"}):
            rows = [self.runs[0], replace(self.runs[1], **changes)]
            self.assertFalse(any(g.pairs for g in self.report(rows)))
        with self.assertRaises(ValueError):
            self.report([self.runs[0], replace(self.runs[1], metric="loss")])

    def test_metadata_drift(self) -> None:
        """版本与配置缺失、漂移须可见。"""
        self.runs[2] = replace(self.runs[2], config_hash="", commit="changed")
        warnings = str(self.report(self.runs)[1].warnings)
        self.assertIn("缺少配置摘要", warnings)
        self.assertIn("代码版本不一致", warnings)

    def test_pagination(self) -> None:
        """含空格路径和方法名的翻页命令可直接重放。"""
        path = self.root / "两组 日志.csv"
        header = "method,dataset,split,seed,epochs,metric,value\n"
        path.write_text(
            header
            + "".join(
                f"{method},sample,test,{seed},5,loss,0.1\n"
                for seed in range(40)
                for method in ("baseline A", "B")
            ),
            encoding="utf8",
        )
        command = f'"{path}" "baseline A" B loss min'
        report = experiment_report(command)
        second = report.splitlines()[-1]
        self.assertTrue(second.startswith("/experiment "))
        last = experiment_report(second.removeprefix("/experiment "))
        self.assertIn("种子 39", last)
        self.assertIn("基线减候选", last)
        with self.assertRaises(ValueError):
            experiment_report(command + " 99")

    def test_plan_budget_and_epoch_confound(self) -> None:
        """两条 50 轮缺项入选，80 轮缺项暂缓，候选顺序不依赖结果。"""
        result = experiment_report(f'"{_DEMO}" base trial accuracy max plan 100')
        self.assertIn("估算 100/100 轮", result)
        self.assertIn("暂缓 · synthetic / validation / 种子 3 / 80 轮", result)
        self.assertIn("排除训练时长影响", result)
        self.assertIn("没有启动训练", result)
        altered = [replace(r, value=Decimal(0)) for r in reversed(self.runs)]
        self.assertEqual(
            repair_plan(self.runs, "base", "trial", "accuracy", 100),
            repair_plan(altered, "base", "trial", "accuracy", 100),
        )

    def test_plan_rejects_ambiguous_runs(self) -> None:
        """重复记录不消耗轮数，零预算仅列建议。"""
        summary, lines = repair_plan(
            [*self.runs, self.runs[-1]], "base", "trial", "accuracy", 0
        )
        self.assertIn("预算内 0 对", summary[0])
        self.assertIn("重复待查 1 组", summary[0])
        self.assertEqual(sum(line.startswith("暂缓") for line in lines), 2)
        self.assertTrue(lines[-1].startswith("先核对重复记录"))
        with self.assertRaises(ValueError):
            experiment_report(f'"{_DEMO}" base trial accuracy max plan -1')

    def test_terminal(self) -> None:
        """终端输出文件摘要、不改原文件、不调用问答服务。"""
        args = argparse.Namespace(
            thread="demo", online=False, online_only=False, folder=None
        )
        commands = [
            "/experiment",
            f'/experiment "{_DEMO}" base trial accuracy max',
            "/exit",
        ]
        output = io.StringIO()
        with (
            patch("builtins.input", side_effect=commands),
            patch("papertrail.runtime.run_question") as run,
            redirect_stdout(output),
        ):
            asyncio.run(chat_loop(Settings(data_dir=self.root), args))
        run.assert_not_called()
        self.assertIn(self.digest, output.getvalue())
        self.assertIn("平均改善 2", output.getvalue())
        self.assertEqual(read_log(_DEMO)[1], self.digest)
