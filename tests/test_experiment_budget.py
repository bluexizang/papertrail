"""用临时合成数据检查单卡组合、重算、反例和终端边界。"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

from papertrail.config import Settings
from papertrail.experiment_report import experiment_report
from papertrail.terminal import chat_loop

Row = dict[str, Any]


def _test(method: str, role: str, seed: int = 8) -> Row:
    """控制组的两套预测相同，其他实验的改善预测互斥。"""
    return dict(
        name=method,
        role=role,
        baseline="base",
        candidate=method,
        epochs=10,
        seeds=[seed],
        A=[-1, 1] if role == "control" else [2, 4],
        B=[-1, 1],
    )


def _run(method: str, seed: int, score: int, seconds: int) -> Row:
    """构建单卡合成测量，额外列不得进入报告。"""
    return dict(
        method=method,
        dataset="demo",
        dataset_version="r1",
        split="dev",
        seed=seed,
        epochs=10,
        metric="F1",
        value=score,
        commit="v1",
        config_hash=method,
        device="gpu0",
        gpu_count=1,
        elapsed_seconds=seconds,
        internal="PRIVATE",
    )


class ExperimentBudgetTests(unittest.TestCase):
    """八小时方案不依赖外部数据，也不接触训练设备。"""

    def setUp(self) -> None:
        """把第一组结果与三种补测的历史计时分开。"""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.spec = self.root / "PRIVATE plan.json"
        self.log = self.root / "PRIVATE measurements.csv"
        self.plan = dict(
            dataset="demo",
            dataset_version="r1",
            split="dev",
            metric="F1",
            direction="max",
            device="gpu0",
            A="结构有效",
            B="仅训练效应",
            methods={
                k: dict(commit="v1", config_hash=k)
                for k in ["base", "probe", "ablate", "schedule", "control"]
            },
            tests=[
                _test("probe", "test", 7),
                _test("ablate", "A"),
                _test("schedule", "B"),
                _test("control", "control"),
            ],
        )
        self.rows = [
            _run("base", 7, 70, 3600),
            _run("probe", 7, 73, 3600),
            _run("ablate", 1, 80, 21600),
            _run("schedule", 1, 60, 23400),
            _run("control", 1, 70, 14400),
        ]

    def write(self) -> str:
        """写入用户明确选择的两个临时文件，返回原始方案指纹。"""
        self.spec.write_text(json.dumps(self.plan), encoding="utf-8")
        if self.log.suffix == ".csv":
            with self.log.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
                writer.writeheader()
                writer.writerows(self.rows)
        else:
            self.log.write_text("\n".join(map(json.dumps, self.rows)), encoding="utf-8")
        return hashlib.sha256(self.spec.read_bytes()).hexdigest()

    def report(self, hours: str = "8") -> str:
        """走实际 /experiment 参数解析和摘要检查。"""
        digest = self.write()
        report = experiment_report(
            f'budget "{self.spec}" "{self.log}" {hours} {digest}'
        )
        self.assertNotIn("PRIVATE", report)
        return report

    def test_counterfactual_outcomes_change_priority(self) -> None:
        """固定方案与计时，更换一条实验结果，建议和结论应一同改变。"""
        for score, verdict, choice, seconds in (
            (73, "仅 A 相容", "ablate", 25200),
            (70, "仅 B 相容", "schedule", 27000),
            (67, "均不相容", "control", 18000),
        ):
            self.rows[1]["value"] = score
            result = self.report()
            self.assertIn(verdict, result)
            self.assertIn(f"推荐组合：{choice}\n", result)
            self.assertIn(f"{seconds}/28800 秒", result)

    def test_shared_baseline_avoids_greedy_control(self) -> None:
        """一个廉价但无法区分的对照不应挤掉两个能共享基线的实验。"""
        self.rows[2]["elapsed_seconds"] = 10800
        self.rows[3]["elapsed_seconds"] = 14400
        self.rows[4]["elapsed_seconds"] = 60
        output = self.report()
        self.assertIn("推荐组合：ablate、schedule\n", output)
        self.assertEqual(output.count("补 base ·"), 1)
        self.assertIn("28800/28800 秒", output)
        self.rows[2]["elapsed_seconds"] = 10800.01
        self.assertNotIn("推荐组合：ablate、schedule", self.report())

    def test_matching_time_and_paired_reuse(self) -> None:
        """只补缺失的一侧；同版本历史取慢值，跨条件耗时不替代。"""
        self.rows.extend([_run("base", 8, 70, 3600), _run("ablate", 2, 70, 28800)])
        self.assertIn("28800/28800 秒", self.report())
        self.assertNotIn("补 base ·", self.report())
        for field, mismatch in (
            ("dataset_version", "r2"),
            ("device", "gpu1"),
            ("gpu_count", 2),
            ("split", "test"),
            ("epochs", 9),
            ("commit", "v0"),
            ("config_hash", "v2"),
            ("metric", "OA"),
        ):
            with self.subTest(field=field):
                original = self.rows[-1][field]
                self.rows[-1][field] = mismatch
                self.assertIn("21600/28800 秒", self.report())
                self.rows[-1][field] = original

    def test_missing_time_unknown_duplicate_and_no_budget(self) -> None:
        """不可把未知耗时当零，也不可从重复记录中挑有利值。"""
        self.rows[2]["elapsed_seconds"] = ""
        self.rows.append(_run("probe", 7, 70, 3600))
        report = self.report("0")
        self.assertIn("耗时未知，暂缓 · ablate", report)
        self.assertIn("重复记录待查", report)
        self.assertIn("暂无完整配对组", report)
        self.assertIn("推荐组合：暂无", report)
        self.assertNotIn("仅 A 相容", report)

    def test_jsonl_min_full_seed_set_and_touching_bounds(self) -> None:
        """预定种子必须齐全，方向取反，闭区间端点同时命中。"""
        self.plan["direction"] = "min"
        self.plan["tests"][0].update(seeds=[7, 8], A=[1, 4], B=[-1, 1])
        self.rows.extend([_run("base", 8, 70, 3600)])
        self.log = self.log.with_suffix(".jsonl")
        self.assertIn("暂无完整配对组", self.report())
        self.rows.append(_run("probe", 8, 65, 3600))
        result = self.report()
        self.assertIn("平均改善 1 · 两者均相容", result)
        self.assertIn("区间重叠", result)
        self.assertIn("7 行1/2 改善-3", result)
        self.assertIn("8 行6/7 改善5", result)

    def test_conflicting_completed_predictions(self) -> None:
        """第二组实测仅落在 B 内，与第一组仅落在 A 内冲突。"""
        self.rows.extend([_run("base", 8, 70, 3600), _run("ablate", 8, 70, 21600)])
        result = self.report()
        self.assertIn("没有解释符合全部完整结果", result)
        self.assertIn("推荐组合：control\n", result)

    def test_exclude_timeout_and_no_discriminating_prediction(self) -> None:
        """失败计时不得替代成功耗时，无差别的非控制实验不应推给用户。"""
        self.log = self.log.with_suffix(".jsonl")
        self.rows[2]["status"] = "timeout"
        self.plan["tests"][2].update(A=[-1, 1])
        output = self.report()
        self.assertIn("耗时未知，暂缓 · ablate", output)
        self.assertIn("预测相同且未指定为控制组", output)
        self.assertIn("推荐组合：control\n", output)

    def test_append_completed_pair_changes_remaining_work(self) -> None:
        """实际补测后不再给已完成组合分配预算，新增基线可供后续复用。"""
        self.assertIn("推荐组合：ablate\n", self.report())
        self.rows.extend([_run("base", 8, 70, 3600), _run("ablate", 8, 73, 21600)])
        output = self.report("6.5")
        self.assertIn("推荐组合：schedule\n", output)
        self.assertIn("23400/23400 秒", output)
        self.assertNotIn("补 base ·", output)
        self.assertNotIn("补 ablate ·", output)

    def test_plan_fingerprint_and_input_rejection(self) -> None:
        """固定方案时不读取日志，变更、非法字段和重复对照均拒绝。"""
        digest = self.write()
        with patch("papertrail.experiment_budget._history") as history:
            self.assertIn(digest, experiment_report(f'budget "{self.spec}"'))
            self.spec.write_bytes(self.spec.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                experiment_report(f'budget "{self.spec}" "{self.log}" 8 {digest}')
            history.assert_not_called()
        for hours in ("-1", "NaN", "inf", "1e8"):
            with self.assertRaises(ValueError):
                self.report(hours)
        self.rows[0]["elapsed_seconds"] = -1
        with self.assertRaisesRegex(ValueError, "秒数无效"):
            self.report()
        self.rows[0]["elapsed_seconds"] = 1
        for update in (
            dict(A=[5, 1]),
            dict(B=[False, 1]),
            dict(seeds=[1, 1]),
            dict(path="other.csv"),
            dict(role="invent"),
        ):
            with (
                self.subTest(update=update),
                self.assertRaisesRegex(ValueError, "方案"),
            ):
                self.plan["tests"][0] = dict(_test("probe", "test", 7), **update)
                self.report()
        self.plan["tests"][0] = dict(_test("ablate", "test"), name="again")
        with self.assertRaisesRegex(ValueError, "方案"):
            self.report()

    def test_terminal_read_only_and_unpinned_warning(self) -> None:
        """真实终端无需问答服务；未附旧摘要时标记为探索。"""
        self.write()
        before = self.log.read_bytes()
        command = f'/experiment budget "{self.spec}" "{self.log}" 8'
        args = argparse.Namespace(
            thread="demo", online=False, online_only=False, folder=None
        )
        out = io.StringIO()
        with (
            patch("builtins.input", side_effect=[command, "/exit"]),
            patch("papertrail.runtime.run_question") as model,
            redirect_stdout(out),
        ):
            asyncio.run(chat_loop(Settings(data_dir=self.root), args))
        model.assert_not_called()
        self.assertIn("仅作探索", out.getvalue())
        self.assertIn("推荐组合：ablate", out.getvalue())
        self.assertNotIn("PRIVATE", out.getvalue())
        self.assertEqual(before, self.log.read_bytes())
