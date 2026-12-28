"""真人研究准备工具的隔离演练。只使用临时合成数据，不启动实测。"""

from __future__ import annotations

import io
import json
import sqlite3
import subprocess
import tempfile
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from scripts import researcher_study as study


class StudyTests(unittest.TestCase):
    """每项测试创建新的匿名演练数据库。"""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory(dir=study.ROOT / ".runtime")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        override = patch.object(study, "ROOT", self.root)
        override.start()
        self.addCleanup(override.stop)
        self.plan = study.plan(4)
        self.identifier = self.plan["study"]
        self.slots = self.plan["slots"]
        self.path = study._location("demo", self.identifier)

    def execute(self, action: str, **data: object) -> study.Row:
        return study._execute(action, self.identifier, "demo", data)

    def observe(self, index: int = 0, **changes: object) -> study.Row:
        """构造合成观察，每场次均从计划取编号、组别及任务。"""
        row = self.slots[index]
        return {
            "slot": row["slot"],
            "arm": row["arm"],
            "task": row["task"],
            "status": "completed",
            "seconds": 90,
            "verify_seconds": 20,
            "burden": 3,
            "tool_failures": 0,
            "cost_microusd": None,
            **changes,
        }

    @staticmethod
    def score(code: str, **changes: object) -> study.Row:
        return {
            "review_code": code,
            "quality": 3,
            "errors": 1,
            "unsupported": 0,
            "evidence_hit": 2,
            "evidence_total": 3,
            "review_seconds": 14,
            "decision_expected": "change",
            "decision_actual": "change",
            "decision_correct": True,
            **changes,
        }

    def cli_error(self, args: list[str], raw: str = "") -> str:
        """仅捕获命令行错误，防止原始输入进入日志。"""
        error = io.StringIO()
        output = io.StringIO()
        with (
            patch("sys.stdin", io.TextIOWrapper(io.BytesIO(raw.encode()))),
            redirect_stderr(error),
            redirect_stdout(output),
        ):
            self.assertEqual(study.main(args), 2)
        self.assertEqual(output.getvalue(), "")
        self.assertNotIn("synthetic-private", error.getvalue())
        return error.getvalue()

    def test_plan_balances_periods_tasks_and_adjacent_groups(self) -> None:
        """每人不重复，块内顺序平衡，四块后任务与期次完全交叉。"""
        slots = study.plan(16)["slots"]
        self.assertEqual(len({r["slot"] for r in slots}), 64)
        transitions = Counter()
        for person in range(1, 17):
            own = [r for r in slots if r["participant"] == person]
            self.assertEqual({r["task"] for r in own}, {1, 2, 3, 4})
            order = [r["arm"] for r in own]
            self.assertCountEqual(order, study.ARMS)
            transitions.update(zip(order, order[1:]))
        self.assertEqual(len(transitions), 12)
        self.assertEqual(set(transitions.values()), {4})
        for left, right in (("arm", "period"), ("arm", "task"), ("period", "task")):
            counts = Counter((r[left], r[right]) for r in slots)
            self.assertEqual(len(counts), 16)
            self.assertEqual(set(counts.values()), {4})
        for value in (0, 3, 5, True, 4.0, 10004):
            with self.assertRaises(ValueError):
                study.plan(value)

    def test_mode_and_path_rejection(self) -> None:
        """没有双重确认不进入实测。错库、路径参数及损坏计划拒绝汇总。"""
        for flag in ("--live", "--consent-confirmed", "--liv"):
            self.cli_error(["plan", flag])
        with self.assertRaises(ValueError):
            study.plan(4, mode="live")
        for code in ("../synthetic-private", self.identifier.upper() + "X", "f" * 16):
            self.cli_error(["summary", "--study", code])
        self.assertFalse((self.path.parent.parent / "live").exists())
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE study SET mode='invalid'")
        with self.assertRaises(ValueError):
            self.execute("summary")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE study SET mode='demo'")
            db.execute("DELETE FROM slots WHERE participant=1")
        with self.assertRaises(ValueError):
            self.execute("summary")

    def test_invalid_input_never_enters_database(self) -> None:
        """错误组、非数、布尔、越界、重复键及额外文本都拒绝入库。"""
        args = ["record", "--study", self.identifier]
        for change in (
            {"slot": "synthetic-private"},
            {"arm": "llm"},
            {"task": True},
            {"task": 2},
            {"status": "unknown"},
            {"seconds": 0},
            {"seconds": 86401},
            {"seconds": None},
            {"seconds": float("nan")},
            {"burden": False},
            {"burden": 8},
            {"tool_failures": -1},
            {"cost_microusd": float("inf")},
            {"verify_seconds": 91},
            {"seconds": "90"},
            {"status": "tool_failed"},
            {"note": "synthetic-private"},
        ):
            self.cli_error(args, json.dumps(self.observe(**change)))
        raw = json.dumps(self.observe())
        for invalid in (raw[:-1] + ',"task":1}', raw + raw, " ", "x" * 4097, "[]"):
            self.cli_error(args, invalid)
        self.assertNotIn(b"synthetic-private", self.path.read_bytes())
        self.assertEqual(self.execute("summary")["arms"]["manual"]["recorded"], 0)

    def test_competing_duplicate_records_keep_one_observation(self) -> None:
        """两个连接争同一条记录，只有一条回执成功。"""
        barrier = Barrier(2)

        def insert(seconds: int) -> bool:
            barrier.wait(timeout=5)
            try:
                self.execute("record", **self.observe(seconds=seconds))
            except sqlite3.IntegrityError:
                return False
            return True

        with ThreadPoolExecutor(2) as pool:
            self.assertCountEqual(pool.map(insert, [91, 92]), [True, False])
        result = self.execute("summary")["arms"]["manual"]
        self.assertEqual(result["missing"], 3)
        self.assertEqual(result["metrics"]["seconds"]["n"], 1)
        self.assertIn(result["metrics"]["seconds"]["median"], (91, 92))

    def test_review_constraints_and_code_separation(self) -> None:
        """评审只能按完成回执独立写一次，不能夹带观察组或参与者。"""
        done = self.execute("record", **self.observe())
        self.assertEqual(set(done), {"status", "review_code", "mode", "protocol"})
        code = done["review_code"]
        self.assertRegex(code, r"^[0-9a-f]{32}$")
        for change in (
            {"quality": 5},
            {"errors": False},
            {"evidence_hit": 4},
            {"evidence_total": 0},
            {"unsupported": -1},
            {"review_seconds": 0},
            {"decision_correct": 1},
            {"decision_actual": "keep"},
            {"decision_expected": "unknown"},
            {"participant": 1},
            {"arm": "manual"},
            {"review_code": "f" * 32},
            {"review_code": self.slots[0]["slot"]},
        ):
            with self.assertRaises(ValueError):
                self.execute("review", **self.score(code, **change))
        self.execute("review", **self.score(code))
        with self.assertRaises(sqlite3.IntegrityError):
            self.execute("review", **self.score(code, quality=0))
        report = self.execute("summary")
        self.assertEqual(report["arms"]["manual"]["metrics"]["quality"]["median"], 3)
        for secret in (code, self.slots[0]["slot"], self.identifier):
            self.assertNotIn(secret, json.dumps(report))

    def test_missing_timeouts_unreviewed_and_withdrawals(self) -> None:
        """故障时长和费用照计，未知与零、未完成与缺评分别统计。"""
        observations = [
            self.observe(0, status="timeout", seconds=600, cost_microusd=200),
            self.observe(
                1, status="withdrawn", seconds=None, verify_seconds=None, burden=None
            ),
            self.observe(2, status="tool_failed", tool_failures=2),
            self.observe(3, status="incomplete"),
        ]
        for data in observations:
            self.assertIsNone(self.execute("record", **data)["review_code"])
        self.execute("record", **self.observe(6, cost_microusd=0))
        before = self.path.read_bytes()
        report = self.execute("summary")
        self.assertEqual(self.path.read_bytes(), before)
        rows = report["arms"]
        self.assertEqual(rows["llm"]["withdrawn"], 1)
        self.assertEqual(rows["papertrail"]["metrics"]["all_tool_failures"]["sum"], 2)
        self.assertEqual(rows["rag"]["incomplete"], 1)
        manual = rows["manual"]
        self.assertEqual(manual["missing"], 2)
        self.assertEqual(manual["timeout"], 1)
        self.assertEqual(manual["completed"], 1)
        self.assertEqual(manual["missing_review"], 1)
        self.assertEqual(manual["metrics"]["all_seconds"]["sum"], 690)
        self.assertEqual(manual["metrics"]["all_cost_microusd"]["sum"], 200)
        self.assertEqual(manual["cost_unknown"], 0)
        self.assertIsNone(manual["metrics"]["quality"]["median"])
        self.assertIsNone(rows["rag"]["metrics"]["all_cost_microusd"]["sum"])

    def test_paired_denominators_and_decision_buckets(self) -> None:
        """比较同一人的两个完成场次，未评分或缺答只缩小对应指标分母。"""
        cases = [
            ("change", "change", True),
            ("keep", "keep", True),
            ("keep", "change", False),
            ("change", "keep", False),
            ("change", "change", False),
        ]
        for index, (expected, actual, correct) in zip(
            [0, 2, 6, 8, 12], cases, strict=True
        ):
            done = self.execute("record", **self.observe(index, seconds=100 + index))
            self.execute(
                "review",
                **self.score(
                    done["review_code"],
                    quality=index % 4,
                    decision_expected=expected,
                    decision_actual=actual,
                    decision_correct=correct,
                ),
            )
        self.execute("record", **self.observe(7, seconds=96, burden=None))
        report = self.execute("summary")
        paired = report["papertrail_minus"]["manual"]
        self.assertEqual(
            paired["seconds"],
            {
                "planned": 4,
                "n": 2,
                "missing": 2,
                "median_delta": -4.0,
                "higher": 1,
                "lower": 1,
                "equal": 0,
            },
        )
        self.assertEqual(paired["burden"]["n"], 1)
        self.assertEqual(paired["quality"]["n"], 1)
        self.assertEqual(paired["quality"]["median_delta"], 2)
        self.assertIsNone(report["papertrail_minus"]["llm"]["quality"]["median_delta"])
        for key in study.DECISIONS:
            self.assertEqual(
                sum(row["decisions"][key] for row in report["arms"].values()), 1
            )

    def test_synthetic_study_with_partial_followup(self) -> None:
        """四人十六场合成演练，保留缺录、缺评及每项有效配对。"""
        states = ["timeout", "withdrawn", "tool_failed", "incomplete"]
        decisions = [
            ("change", "change", True),
            ("keep", "keep", True),
            ("keep", "change", False),
            ("change", "keep", False),
            ("change", "change", False),
        ]
        for index in range(15):
            status = states[index] if index < 4 else "completed"
            receipt = self.execute(
                "record",
                **self.observe(
                    index,
                    status=status,
                    seconds=60 + index,
                    verify_seconds=10,
                    burden=index % 7 + 1,
                    tool_failures=int(status == "tool_failed"),
                ),
            )
            if index < 5:
                continue
            expected, actual, correct = decisions[index % 5]
            self.execute(
                "review",
                **self.score(
                    receipt["review_code"],
                    errors=0,
                    review_seconds=20,
                    decision_expected=expected,
                    decision_actual=actual,
                    decision_correct=correct,
                ),
            )
        result = self.execute("summary")
        counts = [
            (r["planned"], r["recorded"], r["completed"], r["reviewed"])
            for r in result["arms"].values()
        ]
        self.assertEqual(
            counts, [(4, 4, 3, 3), (4, 3, 2, 1), (4, 4, 3, 3), (4, 4, 3, 3)]
        )
        for field in study.DECISIONS:
            self.assertEqual(
                sum(r["decisions"][field] for r in result["arms"].values()), 2
            )
        pairs = result["papertrail_minus"]
        self.assertEqual(
            [(p["seconds"]["n"], p["quality"]["n"]) for p in pairs.values()],
            [(3, 3), (2, 1), (3, 3)],
        )

    def test_four_cli_processes_use_an_isolated_demo(self) -> None:
        """在四个解释器进程中分步录入，核实重开库后汇总。"""

        def command(*args: str, payload: study.Row | None = None) -> study.Row:
            script = (
                "import sys;from pathlib import Path;"
                "from scripts import researcher_study as s;"
                "s.ROOT=Path(sys.argv.pop(1));raise SystemExit(s.main())"
            )
            result = subprocess.run(
                [str(study.PYTHON), "-B", "-c", script, str(self.root), *args],
                cwd=Path(study.__file__).resolve().parents[1],
                timeout=20,
                input=json.dumps(payload),
                text=True,
                capture_output=True,
                check=True,
            )
            return json.loads(result.stdout)

        plan = command("plan", "--participants", "4")
        args = ("--study", plan["study"])
        row = self.observe(slot=plan["slots"][0]["slot"])
        done = command("record", *args, payload=row)
        command("review", *args, payload=self.score(done["review_code"]))
        summary = command("summary", *args)
        self.assertEqual(summary["mode"], "demo")
        self.assertEqual(summary["arms"]["manual"]["reviewed"], 1)
