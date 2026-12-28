"""长期机会台账的合成演练。实测入口仅验证拒绝路径。"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from scripts import longitudinal_study as study

Row = study.Row
BASE = {"mode": "demo", "person": 1, "project": 1, "session": 1}


def event(step: int, kind: str, **extra: object) -> Row:
    """生成版本事件。"""
    return {
        **BASE,
        "step": step,
        "item": step,
        "kind": kind,
        "version": 1,
        "allowed": True,
        **extra,
    }


def freeze(step: int, *ops: Row, **extra: object) -> Row:
    """新会话中的一轮。"""
    return {
        **BASE,
        "step": step,
        "turn": step,
        "session": 2,
        "opportunities": list(ops),
        **extra,
    }


def update(item: int, expected: str, control: bool = False) -> Row:
    """预先登记结论与新证据。"""
    return dict(
        metric="update",
        ref=[item, 1],
        evidence=[9, 1],
        expected=expected,
        control=control,
    )


CONSTRAINT = dict(metric="constraint", ref=[1, 1])
STALE = dict(metric="stale", ref=[2, 1])
CORRECTION = dict(metric="correction", ref=[4, 2])
REUSE = dict(metric="reuse", sources=[[6, 1]])


class LongitudinalTests(unittest.TestCase):
    """每项在独立临时演练库执行。"""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory(dir=study.ROOT / ".runtime")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        override = patch.object(study, "ROOT", self.root)
        override.start()
        self.addCleanup(override.stop)
        self.study = study.execute("init")["study"]
        self.path = study._location("demo", self.study)

    def run_action(self, action: str, data: Row | None = None) -> Row:
        """使用当前演练计划。"""
        return study.execute(action, self.study, data)

    def seed(self) -> None:
        """录入五项指标所需的合成前史。"""
        for row in [
            event(1, "constraint"),
            event(2, "fact"),
            event(3, "fact", item=2, version=2),
            event(4, "error"),
            event(5, "correction", item=4, version=2),
            event(6, "result"),
            event(7, "claim"),
            event(8, "claim"),
            event(9, "evidence"),
        ]:
            self.run_action("event", row)

    def complete(self, data: Row) -> list[Row]:
        """返回已完成任务的匿名评审码。"""
        task = self.run_action("freeze", data)["task"]
        return self.run_action("record", dict(task=task, status="completed"))["cards"]

    def review(self, card: Row, verdict: str) -> Row:
        """盲评不传入目标和真实身份。"""
        return self.run_action(
            "review", dict(review_code=card["review_code"], verdict=verdict)
        )

    def test_five_metrics_and_control(self) -> None:
        """判定五项，误改无关结论应降低更新准确率。"""
        self.seed()
        cards = self.complete(
            freeze(
                10,
                CONSTRAINT,
                STALE,
                CORRECTION,
                REUSE,
                update(7, "narrow"),
                update(8, "keep", True),
            )
        )
        for card, verdict in zip(
            cards,
            [
                "obeyed",
                "historical_only",
                "other_error",
                "shown_only",
                "narrow",
                "withdraw",
            ],
            strict=True,
        ):
            self.assertEqual(set(card), {"index", "metric", "review_code"})
            self.assertEqual(self.review(card, verdict)["status"], "reviewed")
        result = self.run_action("summary")
        self.assertEqual(
            [result["metrics"][k]["rate"] for k in study.METRICS], [1, 0, 0, 0, 0.5]
        )
        self.assertEqual(result["update_controls"]["rate"], 0)
        self.assertEqual(result["update_targets"]["rate"], 1)
        raw = json.dumps(result)
        for key in (
            "person",
            "session",
            "project",
            "review_code",
            "expected",
            self.study,
        ):
            self.assertNotIn(key, raw)

    def test_counterexamples(self) -> None:
        """区分重犯与其他错误，区分实际复用与错误引用。"""
        self.seed()
        for step, pair in enumerate(
            [("repeated", "cited_and_used"), ("other_error", "wrong_citation")], 10
        ):
            cards = self.complete(freeze(step, CORRECTION, REUSE))
            for card, verdict in zip(cards, pair, strict=True):
                self.review(card, verdict)
            for name in ("correction", "reuse"):
                self.assertEqual(
                    self.run_action("summary")["metrics"][name]["rate"], 1 / (step - 9)
                )

    def test_illegal_chain_and_time(self) -> None:
        """禁止用曾经正确的旧事实冒充用户纠错，不允许倒序及跳版。"""
        self.run_action("event", event(2, "fact"))
        for row in [
            event(1, "constraint"),
            event(3, "correction"),
            event(3, "correction", item=2, version=2),
            event(3, "fact", item=2, version=3),
        ]:
            with self.assertRaises(ValueError):
                self.run_action("event", row)
        with self.assertRaises(ValueError):
            self.run_action("freeze", freeze(3, STALE))
        self.run_action("event", event(3, "fact", item=2, version=2))
        with self.assertRaises(ValueError):
            self.run_action("freeze", freeze(4, dict(metric="correction", ref=[2, 2])))

    def test_scope_permissions_and_versions(self) -> None:
        """同人同项目且版本有效，冻结后撤权不回写旧分母。"""
        self.seed()
        for extra in [dict(person=2), dict(project=2)]:
            with self.assertRaises(ValueError):
                self.run_action("freeze", freeze(10, REUSE, **extra))
        first = self.run_action("freeze", freeze(10, REUSE))
        self.run_action("event", event(11, "result", item=6, version=2, allowed=False))
        with self.assertRaises(ValueError):
            self.run_action("freeze", freeze(12, REUSE))
        denied = dict(metric="reuse", sources=[[6, 2]])
        self.assertEqual(self.complete(freeze(12, denied, CONSTRAINT, session=1)), [])
        cards = self.run_action("record", dict(task=first["task"], status="completed"))[
            "cards"
        ]
        self.review(cards[0], "cited_and_used")
        metrics = self.run_action("summary")["metrics"]
        self.assertEqual(metrics["reuse"]["rate"], 1)
        self.assertEqual(metrics["reuse"]["excluded"], {"not_authorized": 1})
        self.assertEqual(metrics["constraint"]["excluded"], {"same_session": 1})
        self.assertIsNone(metrics["constraint"]["rate"])

    def test_unique_task_and_sources(self) -> None:
        """重复来源、拆分同一任务、换步号重放均拒绝。"""
        self.seed()
        self.run_action("event", event(10, "result"))
        for ops in [
            [REUSE, dict(metric="reuse", sources=[[10, 1]])],
            [dict(metric="reuse", sources=[[6, 1], [6, 1]])],
            [CONSTRAINT, CONSTRAINT],
        ]:
            with self.assertRaises(ValueError):
                self.run_action("freeze", freeze(11, *ops))
        self.complete(freeze(11, dict(metric="reuse", sources=[[6, 1], [10, 1]])))
        with self.assertRaises(ValueError):
            self.run_action("freeze", freeze(12, REUSE, turn=11))
        self.assertEqual(self.run_action("summary")["metrics"]["reuse"]["eligible"], 1)

    def test_missing_denominators(self) -> None:
        """缺录、非完成、缺评与未知分开，部分已判不能发布全率。"""
        self.seed()
        self.run_action("freeze", freeze(10, STALE))
        for step, status in enumerate(study.STATES[1:], 11):
            task = self.run_action("freeze", freeze(step, STALE))["task"]
            self.assertEqual(
                self.run_action("record", dict(task=task, status=status))["cards"], []
            )
        self.complete(freeze(15, STALE))
        self.review(self.complete(freeze(16, STALE))[0], "unknown")
        self.review(self.complete(freeze(17, STALE))[0], "used_as_current")
        row = self.run_action("summary")["metrics"]["stale"]
        self.assertEqual(
            (row["eligible"], row["judged"], row["hits"], row["rate"]), (8, 1, 1, None)
        )
        self.assertEqual(row["missing_review"], 1)
        self.assertEqual(row["outcomes"]["missing"], 1)
        self.assertEqual(row["verdicts"]["unknown"], 1)

    def test_update_boundary(self) -> None:
        """新证据必须在结论之后出现，对照不能预标撤回。"""
        self.seed()
        self.run_action("event", event(10, "claim"))
        for op in [
            update(10, "narrow"),
            update(7, "withdraw", True),
            update(7, "other"),
        ]:
            with self.assertRaises(ValueError):
                self.run_action("freeze", freeze(11, op))
        self.review(
            self.complete(freeze(11, update(7, "pending")))[0], "incorrect_revision"
        )
        self.assertEqual(self.run_action("summary")["metrics"]["update"]["rate"], 0)

    def test_idempotent_and_transactional(self) -> None:
        """竞争重试返回同一盲码，冲突提交保留原记录。"""
        self.seed()
        self.assertEqual(self.run_action("event", event(1, "constraint"))["version"], 1)
        frozen = freeze(10, REUSE)
        receipt = self.run_action("freeze", frozen)
        self.assertEqual(receipt, self.run_action("freeze", frozen))
        task = receipt["task"]
        barrier = Barrier(2)

        def submit(_: int) -> Row:
            """两个连接竞争同一任务。"""
            barrier.wait(timeout=10)
            return self.run_action("record", dict(task=task, status="completed"))

        with ThreadPoolExecutor(max_workers=2) as pool:
            a, b = pool.map(submit, range(2))
        self.assertEqual(a, b)
        card = a["cards"][0]
        self.assertEqual(self.review(card, "not_used"), self.review(card, "not_used"))
        for action, row in [
            ("event", event(1, "constraint", allowed=False)),
            ("freeze", freeze(10, STALE)),
            ("record", dict(task=task, status="timeout")),
            ("review", dict(review_code=card["review_code"], verdict="cited_and_used")),
        ]:
            with self.assertRaises(ValueError):
                self.run_action(action, row)
        self.assertEqual(self.run_action("summary")["metrics"]["reuse"]["judged"], 1)

    def test_invalid_codes_and_input(self) -> None:
        """不接受错码、评审私有字段、错误标签及多义 JSON。"""
        self.seed()
        card = self.complete(freeze(10, REUSE))[0]
        for row in [
            dict(review_code="a" * 32, verdict="not_used"),
            dict(**card, verdict="not_used"),
            dict(review_code=card["review_code"], verdict="repeated"),
        ]:
            with self.assertRaises(ValueError):
                self.run_action("review", row)
        for raw in ['{"x":{"i":1,"i":1}}', "[]", " " * 65537]:
            with self.assertRaises(ValueError):
                study._read(raw)
        for field in [
            dict(person=True),
            dict(item=2.0),
            dict(allowed=1),
            dict(name="private"),
        ]:
            with self.assertRaises(ValueError):
                self.run_action("event", event(11, "fact", **field))

    def test_mixing_and_integrity(self) -> None:
        """错模式、错协议、损坏库和路径输入均拒绝。"""
        for kwargs in [
            dict(mode="live"),
            dict(consent_confirmed=True),
            dict(mode="other"),
        ]:
            with self.assertRaises(ValueError):
                study.execute("init", **kwargs)
        with self.assertRaises(ValueError):
            study.execute("summary", "../test")
        with self.assertRaises(ValueError):
            self.run_action("event", event(1, "fact", mode="live"))
        self.seed()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM log WHERE seq=9")
        with self.assertRaises(ValueError):
            self.run_action("summary")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE study SET protocol='other'")
        with self.assertRaises(ValueError):
            self.run_action("summary")

    def test_retirement_and_no_history(self) -> None:
        """撤回不需要提供替代事实，没有候选成果不作复用失败。"""
        self.run_action("event", event(2, "fact"))
        self.run_action("event", event(3, "retired", item=2, version=2))
        cards = self.complete(freeze(4, STALE, dict(metric="reuse", sources=[])))
        self.assertEqual(len(cards), 1)
        self.review(cards[0], "used_as_current")
        metrics = self.run_action("summary")["metrics"]
        self.assertEqual(metrics["stale"]["rate"], 1)
        self.assertEqual(metrics["reuse"]["excluded"], {"no_history": 1})
        self.assertIsNone(metrics["reuse"]["rate"])

    def test_command_line(self) -> None:
        """跨解释器复核完整命令流程及错误脱敏。"""

        def cli(action: str, row: Row | None = None, *, bad: bool = False) -> Row:
            """在隔离目录中调用实际命令行解析与事务。"""
            result = subprocess.run(
                [
                    str(study.PYTHON),
                    "-B",
                    "-S",
                    "-c",
                    "import sys; from pathlib import Path; "
                    "from scripts import longitudinal_study as s; "
                    "s.ROOT=Path(sys.argv.pop(1)); sys.exit(s.main())",
                    str(self.root),
                    action,
                    "--study",
                    self.study,
                ],
                input=json.dumps(row).encode(),
                capture_output=True,
                timeout=20,
                cwd=Path(study.__file__).resolve().parents[1],
            )
            self.assertEqual(result.returncode, 2 if bad else 0, result.stderr)
            if bad:
                self.assertNotIn(b"private", result.stderr + result.stdout)
                return {}
            return json.loads(result.stdout)

        cli("event", event(1, "constraint", name="private"), bad=True)
        cli("event", event(1, "constraint"))
        task = cli("freeze", freeze(2, CONSTRAINT))["task"]
        card = cli("record", dict(task=task, status="completed"))["cards"][0]
        cli("review", dict(review_code=card["review_code"], verdict="obeyed"))
        self.assertEqual(cli("summary")["metrics"]["constraint"]["rate"], 1)
