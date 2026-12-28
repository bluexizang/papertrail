"""核对求职实验记录和已知限制，全程只使用临时库。"""

from __future__ import annotations

import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from typing import Any

from papertrail.sessions import SessionStore
from scripts.check_interview_concurrency import (
    BASELINE,
    BUDGET_REPORT,
    REPORT,
    evaluate,
)


class InterviewConcurrencyTests(unittest.TestCase):
    """验证时序、持久化快照与可重复性。"""

    report: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        """一次执行收集同一批有序事件及数据库读数。"""
        cls.report = evaluate()

    def test_lease(self) -> None:
        """同一会话有排他权，接管之后连迟到消息的归档也必须回滚。"""
        lease = self.report["lease"]
        self.assertEqual(
            [
                (e["second"], e["actor"], e["action"], e["result"])
                for e in lease["events"]
            ],
            [
                (0, "A", "acquire_and_save", "accepted"),
                (299, "B", "acquire_shared", "busy"),
                (299, "B", "save_other", "accepted"),
                (300, "B", "take_over_and_save", "accepted"),
                (300, "A", "late_save", "rejected"),
            ],
        )
        self.assertEqual(lease["final_writer"], "B")
        self.assertEqual(lease["stale_archive_rows"], 0)
        self.assertFalse(lease["expired_owner_can_renew"])

    def test_expired_receipt_does_not_restore_dispatch(self) -> None:
        """写回迟到回执后，截止时间保持原值，只有新执行者可提交派发。"""
        expiry = self.report["lease"]["expired_receipt"]
        self.assertEqual(expiry["now"] - expiry["start"], 301)
        self.assertEqual(
            expiry["initial"], {"owner": "A", "lease_until": expiry["start"] + 300}
        )
        self.assertEqual(expiry["after_receipt"], expiry["initial"])
        self.assertEqual(expiry["old_reservation_rows"], 0)
        self.assertEqual(expiry["old_dispatch"], "rejected")
        self.assertEqual(
            expiry["takeover"], {"owner": "B", "lease_until": expiry["now"] + 300}
        )
        self.assertEqual(expiry["inherited_tool_calls"], 1)
        self.assertEqual(expiry["dispatch_checks"], ["B"])
        self.assertEqual(expiry["final_tool_calls"], 2)

    def test_persisted_budget(self) -> None:
        """预留、缺失用量和收到迟到用量后均重开存储核对。"""
        budget = self.report["budget"]
        rows = budget["snapshots"]
        self.assertEqual(
            [r["r1_status"] for r in rows],
            ["reserved", "unknown", "unknown", "unknown", "settled"],
        )
        for field in ("turn_used", "session_used"):
            self.assertEqual([r[field] for r in rows], [400, 400, 500, 460, 310])
        self.assertEqual([r["held_tokens"] for r in rows], [400, 400, 500, 400, 0])
        self.assertEqual([r["unconfirmed_requests"] for r in rows], [1, 1, 2, 1, 0])
        self.assertEqual(budget["blocked_turn"], "turn_tokens")
        self.assertEqual(budget["blocked_session"], "session_tokens")
        self.assertEqual([r["total_tokens"] for r in budget["request_rows"]], [250, 60])

    def test_same_owner_observation(self) -> None:
        """固定交错，区分已观察到的竞态与并发安全目标。"""
        race = self.report["same_owner_race"]
        self.assertEqual(race["limit"], 100)
        self.assertEqual(race["per_request"], 80)
        self.assertEqual(race["accepted"], 1)
        self.assertEqual(race["session_used"], 80)
        self.assertEqual(race["seen_by_rejected"], 80)
        self.assertEqual(race["rejected_by"], "turn_tokens")
        self.assertFalse(race["over_limit"])

    def test_old_owner_during_takeover(self) -> None:
        """接管事务进行时发起的旧请求必须等待并重读归属。"""
        race = self.report["takeover_race"]
        self.assertEqual(race["old_owner"], "rejected")
        self.assertEqual(race["stale_held_tokens"], 0)
        self.assertEqual(race["new_owner"], "accepted")
        self.assertEqual(race["session_used"], 80)

    def test_different_turns_share_same_session_limit(self) -> None:
        """四轮同时申请，两个恰好填满会话上限，另外两个从新余额判断。"""
        with TemporaryDirectory() as temp:
            stores = [
                SessionStore(Path(temp), session_token_limit=100) for _ in range(4)
            ]
            stores[0].acquire("session", "A")
            barrier = Barrier(4, timeout=30)

            def run(index: int) -> dict[str, Any] | None:
                state = {"turn_id": str(index), "limits": {"tokens": 50}}
                barrier.wait()
                return stores[index].reserve_request(
                    "session", "A", state, str(index), 50
                )

            with ThreadPoolExecutor(max_workers=4) as pool:
                decisions = list(pool.map(run, range(4)))
            self.assertEqual(decisions.count(None), 2)
            for result in decisions:
                if result is not None:
                    self.assertEqual(result["resource"], "session_tokens")
                    self.assertEqual(result["turn_used"], 0)
                    self.assertEqual(result["session_used"], 100)
            summary = SessionStore(Path(temp)).budget("session", {})
            self.assertEqual(summary["held_tokens"], 100)
            self.assertEqual(summary["unconfirmed_requests"], 2)

    def test_prior_budget_and_unknown_usage(self) -> None:
        """检查点已有用量和本轮已结算额度取较大值，再加未确认额度。"""
        with TemporaryDirectory() as temp:
            store = SessionStore(Path(temp))
            store.acquire("s", "A")
            state = {"turn_id": "t", "budget_baseline": 100}
            store.reserve_request("s", "A", state, "one", 90)
            store.settle_request("one", {"total_tokens": 40})
            store.settle_request("one", None)
            store.reserve_request("s", "A", state, "two", 20)
            store.settle_request("two", None)
            self.assertEqual(store.budget("s", state)["turn_used"], 160)
            updated = {**state, "token_usage": {"total_tokens": 180}}
            totals = store.budget("s", updated)
            self.assertEqual(totals["turn_used"], 200)
            self.assertEqual(totals["session_used"], 60)
            self.assertEqual(totals["unconfirmed_requests"], 1)

    def test_report_matches_two_runs(self) -> None:
        """改进生产逻辑后应同时复核、更新对应实测材料。"""
        expected = json.loads(REPORT.read_text(encoding="utf-8"))
        baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
        budget = json.loads(BUDGET_REPORT.read_text(encoding="utf-8"))
        for previous in (baseline, budget):
            for key in ("comparison_base", "budget"):
                self.assertEqual(self.report[key], previous[key])
            for key in ("events", "final_writer", "stale_archive_rows"):
                self.assertEqual(self.report["lease"][key], previous["lease"][key])
            # 旧报告只验证迟到写入，未读取租约截止时间。
            self.assertTrue(previous["lease"]["expired_owner_can_renew"])
        for key in ("baseline_snapshot", "same_owner_race", "takeover_race"):
            self.assertEqual(self.report[key], budget[key])
        self.assertEqual(self.report, expected)
        self.assertEqual(evaluate(), expected)
