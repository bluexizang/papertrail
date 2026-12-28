"""用确定的线程交错验证实际会话租约、事务回滚及预算持久化。"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
COMPARISON_BASE = "ccbcfe968352649fad1adc94803205aed45b6f55"
BASELINE = ROOT / "docs" / "求职学习" / "后端并发实验.json"
BUDGET_REPORT = BASELINE.with_name("预算修复复测.json")
REPORT = BASELINE.with_name("派发租约复测.json")
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
if __name__ == "__main__":
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit(f"请使用 {PYTHON}")
    sys.path.insert(0, str(ROOT))

from papertrail.sessions import SessionStore  # noqa: E402


@dataclass
class _Clock:
    """只替换 sessions 模块对 time 的引用，不干预线程超时或 SQLite。"""

    second: int = 0

    def time(self) -> float:
        """返回固定起点加实验中主动推进的秒数。"""
        return 1_700_000_000.0 + self.second


def _require(condition: bool, reason: str) -> None:
    """优化模式下也要让验证失败显式中止报告生成。"""
    if not condition:
        raise AssertionError(reason)


def _lease(root: Path, clock: _Clock) -> dict[str, Any]:
    """A 持有租约，B 尝试接管。用事件保证 A 的迟到写发生在接管之后。"""
    first, second = SessionStore(root), SessionStore(root)
    ready, resumed = Event(), Event()
    events: list[dict[str, Any]] = []

    def record(actor: str, action: str, result: str) -> None:
        events.append(
            dict(second=clock.second, actor=actor, action=action, result=result)
        )

    def writer_a() -> None:
        _require(first.acquire("shared", "A") is None, "测试库应为空")
        first.save("shared", "A", {"writer": "A"})
        record("A", "acquire_and_save", "accepted")
        ready.set()
        if not resumed.wait(timeout=30):
            raise TimeoutError("未收到接管完成信号")
        stale = {
            "writer": "stale-A",
            "messages": [{"type": "human", "data": {"id": "late", "content": "迟到"}}],
        }
        try:
            first.save("shared", "A", stale, release=True)
        except RuntimeError as error:
            _require("执行权已失效" in str(error), "未按预期拒绝迟到写")
            record("A", "late_save", "rejected")
        else:
            raise AssertionError("迟到写覆盖了新执行者")

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(writer_a)
        try:
            if not ready.wait(timeout=30):
                pending.result(timeout=1)
                raise TimeoutError("未收到 A 的持有信号")
            clock.second = 299
            try:
                second.acquire("shared", "B")
            except ValueError as error:
                _require("正在执行" in str(error), "拒绝原因有误")
                record("B", "acquire_shared", "busy")
            else:
                raise AssertionError("租约到期前被接管")
            second.acquire("other", "B")
            second.save("other", "B", {"writer": "other-B"}, release=True)
            _require(first.get("other") == {"writer": "other-B"}, "不同会话写入失败")
            record("B", "save_other", "accepted")
            clock.second = 300
            previous = second.acquire("shared", "B")
            _require(previous == {"writer": "A"}, "接管丢失旧状态")
            second.save("shared", "B", {"writer": "B"})
            record("B", "take_over_and_save", "accepted")
        finally:
            resumed.set()
        pending.result(timeout=30)

    reopened = SessionStore(root)
    final = reopened.get("shared")
    _require(final == {"writer": "B"}, "最终状态被覆盖")
    with closing(reopened.connect()) as db:
        count = db.execute(
            "SELECT count(*) FROM context_messages WHERE session_id=? AND message_id=?",
            ("shared", "late"),
        ).fetchone()[0]
    _require(count == 0, "迟到写没有回滚消息归档")
    expiry = _expired_receipt(root, clock)
    return {
        "events": events,
        "final_writer": final["writer"],
        "stale_archive_rows": count,
        "expired_owner_can_renew": expiry["after_receipt"]["lease_until"]
        > expiry["now"],
        "expired_receipt": expiry,
    }


def _expired_receipt(root: Path, clock: _Clock) -> dict[str, Any]:
    """分别观测迟到回执能否落库、旧执行者能否继续派发、新执行者能否接管。

    Returns
    -------
    dict
        独立会话的原始截止时间、预留行数和执行权变化，时间取模拟时钟。
    """
    old, new = SessionStore(root), SessionStore(root)
    key = "unclaimed"

    def snapshot() -> dict[str, Any]:
        """通过新数据库连接读取持久化执行者和截止时间。"""
        with closing(new.connect()) as db:
            return dict(
                db.execute(
                    "SELECT owner,lease_until FROM sessions WHERE id=?", (key,)
                ).fetchone()
            )

    old.acquire(key, "A")
    start = clock.time()
    initial = snapshot()
    clock.second += 301
    receipt = {"turn_id": "late-turn", "tool_calls": 1}
    old.save(key, "A", receipt)
    after = snapshot()
    _require(new.get(key) == receipt, "过期回执丢失")
    _require(initial == after and after["lease_until"] <= clock.time(), "过期续租")
    try:
        old.reserve_request(key, "A", receipt, "expired-request", 80)
    except RuntimeError as error:
        _require("执行权已失效" in str(error), "超期预留拒绝原因有误")
    else:
        raise AssertionError("已过期的执行者仍可预留")

    checks: list[str] = []
    proposed = {**receipt, "tool_calls": 2}
    try:
        old.save(key, "A", proposed, dispatch_check=lambda: checks.append("A"))
    except RuntimeError as error:
        _require("执行权已失效" in str(error), "超期派发拒绝原因有误")
    else:
        raise AssertionError("已过期的执行者仍可提交派发")
    with closing(new.connect()) as db:
        count = db.execute(
            "SELECT count(*) FROM model_requests WHERE session_id=?", (key,)
        ).fetchone()[0]
    _require(count == 0 and not checks, "失效请求留下了预留或进入授权回调")
    inherited = new.acquire(key, "B")
    _require(inherited == receipt, "接管时回执丢失或计数被旧执行者增加")
    takeover = snapshot()
    new.save(key, "B", proposed, dispatch_check=lambda: checks.append("B"))
    _require(checks == ["B"] and old.get(key) == proposed, "新执行者不能正常派发")
    return {
        "start": start,
        "now": clock.time(),
        "initial": initial,
        "after_receipt": after,
        "old_reservation_rows": count,
        "old_dispatch": "rejected",
        "takeover": takeover,
        "inherited_tool_calls": inherited["tool_calls"],
        "dispatch_checks": checks,
        "final_tool_calls": old.get(key)["tool_calls"],
    }


def _budget(root: Path) -> dict[str, Any]:
    """模拟有预留、缺失 usage、已结算和迟到结算，逐步重开数据库。"""
    store = SessionStore(root, session_token_limit=600)
    state = {"turn_id": "first", "limits": {"tokens": 500}}
    store.acquire("budget", "A")
    store.save("budget", "A", state)
    snapshots = []

    def snapshot(stage: str) -> None:
        new = SessionStore(root)
        persisted = new.get("budget")
        if persisted is None:
            raise AssertionError("重开后会话丢失")
        values = new.budget("budget", persisted)
        with closing(new.connect()) as db:
            status = db.execute(
                "SELECT status FROM model_requests WHERE id='r1'"
            ).fetchone()[0]
        keys = ("turn_used", "session_used", "held_tokens", "unconfirmed_requests")
        snapshots.append(
            {"stage": stage, "r1_status": status, **{k: values[k] for k in keys}}
        )

    _require(store.reserve_request("budget", "A", state, "r1", 400) is None, "预留失败")
    snapshot("reserved")
    store.settle_request("r1", None)
    snapshot("unknown")
    turn = store.reserve_request("budget", "A", state, "blocked1", 101)
    _require(turn is not None and turn["resource"] == "turn_tokens", "未阻断轮次超额")
    _require(store.reserve_request("budget", "A", state, "r2", 100) is None, "等额被拒")
    snapshot("at_turn_limit")
    store.settle_request("r2", dict(input_tokens=40, output_tokens=20, total_tokens=60))
    snapshot("second_settled")
    next_turn = {**state, "turn_id": "second"}
    session = store.reserve_request("budget", "A", next_turn, "blocked2", 141)
    _require(
        session is not None and session["resource"] == "session_tokens",
        "未阻断会话超额",
    )
    store.settle_request(
        "r1", dict(input_tokens=200, output_tokens=50, total_tokens=250)
    )
    snapshot("late_usage")
    with closing(store.connect()) as db:
        rows = [
            dict(row)
            for row in db.execute(
                "SELECT id, reserved, status, total_tokens FROM model_requests "
                "WHERE session_id='budget' ORDER BY id"
            )
        ]
    _require([r["id"] for r in rows] == ["r1", "r2"], "被拒绝的请求写入预算表")
    return {
        "snapshots": snapshots,
        "blocked_turn": turn["resource"],
        "blocked_session": session["resource"],
        "request_rows": rows,
    }


def _race(root: Path) -> dict[str, Any]:
    """两线程同时尝试预留。写锁内不设置双人屏障，以免等待另一个事务。"""
    gate = Barrier(2, timeout=30)
    stores = [SessionStore(root, session_token_limit=100) for _ in range(2)]
    stores[0].acquire("race", "owner")
    state = {"turn_id": "race-turn", "limits": {"tokens": 100}}

    def reserve(index: int) -> dict[str, Any] | None:
        store = stores[index]
        gate.wait()
        return store.reserve_request("race", "owner", state, f"parallel-{index}", 80)

    with ThreadPoolExecutor(max_workers=2) as pool:
        decisions = list(pool.map(reserve, range(2)))
    accepted = decisions.count(None)
    _require(accepted == 1, "两个预留应当恰好成功一个")
    rejection = next(result for result in decisions if result is not None)
    result = SessionStore(root).budget("race", state)
    _require(result["session_used"] == 80 * accepted, "账本与成功预留次数不一致")
    return {
        "limit": result["session_limit"],
        "per_request": 80,
        "accepted": accepted,
        "rejected_by": rejection["resource"],
        "seen_by_rejected": rejection["session_used"],
        "session_used": result["session_used"],
        "over_limit": result["session_used"] > result["session_limit"],
    }


def _takeover(root: Path, clock: _Clock) -> dict[str, Any]:
    """B 已修改 owner 尚未提交时，让 A 开始预留，验证等待后重读归属。"""
    old, new = SessionStore(root), SessionStore(root)
    old.acquire("transfer", "A")
    clock.second += 300
    staged, attempting = Event(), Event()
    ensure_meta = new._ensure_meta
    connect = old.connect

    def before_commit(db: sqlite3.Connection, identifier: str) -> None:
        ensure_meta(db, identifier)
        staged.set()
        if not attempting.wait(timeout=30):
            raise TimeoutError("A 没有尝试取得写事务")

    def traced_connection() -> sqlite3.Connection:
        db = connect()

        def trace(statement: str) -> None:
            if statement == "BEGIN IMMEDIATE":
                attempting.set()

        db.set_trace_callback(trace)
        return db

    state = {"turn_id": "transfer-turn"}
    with (
        patch.object(new, "_ensure_meta", before_commit),
        patch.object(old, "connect", traced_connection),
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        takeover = pool.submit(new.acquire, "transfer", "B")
        if not staged.wait(timeout=30):
            raise TimeoutError("B 未进入接管事务")
        try:
            old.reserve_request("transfer", "A", state, "late-request", 80)
        except RuntimeError as error:
            _require("执行权已失效" in str(error), "预留失败原因有误")
        else:
            raise AssertionError("旧执行者在接管后仍可预留")
        takeover.result(timeout=30)
    after = new.budget("transfer", state)
    _require(after["unconfirmed_requests"] == 0, "旧执行者留下了无效预留")
    _require(
        new.reserve_request("transfer", "B", state, "new-request", 80) is None,
        "新执行者无法正常预留",
    )
    return {
        "old_owner": "rejected",
        "stale_held_tokens": after["held_tokens"],
        "new_owner": "accepted",
        "session_used": SessionStore(root).budget("transfer", state)["session_used"],
    }


def evaluate() -> dict[str, Any]:
    """生成确定的本机实验结果，所有会话和请求仅位于临时目录。

    Returns
    -------
    dict
        交错执行、过期回执、预算快照与并发预留的实测结果，不包含机器路径。
    """
    clock = _Clock()
    with TemporaryDirectory() as temp, patch("papertrail.sessions.time", clock):
        root = Path(temp)
        return {
            "comparison_base": COMPARISON_BASE,
            "baseline_snapshot": "9b8007542bad6cf0d988e01d894bde0bbee527f8",
            "lease": _lease(root, clock),
            "budget": _budget(root),
            "same_owner_race": _race(root),
            "takeover_race": _takeover(root, clock),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="更新派发租约复测.json")
    args = parser.parse_args()
    report = json.dumps(evaluate(), ensure_ascii=False, indent=2)
    if args.write:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(report + "\n", encoding="utf-8", newline="\n")
    print(report)
