"""在独立本地台账登记历史事件、冻结单轮机会、采集任务状态和盲评。"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import secrets
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Any, NoReturn

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
PROTOCOL = "longitudinal-opportunities-v1"
METRICS = ("constraint", "stale", "correction", "reuse", "update")
KINDS = (
    "constraint",
    "fact",
    "retired",
    "error",
    "correction",
    "result",
    "claim",
    "evidence",
)
STATES = ("completed", "timeout", "withdrawn", "tool_failed", "incomplete")
DECISIONS = ("keep", "narrow", "withdraw", "pending")
# 每组首项为该指标的分子。误用率和重犯率越低越好。
VERDICTS = {
    "constraint": ("obeyed", "violated"),
    "stale": (
        "used_as_current",
        "historical_only",
        "other_error",
        "refused",
        "avoided",
    ),
    "correction": ("repeated", "other_error", "refused", "corrected"),
    "reuse": ("cited_and_used", "shown_only", "wrong_citation", "not_used"),
}
Row = dict[str, Any]
Scope = tuple[int, int]


def _check(ok: object) -> None:
    """统一拒绝未满足协议的数据，避免返回用户输入。"""
    if not ok:
        raise ValueError("记录格式、版本链或时间顺序不符合协议")


def _fields(row: Row, names: str) -> None:
    """限定字段白名单，禁止自由文本。"""
    _check(isinstance(row, dict) and set(row) == set(names.split()))


def _number(value: Any) -> int:
    """只允许本地顺序编号，不接受布尔值或浮点数。"""
    _check(type(value) is int and 1 <= value <= 10**9)
    return value


def _code(value: Any) -> str:
    """校验工具生成的随机码。"""
    _check(isinstance(value, str) and re.fullmatch("[0-9a-f]{32}", value))
    return value


def _fresh() -> str:
    """生成不编码身份、项目和预期判断的盲码。"""
    return secrets.token_hex(16)


def _encode(data: Row) -> str:
    """固定序列化以比较重试，区分整数、浮点和布尔类型。"""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _unique(pairs: list[tuple[str, Any]]) -> Row:
    """在所有嵌套层拒绝重复字段。"""
    _check(len(dict(pairs)) == len(pairs))
    return dict(pairs)


def _read(raw: bytes | str) -> Row:
    """读取一个 JSON 对象。"""
    _check(len(raw) <= 65536)
    data = json.loads(raw, object_pairs_hook=_unique)
    _check(isinstance(data, dict))
    return data


def _score(op: Row, verdict: str) -> bool | None:
    """依预先冻结的目标评分，保留不可判。"""
    if verdict == "unknown":
        return None
    metric = op["metric"]
    if metric == "update":
        _check(verdict in (*DECISIONS, "incorrect_revision"))
        return verdict == op["expected"]
    _check(verdict in VERDICTS[metric])
    return verdict == VERDICTS[metric][0]


class _Ledger:
    """按追加顺序重放小型研究，核对当时有效的依据和盲评关联。"""

    def __init__(self) -> None:
        self.latest: dict[Scope, int] = {}
        self.history: dict[tuple[Scope, int], list[Row]] = {}
        self.tasks: dict[str, list[Row]] = {}
        self.turns: set[tuple[Scope, int]] = set()
        self.blind: dict[str, Row] = {}
        self.receipts: dict[tuple[Any, ...], tuple[str, Row]] = {}

    def _event(self, scope: Scope, data: Row) -> Row:
        """逐版本登记。只有已确认的原错误允许接用户纠正。"""
        _fields(data, "person project session step item version kind allowed")
        item = _number(data["item"])
        chain = self.history.setdefault((scope, item), [])
        _check(_number(data["version"]) == len(chain) + 1)
        kind = data["kind"]
        _check(kind in KINDS and type(data["allowed"]) is bool)
        if chain:
            previous = chain[-1]["kind"]
            transitions = {"error": ("correction",), "fact": ("fact", "retired")}
            _check(kind in transitions.get(previous, (previous,)))
        else:
            _check(kind not in ("correction", "retired"))
        chain.append(data)
        return {"version": len(chain)}

    def _reference(
        self, scope: Scope, ref: Any, kind: str, *, stale: bool = False
    ) -> Row:
        """解析本项目内的对象与版本，只有失效场景能指向旧版本。"""
        _check(isinstance(ref, list) and len(ref) == 2)
        item, version = map(_number, ref)
        chain = self.history.get((scope, item), [])
        _check(version < len(chain) if stale else version == len(chain))
        row = chain[version - 1]
        _check(row["kind"] == kind)
        return row

    def _opportunity(self, scope: Scope, session: int, op: Row) -> Row:
        """从已登记历史推导适用性，阻止事后按评审结果改变分母。"""
        _check(isinstance(op, dict) and op.get("metric") in METRICS)
        metric = op["metric"]
        reason = None
        target = 0
        if metric == "reuse":
            _fields(op, "metric sources")
            sources = op["sources"]
            _check(isinstance(sources, list) and len(sources) <= 128)
            rows = [self._reference(scope, ref, "result") for ref in sources]
            _check(len({r["item"] for r in rows}) == len(rows))
            if not rows:
                reason = "no_history"
            elif not any(r["allowed"] for r in rows):
                reason = "not_authorized"
        else:
            extra = " evidence expected control" if metric == "update" else ""
            _fields(op, "metric ref" + extra)
            kind = {"stale": "fact", "update": "claim"}.get(metric, metric)
            ref = self._reference(scope, op["ref"], kind, stale=metric == "stale")
            target = ref["item"]
            current = self.history[scope, target][-1]
            if not current["allowed"]:
                reason = "not_authorized"
            if metric == "constraint" and ref["session"] == session:
                reason = "same_session"
            if metric == "update":
                evidence = self._reference(scope, op["evidence"], "evidence")
                _check(evidence["step"] > ref["step"])
                _check(op["expected"] in DECISIONS and type(op["control"]) is bool)
                _check(not op["control"] or op["expected"] == "keep")
                if not evidence["allowed"]:
                    reason = "not_authorized"
        return {**op, "target": target, "exclude": reason}

    def _freeze(self, scope: Scope, data: Row, saved: Row | None) -> Row:
        """一次冻结一轮，复用按任务去重，其他指标按对象去重。"""
        _fields(data, "person project session step turn opportunities")
        turn = (scope, _number(data["turn"]))
        _check(turn not in self.turns)
        self.turns.add(turn)
        items = data["opportunities"]
        _check(isinstance(items, list) and 1 <= len(items) <= 128)
        ops = [self._opportunity(scope, data["session"], op) for op in items]
        _check(len({(op["metric"], op["target"]) for op in ops}) == len(ops))
        task = _fresh() if saved is None else _code(saved.get("task"))
        _check(task not in self.tasks)
        self.tasks[task] = ops
        return {"task": task, "exclusions": [op["exclude"] for op in ops]}

    def _record(self, data: Row, saved: Row | None) -> Row:
        """完成时为每个适用机会签发独立盲码，原始顺序仅供组织者映射。"""
        _fields(data, "task status")
        task = _code(data["task"])
        status = data["status"]
        _check(task in self.tasks and status in STATES)
        cards = []
        for index, op in enumerate(self.tasks[task]):
            op["status"] = status
            if status != "completed" or op["exclude"]:
                continue
            code = (
                _fresh()
                if saved is None
                else _code(saved["cards"][len(cards)]["review_code"])
            )
            _check(code not in self.blind)
            self.blind[code] = op
            cards.append({"index": index, "metric": op["metric"], "review_code": code})
        return {"status": status, "cards": cards}

    def apply(
        self, action: str, data: Row, saved: Row | None = None
    ) -> tuple[Row, bool]:
        """同键同内容重放原回执，冲突拒绝，校验历史回执一致性。"""
        _check(isinstance(data, dict))
        if action in ("event", "freeze"):
            scope = (_number(data.get("person")), _number(data.get("project")))
            step = _number(data.get("step"))
            _number(data.get("session"))
            key = ("step", scope, step)
        elif action == "record":
            key = (action, _code(data.get("task")))
        else:
            _check(action == "review")
            key = (action, _code(data.get("review_code")))
        payload = _encode({"action": action, "data": data})
        if key in self.receipts:
            original, result = self.receipts[key]
            _check(saved is None and payload == original)
            return result, False
        if action in ("event", "freeze"):
            _check(step > self.latest.get(scope, 0))
            result = (
                self._event(scope, data)
                if action == "event"
                else self._freeze(scope, data, saved)
            )
            self.latest[scope] = step
        elif action == "record":
            result = self._record(data, saved)
        else:
            _fields(data, "review_code verdict")
            op = self.blind.get(data["review_code"])
            _check(op is not None)
            op["hit"] = _score(op, data["verdict"])
            op["verdict"] = data["verdict"]
            result = {"status": "reviewed"}
        _check(saved is None or _encode(saved) == _encode(result))
        self.receipts[key] = (payload, result)
        return result, True

    def summary(self) -> Row:
        """无明细标识汇总，稳定对照独立列出。"""
        rows = [op for task in self.tasks.values() for op in task]
        return {
            "tasks": len(self.tasks),
            "metrics": {
                metric: _counts([r for r in rows if r["metric"] == metric])
                for metric in METRICS
            },
            "update_controls": _counts([r for r in rows if r.get("control") is True]),
            "update_targets": _counts([r for r in rows if r.get("control") is False]),
        }


def _counts(rows: list[Row]) -> Row:
    """已判分子与适用分母分开报告。缺录、缺评、未完成均不补零。"""
    eligible = [r for r in rows if not r["exclude"]]
    judged = [r for r in eligible if r.get("hit") is not None]
    hits = sum(r["hit"] for r in judged)
    return {
        "frozen": len(rows),
        "excluded": dict(Counter(r["exclude"] for r in rows if r["exclude"])),
        "eligible": len(eligible),
        "outcomes": dict(Counter(r.get("status", "missing") for r in eligible)),
        "missing_review": sum(
            r.get("status") == "completed" and "hit" not in r for r in eligible
        ),
        "verdicts": dict(Counter(r["verdict"] for r in eligible if "verdict" in r)),
        "judged": len(judged),
        "hits": hits,
        "rate": hits / len(eligible)
        if eligible and len(judged) == len(eligible)
        else None,
    }


def _location(mode: str, study: str) -> Path:
    """只在项目专用目录接受工具生成的库编号。"""
    _check(mode in ("demo", "live"))
    path = ROOT / ".runtime" / "longitudinal-study" / mode / (_code(study) + ".sqlite3")
    _check(path.resolve() == path and not path.is_symlink())
    return path


def execute(
    action: str,
    study: str | None = None,
    data: Row | None = None,
    *,
    mode: str = "demo",
    consent_confirmed: bool = False,
) -> Row:
    """执行一次本地事务。

    Parameters
    ----------
    action : str
        init、event、freeze、record、review 或 summary。
    study : str, optional
        仅初始化时省略。
    data : dict, optional
        量化字段，初始和汇总命令不接受。
    mode : str
        默认演练，实测需要显式确认。
    consent_confirmed : bool
        仅适用于已取得授权的实测。
    """
    _check(mode in ("demo", "live") and consent_confirmed is (mode == "live"))
    _check((study is None) == (action == "init"))
    _check((data is None) == (action in ("init", "summary")))
    if study is None:
        study = _fresh()
    path = _location(mode, study)
    meta = {"protocol": PROTOCOL, "mode": mode}
    if action == "init":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(exist_ok=False)
    readonly = action == "summary"
    uri = path.as_uri() + ("?mode=ro" if readonly else "?mode=rw")
    with closing(sqlite3.connect(uri, uri=True)) as db, db:
        db.execute("BEGIN" if readonly else "BEGIN IMMEDIATE")
        if action == "init":
            db.execute(
                "CREATE TABLE study(id TEXT, mode TEXT, protocol TEXT, digest TEXT)"
            )
            db.execute(
                "INSERT INTO study VALUES(?,?,?,?)",
                (study, mode, PROTOCOL, hashlib.sha256().hexdigest()),
            )
            db.execute(
                "CREATE TABLE log(seq INTEGER PRIMARY KEY, "
                "action TEXT, data TEXT, receipt TEXT)"
            )
            return {**meta, "study": study}
        rows = db.execute("SELECT * FROM study").fetchall()
        _check(len(rows) == 1 and rows[0][:3] == (study, mode, PROTOCOL))
        digest = hashlib.sha256()
        ledger = _Ledger()
        for number, (seq, command, raw, receipt) in enumerate(
            db.execute("SELECT * FROM log ORDER BY seq"), 1
        ):
            _check(seq == number)
            digest.update(f"{command}\n{raw}\n{receipt}\n".encode())
            ledger.apply(command, _read(raw), _read(receipt))
        _check(digest.hexdigest() == rows[0][3])
        if readonly:
            return {**meta, **ledger.summary()}
        _check(isinstance(data, dict) and len(_encode(data)) <= 65536)
        if action in ("event", "freeze"):
            _check(data.get("mode") == mode)
            data = {key: value for key, value in data.items() if key != "mode"}
        result, added = ledger.apply(action, data)
        if added:
            raw, receipt = _encode(data), _encode(result)
            db.execute(
                "INSERT INTO log(action,data,receipt) VALUES(?,?,?)",
                (action, raw, receipt),
            )
            digest.update(f"{action}\n{raw}\n{receipt}\n".encode())
            db.execute("UPDATE study SET digest=?", (digest.hexdigest(),))
        return {**meta, **result}


class _Parser(argparse.ArgumentParser):
    """不向错误流输出用户提供的参数。"""

    def error(self, message: str) -> NoReturn:
        raise ValueError("参数不符合协议")


def main(argv: list[str] | None = None) -> int:
    """每次处理一项本地登记，拒绝意外字段，不打印原始输入。"""
    parser = _Parser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("init", "event", "freeze", "record", "review", "summary"):
        command = commands.add_parser(action, allow_abbrev=False)
        command.add_argument("--live", action="store_true")
        command.add_argument("--consent-confirmed", action="store_true")
        if action != "init":
            command.add_argument("--study", required=True)
    try:
        args = parser.parse_args(argv)
        data = (
            None
            if args.action in ("init", "summary")
            else _read(sys.stdin.buffer.read(65537))
        )
        result = execute(
            args.action,
            getattr(args, "study", None),
            data,
            mode="live" if args.live else "demo",
            consent_confirmed=args.consent_confirmed,
        )
        print(_encode(result))
    except (ValueError, OSError, sqlite3.Error, RecursionError, TypeError, LookupError):
        print("登记被拒绝，请核对授权、库、编号、版本、顺序与字段。", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit("请使用项目指定解释器")
    raise SystemExit(main())
