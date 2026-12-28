"""本机四组交叉研究的计划、匿名采集、独立评分和只读汇总。"""

from __future__ import annotations

import argparse
import json
import re
import secrets
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path
from statistics import median
from typing import Any, NoReturn

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
ARMS = ("manual", "llm", "rag", "papertrail")
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
STATUSES = ("completed", "timeout", "tool_failed", "withdrawn", "incomplete")
DECISIONS = (
    "correct_change",
    "correct_keep",
    "wrong_change",
    "missed_change",
    "incorrect_revision",
)
PROTOCOL = "researcher-crossover-v1"
Row = dict[str, Any]

SCHEMA = """
CREATE TABLE study(id TEXT PRIMARY KEY, mode TEXT, participants INTEGER, version TEXT);
CREATE TABLE slots(
    slot TEXT PRIMARY KEY, participant INTEGER NOT NULL, period INTEGER NOT NULL,
    arm TEXT NOT NULL, task INTEGER NOT NULL,
    UNIQUE(participant,period), UNIQUE(participant,arm), UNIQUE(participant,task)
);
CREATE TABLE records(
    slot TEXT PRIMARY KEY REFERENCES slots(slot), status TEXT NOT NULL,
    seconds INTEGER, verify_seconds INTEGER, burden INTEGER,
    tool_failures INTEGER NOT NULL, cost_microusd INTEGER, review_code TEXT UNIQUE,
    CHECK((status='completed')=(review_code IS NOT NULL))
);
CREATE TABLE reviews(
    review_code TEXT PRIMARY KEY REFERENCES records(review_code),
    quality INTEGER NOT NULL, errors INTEGER NOT NULL, unsupported INTEGER NOT NULL,
    evidence_hit INTEGER NOT NULL, evidence_total INTEGER NOT NULL,
    review_seconds INTEGER NOT NULL, decision_expected TEXT NOT NULL,
    decision_actual TEXT NOT NULL, decision_correct INTEGER NOT NULL
);
"""


def _integer(value: Any, low: int = 0, high: int = 1_000_000) -> int:
    """只接受有界 JSON 整数，排除布尔值、浮点数及其字符串表示。"""
    if type(value) is not int or not low <= value <= high:
        raise ValueError("整数格式或范围不符合协议")
    return value


def _code(value: Any, size: int = 16) -> str:
    """标识必须是工具生成的定长十六进制串。"""
    if not isinstance(value, str) or not re.fullmatch(rf"[0-9a-f]{{{size}}}", value):
        raise ValueError("编号格式无效")
    return value


def _unique(pairs: list[tuple[str, Any]]) -> Row:
    """拒绝重复键，避免后一个字段覆盖先前的记录。"""
    if len(dict(pairs)) != len(pairs):
        raise ValueError("输入含重复字段")
    return dict(pairs)


def _payload() -> Row:
    """每次从标准输入读取一个有限长度的 JSON 对象。"""
    raw = sys.stdin.buffer.read(4097)
    if len(raw) > 4096:
        raise ValueError("输入过长")
    data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique)
    if not isinstance(data, dict):
        raise ValueError("输入应为一个对象")
    return data


def _location(mode: str, study: str) -> Path:
    """演练和实测使用独立目录，拒绝路径输入与链接重定向。"""
    if mode not in ("demo", "live"):
        raise ValueError("测评模式无效")
    path = ROOT / ".runtime" / "researcher-study" / mode / (_code(study) + ".sqlite3")
    if path.resolve() != path or path.is_symlink():
        raise ValueError("测评库路径无效")
    return path


def _assignment(participant: int, period: int) -> tuple[str, int]:
    """每四人平衡组别、期次和相邻顺序，每四人轮换一套任务次序。"""
    block, row = divmod(participant - 1, 4)
    return ARMS[ORDERS[row][period - 1]], 1 + (period - 1 + block) % 4


def _require_consent(mode: str, confirmed: bool) -> None:
    """命令及本地函数调用都必须显式选择实测并确认授权。"""
    if mode not in ("demo", "live") or confirmed is not (mode == "live"):
        raise ValueError("实测须同时指定两个确认选项")


def plan(
    participants: int, *, mode: str = "demo", consent_confirmed: bool = False
) -> Row:
    """冻结匿名场次表，参与者的实际分派由组织者在库外随机完成。

    Parameters
    ----------
    participants : int
        每四人为一块，最多 10000 人。
    mode : str
        演练或实测模式。
    consent_confirmed : bool
        仅实测模式需要且必须明确确认。
    """
    _require_consent(mode, consent_confirmed)
    if _integer(participants, 4, 10000) % 4:
        raise ValueError("人数须为四的倍数")
    study = secrets.token_hex(8)
    path = _location(mode, study)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=False)
    slots = []
    for participant in range(1, participants + 1):
        for period in range(1, 5):
            arm, task = _assignment(participant, period)
            slots.append(
                dict(
                    slot=secrets.token_hex(8),
                    participant=participant,
                    period=period,
                    arm=arm,
                    task=task,
                )
            )
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("BEGIN IMMEDIATE;\n" + SCHEMA)
        db.execute(
            "INSERT INTO study VALUES(?,?,?,?)", (study, mode, participants, PROTOCOL)
        )
        db.executemany(
            "INSERT INTO slots VALUES(:slot,:participant,:period,:arm,:task)", slots
        )
    return dict(study=study, mode=mode, protocol=PROTOCOL, slots=slots)


def _record(db: sqlite3.Connection, data: Row) -> Row:
    """核对原计划后追加一次观察，只有完成场次获得独立随机评审码。"""
    if set(data) != {
        "slot",
        "arm",
        "task",
        "status",
        "seconds",
        "verify_seconds",
        "burden",
        "tool_failures",
        "cost_microusd",
    }:
        raise ValueError("观察字段不符合协议")
    slot = db.execute(
        "SELECT * FROM slots WHERE slot=?", (_code(data["slot"]),)
    ).fetchone()
    if (
        not slot
        or (data["arm"], _integer(data["task"], 1, 4)) != (slot["arm"], slot["task"])
        or _assignment(slot["participant"], slot["period"])
        != (slot["arm"], slot["task"])
    ):
        raise ValueError("场次、组别或任务与计划不符")
    status = data["status"]
    if status not in STATUSES:
        raise ValueError("观察状态无效")
    done = status == "completed"
    seconds = data["seconds"]
    if done or seconds is not None:
        _integer(seconds, int(done), 86400)
    if done or data["verify_seconds"] is not None:
        if seconds is None:
            raise ValueError("核查用时须包含在总用时内")
        _integer(data["verify_seconds"], 0, seconds)
    if data["burden"] is not None:
        _integer(data["burden"], 1, 7)
    if data["cost_microusd"] is not None:
        _integer(data["cost_microusd"], 0, 10**12)
    _integer(data["tool_failures"], int(status == "tool_failed"))
    code = secrets.token_hex(16) if done else None
    db.execute(
        "INSERT INTO records VALUES(:slot,:status,:seconds,:verify_seconds,"
        ":burden,:tool_failures,:cost_microusd,:review_code)",
        {**data, "review_code": code},
    )
    return {"status": status, "review_code": code}


def _decision(data: Row) -> str:
    """先区分是否应改，再区分实际修改后的结论是否正确。"""
    expected, actual = data["decision_expected"], data["decision_actual"]
    if expected not in ("change", "keep") or actual not in ("change", "keep"):
        raise ValueError("决策字段无效")
    correct = data["decision_correct"]
    if type(correct) is not bool:
        raise ValueError("决策正确性须用布尔值")
    if expected != actual:
        if correct:
            raise ValueError("决策方向与正确性矛盾")
        return "wrong_change" if actual == "change" else "missed_change"
    if actual == "keep":
        if not correct:
            raise ValueError("保持正确的初始判断时结果须为正确")
        return "correct_keep"
    return "correct_change" if correct else "incorrect_revision"


def _review(db: sqlite3.Connection, data: Row) -> Row:
    """按盲评码追加一次独立复核，拒绝错码、重复、额外字段及矛盾计数。"""
    if set(data) != {
        "review_code",
        "quality",
        "errors",
        "unsupported",
        "evidence_hit",
        "evidence_total",
        "review_seconds",
        "decision_expected",
        "decision_actual",
        "decision_correct",
    }:
        raise ValueError("评审字段不符合协议")
    if not db.execute(
        "SELECT 1 FROM records WHERE review_code=? AND status='completed'",
        (_code(data["review_code"], 32),),
    ).fetchone():
        raise ValueError("无对应的已完成场次")
    _integer(data["quality"], 0, 4)
    _integer(data["errors"])
    _integer(data["unsupported"])
    _integer(data["evidence_hit"], 0, _integer(data["evidence_total"], 1))
    _integer(data["review_seconds"], 1, 86400)
    decision = _decision(data)
    db.execute(
        "INSERT INTO reviews VALUES(:review_code,:quality,:errors,:unsupported,"
        ":evidence_hit,:evidence_total,:review_seconds,:decision_expected,"
        ":decision_actual,:decision_correct)",
        data,
    )
    return {"status": "reviewed", "decision": decision}


def _stats(values: list[int]) -> Row:
    """报告各字段的实际分母，空样本不产生数值估计。"""
    return {
        "n": len(values),
        "median": median(values) if values else None,
        "sum": sum(values) if values else None,
    }


def _arm_summary(rows: list[Row]) -> Row:
    """按计划计数，区分未录、未完成、未评分以及未知费用。"""
    attempts = [r for r in rows if r["status"] is not None]
    done = [r for r in attempts if r["status"] == "completed"]
    reviewed = [r for r in done if r["quality"] is not None]
    decisions = Counter(
        _decision({**r, "decision_correct": bool(r["decision_correct"])})
        for r in reviewed
    )
    fields = (
        "seconds",
        "verify_seconds",
        "burden",
        "quality",
        "errors",
        "unsupported",
        "review_seconds",
    )
    metrics = {k: _stats([r[k] for r in done if r[k] is not None]) for k in fields}
    for key in ("seconds", "burden", "cost_microusd", "tool_failures"):
        metrics["all_" + key] = _stats([r[key] for r in attempts if r[key] is not None])
    total = sum(r["evidence_total"] for r in reviewed)
    hit = sum(r["evidence_hit"] for r in reviewed)
    return {
        "planned": len(rows),
        "recorded": len(attempts),
        "missing": len(rows) - len(attempts),
        **{s: sum(r["status"] == s for r in attempts) for s in STATUSES},
        "reviewed": len(reviewed),
        "missing_review": len(done) - len(reviewed),
        "cost_unknown": sum(r["cost_microusd"] is None for r in attempts),
        "metrics": metrics,
        "evidence": {
            "hit": hit,
            "total": total,
            "coverage": hit / total if total else None,
        },
        "decisions": {key: decisions[key] for key in DECISIONS},
    }


def _paired(product: dict[int, Row], reference: dict[int, Row]) -> Row:
    """逐人比较完成场次，每项报告有效配对和缺失人数。"""
    result = {}
    for key in (
        "seconds",
        "verify_seconds",
        "burden",
        "quality",
        "errors",
        "unsupported",
        "review_seconds",
        "decision_correct",
    ):
        differences = []
        for person, left in product.items():
            right = reference[person]
            if left["status"] != "completed" or right["status"] != "completed":
                continue
            if left[key] is not None and right[key] is not None:
                differences.append(left[key] - right[key])
        result[key] = {
            "planned": len(product),
            "n": len(differences),
            "missing": len(product) - len(differences),
            "median_delta": median(differences) if differences else None,
            "higher": sum(d > 0 for d in differences),
            "lower": sum(d < 0 for d in differences),
            "equal": differences.count(0),
        }
    return result


def _summary(db: sqlite3.Connection, participants: int) -> Row:
    """从计划左连接定量记录，输出不含个人、场次或评审码的统计。"""
    groups: dict[str, dict[int, Row]] = {arm: {} for arm in ARMS}
    for item in db.execute(
        "SELECT * FROM slots LEFT JOIN records USING(slot) "
        "LEFT JOIN reviews USING(review_code)"
    ):
        person = _integer(item["participant"], 1, participants)
        period = _integer(item["period"], 1, 4)
        if (item["arm"], item["task"]) != _assignment(person, period):
            raise ValueError("计划受到改动")
        groups[item["arm"]][person] = dict(item)
    if any(len(group) != participants for group in groups.values()):
        raise ValueError("计划不完整")
    return {
        "participants": participants,
        "arms": {
            arm: _arm_summary(list(group.values())) for arm, group in groups.items()
        },
        "papertrail_minus": {
            arm: _paired(groups["papertrail"], groups[arm]) for arm in ARMS[:-1]
        },
    }


def _execute(
    action: str, study: str, mode: str, data: Row, *, consent_confirmed: bool = False
) -> Row:
    """一次事务内校验库身份和记录。汇总只读打开，不新建空库。"""
    _require_consent(mode, consent_confirmed)
    path = _location(mode, study)
    readonly = action == "summary"
    uri = path.as_uri() + ("?mode=ro" if readonly else "?mode=rw")
    with closing(sqlite3.connect(uri, uri=True)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN" if readonly else "BEGIN IMMEDIATE")
        meta = db.execute("SELECT * FROM study").fetchall()
        if len(meta) != 1 or (meta[0]["id"], meta[0]["mode"], meta[0]["version"]) != (
            study,
            mode,
            PROTOCOL,
        ):
            raise ValueError("测评库与协议不匹配")
        if readonly:
            result = _summary(db, _integer(meta[0]["participants"], 4, 10000))
        elif action == "record":
            result = _record(db, data)
        elif action == "review":
            result = _review(db, data)
        else:
            raise ValueError("未知操作")
    return {"mode": mode, "protocol": PROTOCOL, **result}


class _Parser(argparse.ArgumentParser):
    """错误信息不回显命令行中的意外自由文本。"""

    def error(self, message: str) -> NoReturn:
        raise ValueError("命令参数不符合协议")


def main(argv: list[str] | None = None) -> int:
    """执行一条采集命令。默认使用演练模式，禁止跨模式读写。"""
    parser = _Parser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("plan", "record", "review", "summary"):
        command = commands.add_parser(name, allow_abbrev=False)
        command.add_argument("--live", action="store_true", help="本机实测")
        command.add_argument(
            "--consent-confirmed",
            action="store_true",
            help="确认已有本机实测授权及参与者同意",
        )
        if name == "plan":
            command.add_argument("--participants", type=int, default=4)
        else:
            command.add_argument("--study", required=True)
    try:
        args = parser.parse_args(argv)
        mode = "live" if args.live else "demo"
        _require_consent(mode, args.consent_confirmed)
        if args.action == "plan":
            result = plan(
                args.participants, mode=mode, consent_confirmed=args.consent_confirmed
            )
        else:
            data = {} if args.action == "summary" else _payload()
            result = _execute(
                args.action,
                args.study,
                mode,
                data,
                consent_confirmed=args.consent_confirmed,
            )
        print(json.dumps(result, ensure_ascii=True, allow_nan=False))
    except (ValueError, OSError, sqlite3.Error, RecursionError) as exc:
        if isinstance(exc, sqlite3.IntegrityError):
            message = "重复场次、重复评审或完整性冲突，未覆盖原记录"
        elif type(exc) is ValueError:
            message = str(exc)
        else:
            message = "输入格式无效或测评库不可用"
        print(message, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit("请使用项目指定解释器")
    raise SystemExit(main())
