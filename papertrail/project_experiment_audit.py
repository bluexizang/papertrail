"""仅在本机登记实验日志中的指定行，按冻结字段复核并停用变化版本。"""

from __future__ import annotations

import json
import os
import re
import shlex
import sqlite3
import stat
from dataclasses import asdict
from pathlib import Path
from typing import Any

from papertrail.experiment_log import _CONTROL, _MAX_BYTES, Run, parse_log
from papertrail.finding_review import _hash
from papertrail.project_source_audit import _affected
from papertrail.projects import ProjectStore

_HELP = (
    '用法：/project record-run "日志路径" 物理行号 [数据版本]\n'
    '/project audit-run "日志路径" · /project show-run 手记ID'
)
_UNAVAILABLE = "无法核查，请指定可读的本地普通日志，禁止链接，未停用任何记录。"
_SELECT = """
    SELECT s.*, r.version AS latest, t.item_id IS NOT NULL AS retired,
           x.item_id IS NOT NULL AS invalid
    FROM experiment_snapshots s
    JOIN item_revisions r ON r.id=s.item_id AND r.project_id=s.project_id
    LEFT JOIN retired_notes t ON t.item_id=r.id AND t.version=r.version
    LEFT JOIN source_invalidations x ON x.item_id=r.id
    WHERE s.project_id=?
      AND r.version=(SELECT max(version) FROM item_revisions WHERE id=r.id)
"""
Row = dict[str, Any]


def _location(name: str) -> tuple[Path, str]:
    """只做词法检查，不在项目授权前探测路径或解析链接。"""
    path = Path(name)
    if (
        path.anchor.startswith(("\\\\", "//"))
        or (path.anchor and not path.is_absolute())
        or path.suffix.lower() not in {".csv", ".jsonl"}
        or ".." in path.parts
        or any(
            ":" in part or part.endswith((" ", ".")) or Path(part).is_reserved()
            for part in path.parts
            if part != path.anchor
        )
    ):
        raise ValueError(_UNAVAILABLE)
    path = path.absolute()
    return path, _hash(os.path.normcase(str(path)))


def _read(path: Path) -> tuple[dict[int, Row], str]:
    """先拒绝各层链接和重解析点，再确认打开的文件身份及读取前后状态。"""
    try:
        if os.name == "nt":
            from ctypes import windll

            # Windows 映射网络盘也可能表现为普通盘符。
            if windll.kernel32.GetDriveTypeW(path.anchor) not in {2, 3, 5, 6}:
                raise ValueError
        for component in (*reversed(path.parents), path):
            info = component.lstat()
            if stat.S_ISLNK(info.st_mode) or (
                getattr(info, "st_file_attributes", 0)
                & stat.FILE_ATTRIBUTE_REPARSE_POINT
            ):
                raise ValueError
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= _MAX_BYTES:
            raise ValueError
        with path.open("rb") as stream:
            if not os.path.samestat(info, os.fstat(stream.fileno())):
                raise ValueError
            raw = stream.read(_MAX_BYTES + 1)
            after = os.fstat(stream.fileno())
            if info.st_mtime_ns != after.st_mtime_ns or len(raw) != info.st_size:
                raise ValueError
    except (ValueError, OSError):
        raise ValueError(_UNAVAILABLE) from None
    runs, digest = parse_log(raw, path.suffix.lower(), include_version=True)
    return {run.line: _fields(run) for run in runs}, digest


def _fields(run: Run) -> Row:
    """行号单独保存，数值使用无损十进制，忽略尾零等格式变化。"""
    fields = asdict(run)
    del fields["line"]
    text = format(run.value, "f") if run.value else "0"
    fields["value"] = text.rstrip("0").rstrip(".") if "." in text else text
    return fields


def _snapshot(row: sqlite3.Row) -> Row:
    """校验数据库中的冻结信息及其与登记位置的绑定。"""
    try:
        data = json.loads(row["source_json"])
        if data.pop("checksum") == _hash(
            [row["path_hash"], row["line"], data]
        ) and data["row_sha256"] == _hash(data["fields"]):
            return data
    except (ValueError, TypeError, AttributeError, KeyError, RecursionError):
        pass
    raise ValueError("实验快照已损坏，未停用任何记录。")


def _describe(data: Row, line: int) -> str:
    """只显示登记字段；版本补录与日志自带版本分别注明来源。"""
    run = data["fields"]
    version = run["dataset_version"] or data["manual_version"] or "未知"
    if data["manual_version"]:
        version += "（人工补录）"
    return (
        f"第 {line} 行 · {run['method']} · {run['dataset']} 版本 {version} "
        f"· 划分 {run['split']} · 种子 {run['seed']} · {run['epochs']} 轮 "
        f"· {run['metric']} {run['value']}\n"
        f"提交 {run['commit'] or '未知'} · 配置摘要 {run['config_hash'] or '未知'}\n"
        f"日志 SHA256 {data['log_sha256']}\n登记字段 SHA256 {data['row_sha256']}"
    )


def _record(
    store: ProjectStore,
    db: sqlite3.Connection,
    project: str,
    thread: str,
    path_hash: str,
    line: int,
    data: Row,
    token: str | None,
    command: str,
) -> str:
    """同一日志位置按冻结字段及人工版本去重，允许该行后续记录不同实验。"""
    previous = []
    rows = db.execute(
        _SELECT + " AND s.path_hash=? AND s.line=? ORDER BY s.item_id",
        (project, path_hash, line),
    )
    for row in rows:
        old = _snapshot(row)
        if (
            not row["retired"]
            and not row["invalid"]
            and old["fields"] == data["fields"]
            and old["manual_version"] == data["manual_version"]
        ):
            return f"已登记相同实验，请查看 /project show-run {row['item_id']}"
        previous.append((row["item_id"], row["latest"], row["retired"], row["invalid"]))
    data["checksum"] = _hash([path_hash, line, data])
    expected = _hash(["record-run", project, thread, data, previous])[:16]
    summary = _describe(data, line)
    if token is None:
        return (
            f"拟登记本机实验手记，未核实代码和配置是否实际使用。\n{summary}\n"
            f"/project record-run-save {expected} {command}"
        )
    if token != expected:
        raise ValueError("日志、登记状态、会话或确认码变化，请重新预览。")
    item = store._insert_item(db, project, "experiment", summary, thread)
    db.execute(
        """INSERT INTO experiment_snapshots
           (project_id,item_id,version,path_hash,line,source_json)
           VALUES (?,?,1,?,?,?)""",
        (project, item["id"], path_hash, line, json.dumps(data, ensure_ascii=False)),
    )
    return f"已登记实验手记 {item['id']} v1，查看 /project show-run {item['id']}"


def _audit(
    db: sqlite3.Connection,
    project: str,
    thread: str,
    path: Path,
    path_hash: str,
    token: str | None,
    command: str,
) -> str:
    """只核查当前项目显式登记的日志；缺行或原记录移位时保留手记。"""
    rows = db.execute(
        _SELECT + " AND s.path_hash=? AND x.item_id IS NULL ORDER BY s.line,s.item_id",
        (project, path_hash),
    ).fetchall()
    if not rows:
        raise ValueError("当前项目没有登记该日志，未读取文件。")
    runs, digest = _read(path)
    changes = []
    lines = []
    identities: set[str] | None = None
    for row in rows:
        key, line, latest = row["item_id"], row["line"], row["latest"]
        old = _snapshot(row)
        prefix = f"{key} v{latest} · 登记 v{row['version']} 第 {line} 行"
        if line not in runs:
            lines.append(f"{prefix} · 行缺失，无法核查，保留")
            continue
        if runs[line] == old["fields"]:
            lines.append(f"{prefix} · 登记字段一致")
            continue
        if identities is None:
            identities = {_hash(fields) for fields in runs.values()}
        if old["row_sha256"] in identities:
            lines.append(f"{prefix} · 其他行存在相同实验，疑似移位，保留")
            continue
        changed = [k for k, v in runs[line].items() if v != old["fields"][k]]
        downstream = _affected(db, project, key)
        changes.append((key, latest, row["retired"], old, changed, downstream))
        lines.append(f"{prefix} · 变化字段 {', '.join(changed)}")
        if downstream:
            lines.append("影响判断：" + "、".join(f"{k} v{v}" for k, v in downstream))
    expected = _hash(["audit-run", project, thread, path_hash, digest, changes])[:16]
    if token is not None:
        if not changes or expected != token:
            raise ValueError("日志、版本、关联判断或确认码变化，请重新核查。")
        for key, version, retired, _, changed, _ in changes:
            if not retired:
                db.execute(
                    "INSERT INTO retired_notes"
                    "(item_id,version,project_id,thread_id,reason) "
                    "VALUES (?,?,?,?,?)",
                    (
                        key,
                        version,
                        project,
                        thread,
                        f"实验日志变化 {changed} · {digest}",
                    ),
                )
            db.execute(
                "INSERT INTO source_invalidations(project_id,item_id,version) "
                "VALUES (?,?,?)",
                (project, key, version),
            )
    state = "已停用" if token is not None else "拟停用"
    lines.append(
        f"核查 {len(rows)} 条，{state} {len(changes)} 条。保留冻结记录和修订历史。"
    )
    if changes and token is None:
        lines.append(f"/project audit-run-save {expected} {command}")
    return "\n".join(lines)


def experiment_audit_command(
    store: ProjectStore, thread: str, action: str, rest: str
) -> str:
    """登记、查看或核查会话绑定项目的单个日志。

    Parameters
    ----------
    store, thread
        本机项目库及当前会话。原始路径仅在命令执行时使用，不从存档读路径。
    action, rest
        终端本机命令及参数，写操作必须携带预览确认码。

    Returns
    -------
    str
        只供用户在本机查看的回执，不写入模型消息。
    """
    save = action.endswith("-save")
    operation = action.removesuffix("-save")
    if _CONTROL.search(rest) or operation not in {
        "record-run",
        "show-run",
        "audit-run",
    }:
        raise ValueError(_HELP)
    token = None
    if save:
        token, _, rest = rest.partition(" ")
        if not re.fullmatch("[0-9a-f]{16}", token):
            raise ValueError(_HELP)
    args = [
        arg[1:-1] if arg.startswith(("'", '"')) else arg
        for arg in shlex.split(rest, posix=False)
    ]
    with store._transaction(write=save) as db:
        binding = db.execute(
            "SELECT project_id FROM project_threads WHERE thread_id=?", (thread,)
        ).fetchone()
        if not binding:
            raise ValueError("请先绑定研究项目。")
        project = binding[0]
        if operation == "show-run":
            if save or len(args) != 1:
                raise ValueError(_HELP)
            row = db.execute(
                _SELECT + " AND s.item_id=?", (project, args[0])
            ).fetchone()
            if not row:
                raise ValueError("当前项目没有此实验快照。")
            status = "已停用" if row["invalid"] or row["retired"] else "未停用"
            return (
                f"实验快照 {args[0]} v{row['version']} · "
                f"当前手记 v{row['latest']} {status}\n"
                + _describe(_snapshot(row), row["line"])
            )
        if not args:
            raise ValueError(_HELP)
        path, path_hash = _location(args[0])
        if operation == "audit-run":
            if len(args) != 1:
                raise ValueError(_HELP)
            return _audit(db, project, thread, path, path_hash, token, rest)
        if len(args) not in {2, 3} or not re.fullmatch("[1-9][0-9]{0,4}", args[1]):
            raise ValueError(_HELP)
        line = int(args[1])
        manual = args[2].strip() if len(args) == 3 else ""
        if len(args) == 3 and not 1 <= len(manual) <= 256:
            raise ValueError(_HELP)
        runs, digest = _read(path)
        if line not in runs:
            raise ValueError("指定行不是实验记录。")
        fields = runs[line]
        if manual and fields["dataset_version"]:
            raise ValueError("日志已提供 dataset_version，不能人工覆盖。")
        data = {
            "fields": fields,
            "manual_version": manual,
            "row_sha256": _hash(fields),
            "log_sha256": digest,
        }
        return _record(store, db, project, thread, path_hash, line, data, token, rest)
