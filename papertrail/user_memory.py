"""单个本地工作区的用户资料。保存、预览、授权和撤销相互独立。"""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from papertrail.storage import open_sqlite

_FIELDS = ("方向", "水平", "偏好")
_VISIBILITY = (
    "撤回、替换授权或更改资料后，模型将看不到带有失效授权标记的整轮对话及关联笔记，"
    "即使回答没有引用资料。重新授权不会恢复旧轮次。本机历史仍可查看。"
)
_HELP = (
    "/memory set 方向|水平|偏好 内容（仅本地）\n"
    "/memory revise 字段 版本 新内容  ·  /memory forget 字段 版本\n"
    "/memory use 偏好 水平 预览所选字段  ·  /memory confirm 确认替换本会话授权\n"
    "/memory off 撤销本会话授权  ·  /memory 查看本地资料与当前授权"
)
_SCHEMA = """
CREATE TABLE IF NOT EXISTS profile(
    version INTEGER PRIMARY KEY AUTOINCREMENT, field TEXT UNIQUE, value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS consent(
    thread TEXT PRIMARY KEY, token TEXT NOT NULL, versions TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class ProfilePreview:
    """同一会话的待确认字段、版本、正文及授权状态。"""

    thread: str
    token: str
    entries: tuple[tuple[str, int, str], ...]


def _consent(db: sqlite3.Connection, thread: str) -> tuple[str, list[int]]:
    """按会话读取当前允许的版本集合。"""
    row = db.execute(
        "SELECT token, versions FROM consent WHERE thread=?", (thread,)
    ).fetchone()
    if not row:
        return "", []
    versions = json.loads(row[1])
    if not isinstance(versions, list) or any(type(v) is not int for v in versions):
        raise ValueError("用户资料授权损坏，请检查本地数据库。")
    return row[0], versions


def authorized_profile(data_dir: Path, thread: str) -> dict[str, str]:
    """只读取本会话明示授权且未变更的值，不创建空库。

    Parameters
    ----------
    data_dir : Path
        单用户本地工作区目录。
    thread : str
        目标会话。

    Returns
    -------
    dict
        可加入本次请求的字段。未授权、已更正或库不可读时不提供对应资料。
    """
    return profile_snapshot(data_dir, thread)[0]


def profile_snapshot(data_dir: Path, thread: str) -> tuple[dict[str, str], list[str]]:
    """在同一只读事务中读取授权资料及来源标识。

    Returns
    -------
    tuple[dict, list]
        本会话当前有效字段与授权批次摘要、字段版本组成的标识。
        同一版本再次授权也会生成新的批次。
    """
    path = data_dir / "user_memory.sqlite3"
    try:
        if not path.is_file():
            return {}, []
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=1)
        ) as db:
            db.execute("BEGIN")
            token, versions = _consent(db, thread)
            if not isinstance(token, str) or not token or not versions:
                return {}, []
            grant = hashlib.sha256(token.encode()).hexdigest()[:32]
            fields = {}
            sources = []
            for field, value, version in db.execute(
                "SELECT field,value,version FROM profile"
            ):
                if version in versions and field in _FIELDS:
                    fields[field] = value
                    sources.append(f"{grant}@{version}")
            return fields, sorted(sources)
    except (sqlite3.Error, ValueError, OSError, RecursionError):
        return {}, []


def memory_command(
    data_dir: Path, thread: str, argument: str, pending: ProfilePreview | None = None
) -> tuple[str, ProfilePreview | None]:
    """执行本地资料命令，不触发模型请求。

    Parameters
    ----------
    data_dir : Path
        本地工作区目录。
    thread : str
        当前会话标识。
    argument : str
        去掉 /memory 前缀后的指令。
    pending : ProfilePreview, optional
        仅紧邻上一条预览时传入，授权前必须复查。

    Returns
    -------
    tuple
        本地提示及下一条命令可以确认的预览。
    """
    try:
        with closing(open_sqlite(data_dir / "user_memory.sqlite3")) as db, db:
            db.executescript(_SCHEMA)
            db.execute("BEGIN IMMEDIATE")
            return _execute(db, thread, argument, pending)
    except sqlite3.Error as exc:
        raise ValueError("用户资料库暂不可用，请检查占用与文件权限。") from exc


def _execute(
    db: sqlite3.Connection, thread: str, argument: str, pending: ProfilePreview | None
) -> tuple[str, ProfilePreview | None]:
    """在同一写事务内复核版本和授权，避免并发覆盖。"""
    args = argument.split()
    token, versions = _consent(db, thread)
    entries = {
        field: (field, version, value)
        for field, version, value in db.execute(
            "SELECT field,version,value FROM profile"
        )
    }
    if not args or args == ["show"]:
        lines = [
            f"{key} v{version} · "
            f"{'本会话已授权' if version in versions else '未授权'} · {value}"
            for key, version, value in entries.values()
        ]
        return "\n".join([*(lines or ["本地暂无用户资料。"]), _HELP]), None
    if args[0] == "use":
        keys = args[1:]
        if not keys or len(keys) != len(set(keys)) or not set(keys) <= entries.keys():
            raise ValueError("请只选择已保存的字段，每项一次。用 /memory 查看。")
        preview = ProfilePreview(thread, token, tuple(entries[k] for k in keys))
        lines = [f"{k} v{v} · {text}" for k, v, text in preview.entries]
        return (
            "\n".join(lines)
            + f"\n确认后替换会话 {thread} 的授权。该会话后续模型请求（含恢复）"
            "会发送所选资料，可能留在本机追踪和模型回复中。"
            f"\n{_VISIBILITY}"
            "\n下一行输入 /memory confirm 确认，其他输入取消。新会话需另行授权。",
            preview,
        )
    if args in (["off"], ["confirm"]):
        allowed = []
        if args == ["confirm"]:
            if (
                not pending
                or pending.thread != thread
                or pending.token != token
                or any(entries.get(item[0]) != item for item in pending.entries)
            ):
                raise ValueError("预览无效或资料、授权已变动。请重新 /memory use。")
            allowed = [item[1] for item in pending.entries]
        db.execute(
            "INSERT OR REPLACE INTO consent(thread,token,versions) VALUES(?,?,?)",
            (thread, secrets.token_hex(12), json.dumps(allowed)),
        )
        if not allowed:
            return (
                "本会话已停止附加用户资料。既有请求、回复和追踪仍保留。\n"
                + _VISIBILITY,
                None,
            )
        return "本会话已授权所选版本。用 /memory off 停止附加。", None
    if len(args) < 3 or args[1] not in _FIELDS:
        raise ValueError(_HELP)
    command, field = args[:2]
    if command == "set":
        if field in entries:
            raise ValueError("已有记录，请使用 /memory revise 并指定版本。")
        value = argument.split(maxsplit=2)[2]
    elif (command == "revise" and len(args) >= 4) or (
        command == "forget" and len(args) == 3
    ):
        if field not in entries or str(entries[field][1]) != args[2].removeprefix("v"):
            raise ValueError("请用 /memory 核对当前版本后重试。")
        db.execute("DELETE FROM profile WHERE field=?", (field,))
        if command == "forget":
            return (
                f"已移除本机{field}字段，各会话停止附加。既有请求、回复和追踪仍保留。\n{_VISIBILITY}",
                None,
            )
        value = argument.split(maxsplit=3)[3]
    else:
        raise ValueError(_HELP)
    if len(value) > 400 or not value.isprintable():
        raise ValueError("请使用不超过 400 字符的单行可打印正文。")
    version = db.execute(
        "INSERT INTO profile(field,value) VALUES(?,?)", (field, value)
    ).lastrowid
    message = f"已在本地保存{field} v{version}。所有会话均须另行授权此版本。"
    return message + ("\n" + _VISIBILITY if command == "revise" else ""), None
