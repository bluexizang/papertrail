"""用会话范围内的文献索引跟踪研究问题，不派发云端请求。"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import sqlite3
from contextlib import closing
from pathlib import Path

from papertrail.projects import ProjectStore, _clean


def _matches(
    path: Path, allowed: list[str] | None, keyword: str
) -> dict[str, tuple[str, str, int, str]]:
    """仅在允许的论文内顺序匹配，片段编号与阅读命令一致。"""
    pattern = re.compile(re.escape(keyword), re.IGNORECASE)
    matches = {}
    if allowed == []:
        return matches
    where = ""
    if allowed is not None:
        where = "WHERE c.paper_id IN (" + ",".join("?" for _ in allowed) + ")"
    try:
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            rows = db.execute(
                """SELECT c.paper_id,c.chunk_id,c.text,p.title FROM passages c
                   JOIN papers p USING(paper_id) """
                + where
                + " ORDER BY c.paper_id,c.page,c.chunk_id",
                allowed or [],
            )
            previous = None
            number = 0
            for paper, chunk, text, title in rows:
                number = number + 1 if previous == paper else 1
                previous = paper
                if pattern.search(text):
                    key = json.dumps([paper, chunk], ensure_ascii=False)
                    matches[key] = (
                        paper,
                        title,
                        number,
                        hashlib.sha256(text.encode()).hexdigest(),
                    )
    except sqlite3.Error as exc:
        raise ValueError("索引不可读，保留上次扫描进度。") from exc
    return matches


def watch_command(
    store: ProjectStore,
    project: str,
    thread: str,
    args: list[str],
    allowed: list[str] | None,
) -> str:
    """维护项目级问题与关键词，按会话独立保存上次可见命中的摘要。

    Parameters
    ----------
    store : ProjectStore
        当前项目数据库。
    project, thread : str
        已绑定的项目与会话编号。
    args : list[str]
        项目子命令与参数。
    allowed : list[str] or None
        此次可见的论文编号，None 表示不限定。
    """
    action = args[0]
    if action == "watches" and len(args) == 1:
        with store._transaction() as db:
            store._check_binding(db, project, thread)
            entries = db.execute(
                "SELECT item_id,version,field,keyword FROM question_watches "
                "WHERE project_id=? ORDER BY rowid",
                (project,),
            )
            return (
                "\n".join(
                    f"{item} v{version} · {field} · {keyword}"
                    for item, version, field, keyword in entries
                )
                or "当前项目没有追踪问题。"
            )
    if len(args) < 2 or action not in {"watch", "scan", "unwatch"}:
        raise ValueError("请指定问题条目 ID。")
    item = args[1]
    with store._transaction(write=action != "scan") as db:
        store._check_binding(db, project, thread)
        question = store._latest(db, project, item)
        if question["kind"] != "question":
            raise ValueError("只能追踪问题类型的条目。")
        rule = db.execute(
            "SELECT * FROM question_watches WHERE item_id=?", (item,)
        ).fetchone()
        if action == "watch" and len(args) >= 4:
            field = _clean(args[2], "栏目", 60)
            keyword = _clean(" ".join(args[3:]), "关键词", 200)
            if rule and (rule["field"], rule["keyword"], rule["version"]) != (
                field,
                keyword,
                question["version"],
            ):
                db.execute("DELETE FROM question_watches WHERE item_id=?", (item,))
            db.execute(
                "INSERT INTO question_watches VALUES (?,?,?,?,?) "
                "ON CONFLICT(item_id) DO NOTHING",
                (project, item, question["version"], field, keyword),
            )
            return f"已绑定关键词，输入 /project scan {item} 在本机检查。"
        if action == "unwatch" and len(args) == 2:
            db.execute("DELETE FROM question_watches WHERE item_id=?", (item,))
            return "已停止追踪，问题正文和已收录的发现保留。"
        if action != "scan" or args[2:] not in ([], ["all"]):
            raise ValueError(
                "用法：watch 问题ID 栏目 关键词 | scan 问题ID [all] | unwatch 问题ID"
            )
        if not rule or rule["version"] != question["version"]:
            raise ValueError("未设置追踪或问题已修订，请重新使用 /project watch。")
        old = db.execute(
            "SELECT fingerprints FROM watch_scans WHERE item_id=? AND thread_id=?",
            (item, thread),
        ).fetchone()
        baseline = old[0] if old else None
    matches = _matches(
        store.path.with_name("library.sqlite3"), allowed, rule["keyword"]
    )
    prior = json.loads(baseline or "{}")
    current = {key: values[-1] for key, values in matches.items()}
    lines = []
    for key, (paper, title, number, digest) in matches.items():
        status = (
            "新增" if key not in prior else "变化" if prior[key] != digest else "已有"
        )
        if status == "已有" and len(args) == 2:
            continue
        lines.append(f"{status} · {title} · 片段 {number}")
        lines.append(shlex.join(["/project", "read", paper, str(number)]))
        lines.append(
            shlex.join(
                [
                    "/project",
                    "find",
                    "--at",
                    str(number),
                    paper,
                    rule["field"],
                    rule["keyword"],
                ]
            )
        )
    with store._transaction(write=True) as db:
        store._check_binding(db, project, thread)
        active = db.execute(
            "SELECT * FROM question_watches WHERE item_id=?", (item,)
        ).fetchone()
        latest = db.execute(
            "SELECT fingerprints FROM watch_scans WHERE item_id=? AND thread_id=?",
            (item, thread),
        ).fetchone()
        if (
            active != rule
            or store._latest(db, project, item)["version"] != rule["version"]
            or (latest[0] if latest else None) != baseline
        ):
            raise ValueError("追踪设置或进度已变化，请重新扫描。")
        db.execute(
            "INSERT INTO watch_scans VALUES (?,?,?) ON CONFLICT(item_id,thread_id) "
            "DO UPDATE SET fingerprints=excluded.fingerprints",
            (item, thread, json.dumps(current, ensure_ascii=False)),
        )
    if prior.keys() - current.keys():
        lines.append("部分旧匹配已不再可见或不再命中。")
    return "\n".join(lines) or "没有新增或变化的匹配。"
