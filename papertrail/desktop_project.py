"""桌面窗口仅按会话绑定读取项目最新版本，按需读取首版摘录。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import sqlite3
from collections.abc import Awaitable, Callable
from contextlib import closing
from pathlib import Path
from typing import Any

from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from papertrail.project_display import blocked_versions
from papertrail.project_learning import learning_page
from papertrail.project_lineage import legacy_guard
from papertrail.project_page import page_locator, project_page
from papertrail.projects import ProjectStore, register_snapshot_access

_PAGE_SIZE = 40


def _restricted(
    db: sqlite3.Connection, path: Path, thread: str, project: str
) -> set[tuple[str, int]]:
    """按当前会话复核版本和来源，旧库仅在本次只读连接内降级。

    Returns
    -------
    set[tuple[str, int]]
        不得显示的条目及版本。普通来源修订引起的待复核不在其中。
    """
    register_snapshot_access(db, path.parent, thread)
    legacy_guard(db)
    names = {
        row[0]
        for row in db.execute(
            "SELECT name FROM sqlite_master UNION SELECT name FROM sqlite_temp_master"
        )
    }
    if "item_snapshots" not in names:
        db.execute(
            "CREATE TEMP VIEW item_snapshots(project_id,item_id,tool_call_id,"
            "source_json) AS SELECT NULL,NULL,NULL,NULL WHERE 0"
        )
    if {"claim_links", "detached_claim_revisions"} <= names:
        if not {"snapshot_access", "blocked_snapshots"} <= names:
            db.execute(
                "CREATE TEMP VIEW blocked_snapshots AS "
                "SELECT project_id,item_id FROM item_snapshots "
                "WHERE tool_call_id<>'manual-excerpt'"
            )
        return blocked_versions(db, project)

    # 旧库无法核实模型输入或完整复制链，保留普通笔记和明确的人工摘录。
    restricted = "SELECT item_id FROM item_snapshots WHERE project_id=:pid"
    if any(
        row[1] == "tool_call_id"
        for row in db.execute("PRAGMA table_info(item_snapshots)")
    ):
        restricted += " AND tool_call_id<>'manual-excerpt'"
    if "claim_links" in names:
        restricted += " UNION SELECT target FROM claim_links WHERE project_id=:pid"
    rows = db.execute(
        f"SELECT id,version FROM item_revisions WHERE project_id=:pid "
        f"AND id IN ({restricted})",
        {"pid": project},
    )
    return {(row[0], row[1]) for row in rows}


def _read_project(
    path: Path, thread: str, page: int, learning: bool = False
) -> dict[str, Any] | None:
    """使用只读事务固定项目归属与分页记录，不初始化缺失的项目库。"""
    if not path.is_file():
        return None
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        project = db.execute(
            "SELECT p.id,p.name FROM projects p JOIN project_threads t "
            "ON p.id=t.project_id WHERE t.thread_id=?",
            (thread,),
        ).fetchone()
        if not project:
            return None
        pid = project["id"]
        if learning:
            register_snapshot_access(db, path.parent, thread)
            legacy_guard(db)
            return {**dict(project), **learning_page(db, pid, thread, page)}
        hidden = _restricted(db, path, thread, pid)
        db.create_function("visible", 2, lambda key, v: (key, v) not in hidden)
        latest = """
               FROM research_items i
               JOIN item_revisions r ON r.id=i.id AND r.project_id=i.project_id
               LEFT JOIN item_snapshots s
                 ON s.item_id=i.id AND s.project_id=i.project_id
               WHERE i.project_id=? AND r.version=(
                   SELECT MAX(v.version) FROM item_revisions v WHERE v.id=i.id
               ) AND visible(i.id,r.version)"""
        total = db.execute("SELECT count(*)" + latest, (pid,)).fetchone()[0]
        rows = db.execute(
            "SELECT i.id,i.kind,r.text,r.version,"
            "s.item_id IS NOT NULL AND visible(i.id,1) AS has_source"
            + latest
            + " ORDER BY r.rowid DESC LIMIT ? OFFSET ?",
            (pid, _PAGE_SIZE, (page - 1) * _PAGE_SIZE),
        )
        items = [{**dict(r), "has_source": bool(r["has_source"])} for r in rows]
        return {
            **dict(project),
            "items": items,
            "total": total,
            "page": page,
            "pages": max(1, (total + _PAGE_SIZE - 1) // _PAGE_SIZE),
        }


def _compare(path: Path, entry: dict[str, Any]) -> dict[str, Any]:
    """按快照内的论文和片段双重定位，只读核对当前索引。"""
    library = path.with_name("library.sqlite3")
    try:
        if not library.is_file():
            return {"state": "本机索引不存在"}
        with closing(
            sqlite3.connect(
                library.resolve().as_uri() + "?mode=ro", uri=True, timeout=1
            )
        ) as db:
            row = db.execute(
                "SELECT page, text FROM passages WHERE paper_id=? AND chunk_id=?",
                (entry["paper_id"], entry["chunk_id"]),
            ).fetchone()
    except (OSError, sqlite3.Error):
        return {"state": "本机索引暂时不可读，请稍后重试"}
    if row is None:
        return {"state": "本机未找到该论文的同编号片段"}
    page, text = row
    if not isinstance(text, str) or not isinstance(page, int):
        return {"state": "本机片段格式异常"}
    if text == entry["text"]:
        return {"state": "索引文字一致", "page": page}
    return {"state": "索引文字已变化", "page": page, "current": text}


def _records(
    path: Path, thread: str, item: str, index: str | None
) -> list[dict[str, Any]]:
    """按会话绑定检查摘录归属，仅返回展示字段并核验文字摘要。"""
    missing = HTTPException(404, "当前会话没有该来源。")
    if not path.is_file() or not re.fullmatch("[a-f0-9]{12}", item):
        raise missing
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        binding = db.execute(
            "SELECT t.project_id,r.version FROM project_threads t "
            "JOIN item_revisions r ON t.project_id=r.project_id "
            "WHERE t.thread_id=? AND r.id=? "
            "ORDER BY r.version DESC LIMIT 1",
            (thread, item),
        ).fetchone()
        if not binding:
            raise missing
        pid, version = binding
        hidden = _restricted(db, path, thread, pid)
        if (item, 1) in hidden or (item, version) in hidden:
            raise missing
        row = db.execute(
            "SELECT source_json FROM item_snapshots WHERE project_id=? AND item_id=?",
            (pid, item),
        ).fetchone()
    if not row:
        raise missing
    records = json.loads(row[0])["evidence"]
    if index is not None:
        if not re.fullmatch(r"0|[1-9][0-9]{0,5}", index) or int(index) >= len(records):
            raise HTTPException(400, "无效的摘录序号。")
        records = [records[int(index)]]
    return records


def _source(
    records: list[dict[str, Any]], compare: str | None, path: Path
) -> list[dict[str, Any]]:
    """按需返回经过校验的摘录，页图单独请求。"""
    excerpts = []
    for entry in records:
        text = entry.get("text")
        locator = entry.get("locator_only")
        verified = isinstance(text, str) and (
            hashlib.sha256(text.encode()).hexdigest() == entry.get("sha256")
        )
        excerpts.append(
            {
                "chunk": str(entry["chunk_id"]),
                "title": str(entry.get("title") or entry.get("paper_id") or "来源"),
                "page": str(entry.get("page") or ""),
                "text": text if verified and not locator else "",
                "status": "仅有图片定位"
                if locator
                else ("快照文字校验通过" if verified else "文字校验未通过，已隐藏"),
            }
        )
        location = page_locator(entry)
        if (
            location
            and (locator or verified)
            and (path.parent / "papers" / f"{entry['paper_id']}.pdf").is_file()
        ):
            excerpts[-1]["preview"] = location
        if locator:
            continue
        if not verified:
            continue
        if entry.get("source_url"):
            excerpts[-1]["status"] += " · 网络来源未在线复查"
        elif not entry.get("paper_id") or not entry.get("chunk_id"):
            excerpts[-1]["status"] += " · 缺少本机定位"
        elif compare is None:
            excerpts[-1]["comparable"] = True
        else:
            excerpts[-1]["comparison"] = _compare(path, entry)
    return excerpts


def project_endpoint(path: Path) -> Callable[[Request], Response]:
    """为本机接口绑定固定数据库路径，客户端不能指定文件或项目。"""

    def endpoint(request: Request) -> Response:
        """在 Starlette 工作线程只读查询，不把项目正文加入会话状态。"""
        thread = request.path_params["session_id"]
        raw_page = request.query_params.get("page", "1")
        if request.headers.get("x-papertrail-client") != "1":
            raise HTTPException(403, "请从本机 PaperTrail 窗口查看研究项目。")
        if not re.fullmatch("[A-Za-z0-9_-]{1,64}", thread) or not re.fullmatch(
            "[1-9][0-9]{0,5}", raw_page
        ):
            raise HTTPException(400, "无效的会话或页码。")
        try:
            item = request.query_params.get("source")
            if item is not None:
                preview = request.query_params.get("preview")
                compare = request.query_params.get("compare")
                if preview is not None:
                    records = _records(path, thread, item, preview)
                    if "preview" not in _source(records, None, path)[0]:
                        raise HTTPException(404, "没有可用的本机 PDF 原页。")
                    return project_page(path, records[0])
                records = _records(path, thread, item, compare)
                return JSONResponse(
                    {"excerpts": _source(records, compare, path)},
                    headers={"Cache-Control": "no-store"},
                )
            project = _read_project(
                path, thread, int(raw_page), request.query_params.get("view") == "learn"
            )
        except (AttributeError, KeyError, TypeError, ValueError):
            raise HTTPException(503, "来源格式异常，无法展示。") from None
        except (OSError, sqlite3.Error):
            raise HTTPException(503, "暂时无法读取项目，请稍后重试。") from None
        return JSONResponse({"project": project}, headers={"Cache-Control": "no-store"})

    return endpoint


def learning_endpoint(path: Path) -> Callable[[Request], Awaitable[Response]]:
    """仅在显式自评时记录当前会话学习状态，不开放条目编辑。"""

    def save(thread: str, body: dict[str, Any]) -> None:
        """在工作线程执行版本和先前状态检查。"""
        if not path.is_file():
            raise HTTPException(404, "当前会话未绑定项目。")
        store = ProjectStore(path)
        current = store.current(thread)
        if not current:
            raise HTTPException(404, "当前会话未绑定项目。")
        store.mark_learning(
            current["id"],
            thread,
            body["id"],
            body["version"],
            body["status"],
            expected=body["expected"],
        )

    async def endpoint(request: Request) -> Response:
        """校验本机请求内容，拒绝指定其他项目和任意字段。"""
        thread = request.path_params["session_id"]
        try:
            body = await request.json()
        except ValueError:
            raise HTTPException(400, "无效的自评请求。") from None
        if (
            not re.fullmatch("[A-Za-z0-9_-]{1,64}", thread)
            or not isinstance(body, dict)
            or set(body) != {"id", "version", "status", "expected"}
            or not isinstance(body["id"], str)
            or not re.fullmatch("[0-9a-f]{12}", body["id"])
            or type(body["version"]) is not int
            or not 1 <= body["version"] <= 999999999
            or body["status"] not in ("待学习", "待复习", "已掌握")
            or body["expected"] not in ("版本更新", "待学习", "待复习", "已掌握")
        ):
            raise HTTPException(400, "无效的自评请求。")
        try:
            await asyncio.to_thread(save, thread, body)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None
        except (sqlite3.Error, OSError):
            raise HTTPException(503, "自评保存失败，请稍后重试。") from None
        return JSONResponse({"saved": True}, headers={"Cache-Control": "no-store"})

    return endpoint
