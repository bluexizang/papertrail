"""按当前授权核查已登记的本机文本依据，确认后停用对应版本。"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import ExitStack, closing
from typing import Any

from papertrail.finding_review import _hash
from papertrail.project_display import blocked_versions
from papertrail.project_grants import hold_grants, sensitive_inputs
from papertrail.projects import ProjectStore, register_snapshot_access

_HELP = "用法：/project audit-source 来源ID|all"
_UNAVAILABLE = "本地文献索引暂不可核查，未停用任何来源。"
AUDIT_PREFIX = "索引核对停用："


def _inspect(
    library: sqlite3.Connection,
    snapshot: dict[str, Any],
    allowed: set[str] | None,
) -> tuple[list[str], str] | None:
    """先查整份来源的授权，再按论文与片段联合定位，保留核对时的索引摘要。"""
    local = [item for item in snapshot["evidence"] if not item.get("source_url")]
    if allowed is not None and any(item["paper_id"] not in allowed for item in local):
        return None
    records = [item for item in local if not item.get("locator_only")]
    if not records:
        return None
    states = []
    issues = []
    for item in records:
        key = (item["paper_id"], item["chunk_id"])
        if (
            not all(isinstance(value, str) and value.strip() for value in key)
            or not isinstance(item.get("text"), str)
            or hashlib.sha256(item["text"].encode()).hexdigest() != item.get("sha256")
        ):
            raise ValueError("冻结片段不完整或摘要不符，未停用任何来源。")
        rows = library.execute(
            "SELECT text FROM passages WHERE paper_id=? AND chunk_id=? LIMIT 2", key
        ).fetchall()
        if len(rows) > 1 or (rows and not isinstance(rows[0][0], str)):
            raise ValueError(_UNAVAILABLE)
        digest = hashlib.sha256(rows[0][0].encode()).hexdigest() if rows else None
        states.append((key, digest))
        if digest != item["sha256"]:
            issues.append(f"{key[1]} {'正文变化' if rows else '片段缺失'}")
    return issues, _hash(states)


def _affected(
    db: sqlite3.Connection, project: str, source: str
) -> list[tuple[str, int]]:
    """在同一项目事务中固定所有受影响的判断及版本，供确认前比对。"""
    rows = db.execute(
        """WITH RECURSIVE affected(id, version) AS (
            SELECT target, target_v FROM current_claim_links
                WHERE project_id=? AND source=?
            UNION
            SELECT l.target, l.target_v FROM current_claim_links l
                JOIN affected a ON a.id=l.source WHERE l.project_id=?
        ) SELECT id,version FROM affected ORDER BY id""",
        (project, source, project),
    )
    return [(row[0], row[1]) for row in rows]


def source_audit_command(
    store: ProjectStore,
    thread: str,
    action: str,
    rest: str,
    allowed: list[str] | None,
) -> str:
    """预览或确认本机索引变化对已登记判断的影响。

    Parameters
    ----------
    store, thread
        项目存储与当前会话，仅核查已绑定的项目。
    action, rest
        audit-source 后跟来源编号或 all，audit-source-save 另需前置确认码。
    allowed
        论文授权范围，None 表示未限定，空列表禁止本地读取。

    Returns
    -------
    str
        可复制的确认命令或实际停用回执。原始快照、正文和人工意见保持不变。
    """
    save = action == "audit-source-save"
    args = rest.split()
    if action not in {"audit-source", "audit-source-save"}:
        raise ValueError(_HELP)
    if len(args) != (2 if save else 1):
        raise ValueError(_HELP)
    selection = args[-1]
    if selection != "all" and not re.fullmatch("[0-9a-f]{12}", selection):
        raise ValueError(_HELP)
    scope = set(allowed) if allowed is not None else None
    if scope is not None and not scope:
        raise ValueError("当前范围没有获准核查的本地论文。")
    with ExitStack() as guards, store._transaction(write=save) as db:
        binding = db.execute(
            "SELECT project_id FROM project_threads WHERE thread_id=?", (thread,)
        ).fetchone()
        if not binding:
            raise ValueError("请先绑定研究项目。")
        project = binding[0]
        register_snapshot_access(db, store.path.parent, thread)
        blocked = blocked_versions(db, project)
        rows = db.execute(
            """SELECT s.item_id,s.source_json,r.version
               FROM item_snapshots s JOIN item_revisions r
                 ON s.project_id=r.project_id AND s.item_id=r.id
               WHERE s.project_id=? AND (?='all' OR s.item_id=?)
               AND r.version=(SELECT max(version) FROM item_revisions WHERE id=r.id)
               AND EXISTS(SELECT 1 FROM current_claim_links c WHERE c.project_id=?
                          AND c.source=r.id AND c.source_v=r.version AND c.copied=0)
               AND NOT EXISTS(SELECT 1 FROM retired_notes n
                              WHERE n.item_id=r.id AND n.version=r.version)
               AND NOT EXISTS(SELECT 1 FROM source_invalidations x WHERE x.item_id=r.id)
               ORDER BY r.id""",
            (project, selection, selection, project),
        )
        path = store.path.with_name("library.sqlite3")
        if not path.is_file():
            raise ValueError(_UNAVAILABLE)
        changes = []
        checked: list[tuple[str, int]] = []
        visible: set[tuple[str, int]] = set()
        try:
            uri = path.resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, timeout=1)) as library:
                library.execute("BEGIN")
                for key, raw, version in rows:
                    if (key, 1) in blocked or (key, version) in blocked:
                        continue
                    result = _inspect(library, json.loads(raw), scope)
                    if result is None:
                        continue
                    checked.append((key, version))
                    issues, digest = result
                    if issues:
                        downstream = _affected(db, project, key)
                        visible.update(
                            (item, current)
                            for item, current in downstream
                            if (item, 1) not in blocked
                            and (item, current) not in blocked
                        )
                        changes.append(
                            (key, version, issues, digest, _hash(raw), downstream)
                        )
        except (
            sqlite3.Error,
            OSError,
            KeyError,
            TypeError,
            AttributeError,
            json.JSONDecodeError,
        ) as error:
            raise ValueError(_UNAVAILABLE) from error
        if not checked:
            raise ValueError("当前范围未找到可核查且已登记的本地文本来源。")
        if save and not changes:
            raise ValueError("当前没有需停用的来源，请重新核查。")
        permissions = sorted(scope) if scope is not None else None
        # 完整影响链用于判断预览是否过期，展示范围变化也必须重新确认。
        token = _hash(
            [thread, project, permissions, selection, checked, changes, sorted(visible)]
        )[:16]
        if save and args[0] != token:
            raise ValueError("索引、关联判断、授权或确认码已变化，请重新核查。")
        # 索引读取和摘要计算结束后再争用资料锁。只审查本次实际展示的依赖。
        required = visible.union(checked)
        required.update({(key, 1) for key, _ in required})
        if sensitive_inputs(db, required):
            if save:
                guards.enter_context(hold_grants(store.path.parent))
            register_snapshot_access(db, store.path.parent, thread)
            if required & blocked_versions(db, project):
                raise ValueError("资料授权已变化，请重新核查。")
        if not changes:
            return f"已核查 {len(checked)} 项本地文本来源，索引正文一致。"
        state = "已停用" if save else "拟停用"
        lines = [f"本地文本核查 {len(checked)} 项，{state} {len(changes)} 项来源。"]
        for key, version, issues, digest, _, downstream in changes:
            reason = AUDIT_PREFIX + "、".join(issues)
            lines.append(f"{key} v{version} · {reason}")
            affected = [f"{i} v{v}" for i, v in downstream if (i, v) in visible]
            if len(affected) < len(downstream):
                affected.append("受限判断已隐藏，来源停用后仍需复核")
            lines.append("影响判断：" + "、".join(affected))
            if save:
                db.execute(
                    "INSERT INTO retired_notes"
                    "(item_id, version, project_id, thread_id, reason) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (key, version, project, thread, reason[:400] + " · " + digest),
                )
                db.execute(
                    "INSERT INTO source_invalidations(project_id, item_id, version) "
                    "VALUES (?, ?, ?)",
                    (project, key, version),
                )
        lines.append(
            "仅针对本机文本，不代表论文撤回。保留快照与历史。"
            "停用后请重新收录新来源，移除旧关联并逐层核对 /project pending。"
        )
        if not save:
            lines.append(f"/project audit-source-save {token} {selection}")
        return "\n".join(lines)
