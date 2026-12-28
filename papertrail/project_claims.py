"""项目内可追溯的人工判断与采纳输入版本。"""

from __future__ import annotations

import re
import sqlite3
from contextlib import ExitStack
from typing import Any

from papertrail.project_display import blocked_versions, hide_entry, other_session_items
from papertrail.project_explain import detached_hint, explain, session_restrictions
from papertrail.projects import CAPTURE_REASON, ProjectStore

_USAGE = (
    "/project link 判断ID 当前版本 支持|反驳|限定|移除 来源ID 来源版本 理由\n"
    "/project basis 判断ID [版本] · /project impact 来源ID · /project pending\n"
    "/project explain 条目ID"
)


def _version(value: str) -> int:
    """接受终端显示的版本形式，禁止负数和异常大整型。"""
    if not re.fullmatch(r"v?[1-9][0-9]{0,8}", value):
        raise ValueError(_USAGE)
    return int(value.removeprefix("v"))


def _retired(db: sqlite3.Connection, item: str, version: int) -> bool:
    """检查当前修订是否已被停用。"""
    return (
        db.execute(
            "SELECT 1 FROM retired_notes WHERE item_id=? AND version=?", (item, version)
        ).fetchone()
        is not None
    )


def review_entries(
    store: ProjectStore, project: str, thread: str, item: str | None = None
) -> list[dict[str, Any]]:
    """同一项目读事务内取得本机展示的正文、停用状态与依据入口。

    Parameters
    ----------
    store, project, thread
        项目存储、项目编号和当前会话，读取前再次核对绑定。
    item
        省略时按最近修订顺序列出最新版，指定时按版本升序列出单条历史。

    Returns
    -------
    list of dict
        只有当前版使用待复核状态。停用原因按修订版本读取，不传入模型。
    """
    selection = (
        "AND r.version=latest.version ORDER BY r.rowid DESC"
        if item is None
        else "AND r.id=? ORDER BY r.version"
    )
    with store._transaction() as db:
        store._check_binding(db, project, thread)
        restricted = session_restrictions(db, store.path.parent, project, thread)
        blocked = blocked_versions(db, project)
        rows = db.execute(
            """SELECT i.id,i.kind,r.text,r.version,r.thread_id,r.created_at,
                      r.version=latest.version AS current_version,
                      t.reason AS retired_reason, p.id IS NOT NULL AS pending,
                      EXISTS(SELECT 1 FROM claim_links l
                             WHERE l.target=r.id AND l.target_v=r.version) AS has_basis
               FROM research_items i JOIN item_revisions r USING(project_id,id)
               JOIN item_revisions latest ON latest.id=i.id AND latest.version=(
                   SELECT max(version) FROM item_revisions WHERE id=i.id)
               LEFT JOIN retired_notes t ON t.item_id=i.id AND t.version=r.version
               LEFT JOIN pending_claims p ON p.id=i.id AND p.project_id=i.project_id
                    AND r.version=latest.version
               WHERE i.project_id=? """
            + selection,
            (project,) if item is None else (project, item),
        )
        entries = [dict(row) for row in rows]
    if item is not None and not entries:
        raise ValueError("当前项目中没有该条目。")
    for row in entries:
        labels = []
        if row["retired_reason"] is not None:
            labels.append("[已停用]")
        if row["pending"]:
            labels.append("[待复核]")
        original_only = row["id"] in restricted
        if original_only or (row["id"], row["version"]) in blocked:
            labels.append(hide_entry(row, original_only=original_only))
        row["labels"] = " ".join(labels)
    return entries


def _change(
    db: sqlite3.Connection,
    project: str,
    thread: str,
    fields: list[str],
    store: ProjectStore,
    guards: ExitStack,
) -> str:
    """追加一个判断版本，保留没有变更的其他依据与旧版。"""
    if len(fields) != 6:
        raise ValueError(_USAGE)
    target, version, relation, source, pinned, reason = fields
    if {target, source} & other_session_items(db, project, thread):
        raise ValueError("资料授权仅限原会话，不能更改该关系。")
    if (
        relation not in {"支持", "反驳", "限定", "移除"}
        or not 1 <= len(reason.strip()) <= 500
    ):
        raise ValueError(_USAGE)
    record = ProjectStore._latest(db, project, target)
    upstream = ProjectStore._latest(db, project, source)
    current = _version(version)
    before = _version(pinned)
    if record["version"] != current:
        raise ValueError("判断版本冲突，请重新查看。")
    if record["kind"] not in {"failure", "decision", "hypothesis", "finding"}:
        raise ValueError("仅为失败、决策、假设或发现登记依据。")
    if _retired(db, target, current):
        raise ValueError("判断已停用，请先修订正文。")
    if source == target:
        raise ValueError("判断不能依赖自身。")
    store._guard_inputs(guards, db, thread, [(target, current), (source, before)])
    existing = db.execute(
        "SELECT * FROM current_claim_links WHERE target=? AND source=?",
        (target, source),
    ).fetchone()
    if existing and existing["reason"] == CAPTURE_REASON:
        raise ValueError("首版输入关系不可替换或移除。请重新提问并收录新结果。")
    if reason.strip() == CAPTURE_REASON:
        raise ValueError("请填写人工登记理由。")
    if relation == "移除":
        if not existing or existing["source_v"] != before:
            raise ValueError("请按 /project basis 显示的原绑定版本移除。")
    else:
        ProjectStore._check_snapshot(db, source)
        if upstream["version"] != before or _retired(db, source, before):
            raise ValueError("来源已修订或停用，请重新核对。")
        if db.execute("SELECT 1 FROM pending_claims WHERE id=?", (source,)).fetchone():
            raise ValueError("来源本身待复核，请先处理其上游依据。")
        if db.execute(
            """WITH RECURSIVE parents(id) AS (
               SELECT ? UNION SELECT l.source FROM current_claim_links l
               JOIN parents p ON l.target=p.id
            ) SELECT 1 FROM parents WHERE id=?""",
            (source, target),
        ).fetchone():
            raise ValueError("该关联会形成循环依赖。")
        if (
            existing
            and not existing["problem"]
            and existing["relation"] == relation
            and existing["reason"] == reason
        ):
            raise ValueError("已有完全相同的关联。")
    seq = db.execute(
        "SELECT coalesce(max(seq),0) FROM finding_reviews WHERE item_id=?", (source,)
    ).fetchone()[0]
    ProjectStore._append(db, project, target, current + 1, record["text"], thread)
    db.execute(
        """INSERT OR REPLACE INTO claim_links
           (project_id,target,target_v,source,source_v,relation,reason,review_seq)
           VALUES (?,?,?,?,?,?,?,?)""",
        (project, target, current + 1, source, before, relation, reason.strip(), seq),
    )
    restricted = session_restrictions(db, store.path.parent, project, thread)
    return (
        f"已记录人工关系，判断 {target} v{current + 1}，正文未改。\n"
        + _basis(db, project, target, current + 1, True, restricted)
        + f"\n用 /project impact {target} 检查后续决策。"
    )


def _basis(
    db: sqlite3.Connection,
    project: str,
    target: str,
    version: int,
    latest: bool,
    restricted: set[str],
) -> str:
    """逐条显示固定版本，不以新版替换原判断中的材料。"""
    if target in restricted:
        return (
            f"{target} v{version} · 依赖的资料授权仅限原会话。"
            f"用 /project explain {target} 逐级核对。"
        )
    hidden = blocked_versions(db, project)
    if (target, version) in hidden:
        hint = detached_hint(db, target, version) if latest else ""
        return (
            f"{target} v{version} · 依据待复核或授权受限，未展开正文和理由。\n"
            f"{hint}用 /project explain {target} 逐级核对。"
        )
    rows = db.execute(
        """SELECT l.*,r.text,c.problem,p.id AS pending,t.item_id AS retired,
                  (SELECT max(version) FROM item_revisions WHERE id=l.source) AS newest
           FROM claim_links l
           JOIN item_revisions r ON r.id=l.source AND r.version=l.source_v
           LEFT JOIN current_claim_links c ON c.target=l.target
                AND c.target_v=l.target_v AND c.source=l.source
           LEFT JOIN pending_claims p ON p.id=l.source
           LEFT JOIN retired_notes t ON t.item_id=l.source AND t.version=l.source_v
           WHERE l.project_id=? AND l.target=? AND l.target_v=?
           ORDER BY l.rowid""",
        (project, target, version),
    )
    lines = [f"{target} v{version} · 依据与输入版本，未自动判断证据效力"]
    blocked = db.execute(
        "SELECT reason FROM blocked_snapshots WHERE item_id=?", (target,)
    ).fetchone()
    if blocked:
        lines.append(f"{blocked[0]}，仅保留历史，请重新提问并收录。")
    if not latest:
        lines.append("历史版本，仅展示当时的登记。")
    elif hint := detached_hint(db, target, version):
        lines.append(hint)
    if _retired(db, target, version):
        lines.append("本版本已停用。")
    for row in rows:
        if row["source"] in restricted:
            lines.append(
                f"{row['source']} v{row['source_v']} · 资料授权仅限原会话。"
                f"用 /project explain {row['source']} 核对。"
            )
            continue
        if (row["source"], row["source_v"]) in hidden:
            lines.append(f"{row['source']} v{row['source_v']} · 依据待复核或授权受限。")
            continue
        status = row["problem"] or ("上游待复核" if row["pending"] else "版本相符")
        if not latest or row["relation"] == "移除":
            status = "历史登记" if not latest else "本次移除"
        elif row["newest"] != row["source_v"]:
            status += f"（当前 v{row['newest']}）"
        if latest and row["copied"] and row["retired"]:
            status += f"，映射来源已停用，见 /project history {row['source']}"
        # 分支只保留当前映射，无法保证同一编号下仍是当时引用的修订。
        if row["copied"]:
            lines.append(
                f"[{row['relation']}] 本项目映射 {row['source']} v{row['source_v']}"
                f" · {status}\n理由：{row['reason']}\n"
                "原固定版本的原文不可移植。请回到原项目核对，映射仅供定位。"
            )
            continue
        lines.append(
            f"[{row['relation']}] {row['source']} v{row['source_v']} · {status}\n"
            f"理由：{row['reason']}\n原文：{row['text']}"
        )
    if len(lines) == 1:
        lines.append("未登记依据。")
    if latest:
        lines.append(f"用 /project explain {target} 核对本会话引用条件。")
    return "\n".join(lines)


def _report(
    db: sqlite3.Connection, project: str, source: str | None, restricted: set[str]
) -> str:
    """按当前关系遍历所有直接和间接判断，只在本机提供回查入口。"""
    sql = """WITH RECURSIVE affected(id) AS (
        SELECT target FROM current_claim_links WHERE source=? AND project_id=?
        UNION SELECT l.target FROM current_claim_links l
        JOIN affected a ON l.source=a.id
    )
    SELECT r.id,r.version,r.text,p.id AS pending FROM item_revisions r
    LEFT JOIN pending_claims p ON p.id=r.id
    WHERE r.project_id=? AND r.version=(
        SELECT max(version) FROM item_revisions WHERE id=r.id)
    AND ((? IS NULL AND p.id IS NOT NULL) OR r.id IN (SELECT id FROM affected))
    ORDER BY r.rowid"""
    lines = []
    hidden = blocked_versions(db, project)
    for row in db.execute(sql, (source, project, project, source)):
        if row["id"] in restricted:
            lines.append(
                f"[仅限原会话] {row['id']} v{row['version']}\n"
                f"  /project explain {row['id']}"
            )
            continue
        if (row["id"], row["version"]) in hidden:
            revision = " · 有修订记录" if row["version"] > 1 else ""
            lines.append(
                f"[待复核] {row['id']} v{row['version']}{revision} · "
                f"依据待复核或授权受限，未展开正文。\n  /project explain {row['id']}"
            )
            continue
        state = "待复核" if row["pending"] else "版本相符"
        if _retired(db, row["id"], row["version"]):
            state += "，已停用"
        lines.append(
            f"[{state}] {row['id']} v{row['version']} · {row['text']}\n"
            f"  /project basis {row['id']} · /project explain {row['id']}"
        )
    if source is None:
        return "\n".join(lines) or "暂无待复核判断。"
    if lines:
        lines.insert(
            0, "仅按当前关系列出下游。状态针对整个判断，其他依据也会影响状态。"
        )
    else:
        lines.append("当前没有登记下游判断。")
    # 移除关系不应使旧版进入当前影响集合。只提供最后一次绑定的回查入口。
    previous = db.execute(
        """SELECT l.target,max(l.target_v) FROM claim_links l
           WHERE l.project_id=? AND l.source=? AND l.relation<>'移除'
             AND NOT EXISTS(SELECT 1 FROM current_claim_links c
                            WHERE c.target=l.target AND c.source=l.source)
           GROUP BY l.target ORDER BY l.target""",
        (project, source),
    )
    for key, version in previous:
        if key not in restricted and source not in restricted:
            lines.append(
                f"仅历史关联，最后登记见 /project basis {key} {version}。"
                f"核对该判断的当前下游用 /project impact {key}。"
            )
    return "\n".join(lines)


def claim_command(store: ProjectStore, thread: str, action: str, rest: str) -> str:
    """在绑定项目内编辑或查看版本关系。

    Parameters
    ----------
    store : ProjectStore
        本地项目存储。
    thread : str
        当前会话。
    action : str
        link、basis、impact、pending 或 explain。
    rest : str
        指令剩余参数。理由允许空格。

    Returns
    -------
    str
        本机查看的依赖说明，不会自动向模型发送。
    """
    fields = rest.split(maxsplit=5)
    with ExitStack() as guards, store._transaction(write=action == "link") as db:
        binding = db.execute(
            "SELECT project_id FROM project_threads WHERE thread_id=?", (thread,)
        ).fetchone()
        if not binding:
            raise ValueError("请先绑定研究项目。")
        project = binding[0]
        if action == "link":
            return _change(db, project, thread, fields, store, guards)
        restricted = session_restrictions(db, store.path.parent, project, thread)
        if action == "explain" and len(fields) == 1:
            item = store._latest(db, project, fields[0])
            return explain(db, project, item, restricted)
        if action == "pending" and not fields:
            return _report(db, project, None, restricted)
        if action in {"basis", "impact"} and fields:
            item = store._latest(db, project, fields[0])
            if action == "impact" and len(fields) == 1:
                return _report(db, project, item["id"], restricted)
            if action == "basis" and len(fields) in {1, 2}:
                version = _version(fields[1]) if len(fields) == 2 else item["version"]
                if version > item["version"]:
                    raise ValueError("判断版本不存在。")
                return _basis(
                    db,
                    project,
                    item["id"],
                    version,
                    version == item["version"],
                    restricted,
                )
        raise ValueError(_USAGE)
