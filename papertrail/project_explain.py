"""只读诊断本项目当前版本的来源链和会话引用条件。"""

from __future__ import annotations

import sqlite3
from collections import deque
from pathlib import Path
from typing import Any

from papertrail.project_display import other_session_items
from papertrail.project_memory import single_note_capacity
from papertrail.projects import CAPTURE_REASON, NOTE_KINDS, register_snapshot_access

_MAX_EDGES = 48


def session_restrictions(
    db: sqlite3.Connection, data_dir: Path, project: str, thread: str
) -> set[str]:
    """标识仅限其他会话的来源与下游，再按当前会话核对所有待复核项。

    Parameters
    ----------
    db : sqlite3.Connection
        项目库事务，初始授权检查按各快照原会话进行。
    data_dir : Path
        本机工作区。
    project, thread : str
        已核验绑定的项目与会话。

    Returns
    -------
    set[str]
        依赖其他会话有效授权的条目编号。撤回与跨会话限制分别展示。
    """
    restricted = other_session_items(db, project, thread, active_only=True)
    register_snapshot_access(db, data_dir, thread)
    return restricted


def detached_hint(db: sqlite3.Connection, item: str, version: int) -> str:
    """只提示核实和修订，不能以原文重写代替复核。"""
    if not db.execute("SELECT 1 FROM detached_claims WHERE id=?", (item,)).fetchone():
        return ""
    return (
        f"{item} v{version} 已解除模型衍生来源，正文仍沿用原判断。"
        f"核实后用 /project revise {item} {version} 经重新核实的新正文，"
        "原样重写仍会拦截。若本项目能核实原来源仍有效，可重新关联。"
        "无法复核的跨分支副本需在当前分支重新提问并收录。"
    )


def _snapshot_issue(db: sqlite3.Connection, item: str, restricted: set[str]) -> str:
    """只解释阻拦类别，不回传原会话、授权值或快照正文。"""
    row = db.execute(
        """SELECT b.reason,s.tool_call_id LIKE 'copy:%' AS copied
           FROM blocked_snapshots b JOIN item_snapshots s USING(item_id)
           WHERE b.item_id=?""",
        (item,),
    ).fetchone()
    if not row:
        return ""
    if item in restricted:
        return "资料授权仅限原会话。请回原会话核对，或在本会话独立提问并重新收录。"
    if row["copied"]:
        return "跨分支副本无法核验原输入。请在本分支重新提问并收录。"
    return f"{row['reason']}。旧快照仅供回查，请重新提问并收录。"


def _path(
    db: sqlite3.Connection, project: str, root: str, version: int, restricted: set[str]
) -> list[str]:
    """仅展开阻断引用的当前依赖，每个条目最多展开一次，限制总边数。"""
    queue = deque([(root, version)])
    seen = {root}
    lines: list[str] = []
    remaining = _MAX_EDGES
    while queue:
        target, current = queue.popleft()
        detached = detached_hint(db, target, current)
        if detached:
            lines.append(detached)
        issue = _snapshot_issue(db, target, restricted)
        if issue:
            lines.append(f"{target} v{current} · {issue}")
        rows = db.execute(
            """SELECT l.source,l.source_v,l.problem,l.reason=? AS frozen,
                      p.id AS pending,
                      (SELECT max(version) FROM item_revisions
                       WHERE id=l.source AND project_id=l.project_id) AS newest
               FROM current_claim_links l
               JOIN research_items i ON i.id=l.source AND i.project_id=l.project_id
               LEFT JOIN pending_claims p ON p.id=l.source AND p.project_id=l.project_id
               WHERE l.project_id=? AND l.target=? AND l.target_v=?
                 AND (l.problem IS NOT NULL OR p.id IS NOT NULL)
               ORDER BY l.source LIMIT ?""",
            (CAPTURE_REASON, project, target, current, remaining + 1),
        )
        for row in rows:
            if remaining == 0:
                lines.append(
                    f"路径已截断，最多展示 {_MAX_EDGES} 条关系。"
                    f"请用 /project basis {target} 核对该层，再逐项 explain。"
                )
                return lines
            remaining -= 1
            source, pinned, newest = row["source"], row["source_v"], row["newest"]
            problem = row["problem"] or "上游待复核"
            if newest != pinned:
                problem += f"（当前 v{newest}）"
            if row["frozen"] and row["problem"]:
                problem += "\n  首版输入不可替换，请重新提问并收录。"
            elif row["problem"] == "复核意见已更新":
                problem += f"\n  先查 /project reviews {source}，再复核关联。"
            elif row["problem"] == "来源已停用":
                problem += f"\n  先查 /project history {source}，核对可用的新依据。"
            elif row["problem"]:
                problem += f"\n  查 /project basis {target}，再用 /project link 更新。"
            lines.append(f"{target} v{current} → {source} v{pinned} · {problem}")
            if row["pending"] and source not in seen:
                queue.append((source, newest))
                seen.add(source)
    return lines


def explain(
    db: sqlite3.Connection, project: str, item: dict[str, Any], restricted: set[str]
) -> str:
    """按本会话的实际筛选条件解释一条记录，不写入项目或模型上下文。

    Parameters
    ----------
    db, project
        已设置当前会话授权范围的项目连接及项目编号。
    item
        当前项目内的最新修订。
    restricted
        仅限其他会话的来源及其下游。
    """
    key, version = item["id"], item["version"]
    state = db.execute(
        """SELECT EXISTS(SELECT 1 FROM retired_notes WHERE item_id=? AND version=?)
                    AS retired,
                  EXISTS(SELECT 1 FROM pending_claims WHERE project_id=? AND id=?)
                    AS pending,
                  EXISTS(SELECT 1 FROM item_snapshots WHERE item_id=?) AS frozen""",
        (key, version, project, key, key),
    ).fetchone()
    lines = [f"{key} v{version} · 本机诊断，未发送"]
    if state["retired"]:
        lines.append(f"本版本已停用。请用 /project history {key} 核对修订记录。")
    if state["pending"]:
        lines.append("待复核。箭头指向原登记版本，继续展开时按上游当前版本核对。")
        lines.extend(_path(db, project, key, version, restricted))
    if state["frozen"] or item["kind"] not in NOTE_KINDS:
        lines.append("发现和假设不能直接作为项目手记发送。")
        if state["frozen"]:
            lines.append(f"用 /project source {key} 在本机回查。")
    elif not state["retired"] and not state["pending"]:
        capacity = single_note_capacity(item)
        if capacity > 0:
            lines.append(
                f"本会话可预览引用，问题最多 {capacity} 个字符。"
                f"用 /project ask {key} 问题 预览，核对后用 /project send 确认。"
                "发送前仍会复核来源和提问限制。"
            )
            return "\n".join(lines)
        lines.append("手记编码后超出输入上限，请缩短正文或拆分为独立记录。")
    lines.insert(1, "本会话当前不能直接引用该条目。")
    return "\n".join(lines)
