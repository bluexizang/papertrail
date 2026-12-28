"""以当前会话权限复核历史版本。保留当时的依赖关系，不改写历史。"""

from __future__ import annotations

import sqlite3
from typing import Any


def other_session_items(
    db: sqlite3.Connection, project: str, thread: str, *, active_only: bool = False
) -> set[str]:
    """找出仍依赖其他会话专属授权的项目条目。

    Parameters
    ----------
    db, project, thread
        当前事务、已核实绑定的项目和会话。
    active_only
        为真时按原会话核对授权，用于解释受限原因。编辑检查不因撤权放宽。
    """
    return {
        row[0]
        for row in db.execute(
            """WITH RECURSIVE affected(id) AS (
                SELECT s.item_id FROM item_snapshots s
                JOIN snapshot_access a USING(item_id)
                WHERE s.project_id=? AND s.thread_id<>? AND a.grants<>'[]'
                    AND (NOT ? OR snapshot_allowed(s.thread_id,a.grants))
                UNION
                SELECT l.target FROM current_claim_links l
                JOIN affected a ON a.id=l.source WHERE l.project_id=?
            ) SELECT id FROM affected""",
            (project, thread, active_only, project),
        )
    }


def hide_entry(entry: dict[str, Any], *, original_only: bool) -> str:
    """覆盖查询结果中的正文和会话元数据，不修改已保存的历史记录。"""
    entry.update(
        text="请回原会话核对。" if original_only else "请重新核对来源和授权。",
        thread_id="已隐藏",
        retired_reason=None,
    )
    return "[仅限原会话]" if original_only else "[依据待复核或授权受限]"


def blocked_versions(db: sqlite3.Connection, project: str) -> set[tuple[str, int]]:
    """按当时的实际绑定版本传播当前授权限制。

    Parameters
    ----------
    db
        已在查询事务中对当前会话调用 register_snapshot_access 的连接。
    project
        已核对绑定的项目编号。

    Returns
    -------
    set of tuple
        不可直接展示的条目及修订号。其他版本按各自来源判断。
    """
    # 部分早期分支只映射了最新关系，却把首版同样复制进了快照。
    # 从复制记录反查上游，按实际版本传播限制。只返回本项目的版本。
    rows = db.execute(
        """WITH RECURSIVE related(pid) AS (
            VALUES(:pid)
            UNION SELECT p.project_id FROM related r
                JOIN item_snapshots c ON c.project_id=r.pid
                JOIN item_snapshots p ON p.item_id=substr(c.tool_call_id,6)
                WHERE c.tool_call_id='copy:' || p.item_id
        ), blocked(id,v) AS (
            SELECT r.id,r.version FROM item_revisions r JOIN blocked_snapshots s
                ON r.id=s.item_id WHERE r.project_id IN related
            UNION SELECT id,version FROM detached_claim_revisions
                WHERE project_id IN related
            UNION SELECT l.target,l.target_v FROM claim_links l JOIN blocked b
                ON l.source=b.id AND l.source_v=b.v
                WHERE l.project_id IN related AND l.relation<>'移除'
            UNION SELECT r.id,r.version FROM blocked b
                JOIN item_snapshots c ON c.tool_call_id='copy:' || b.id
                JOIN item_revisions r ON r.id=c.item_id
                WHERE b.v=1 AND c.project_id IN related
        ) SELECT b.id,b.v FROM blocked b JOIN item_revisions r
            ON r.id=b.id AND r.version=b.v WHERE r.project_id=:pid""",
        {"pid": project},
    )
    return {(row[0], row[1]) for row in rows}
