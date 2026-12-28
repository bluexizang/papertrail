"""基于本机项目最新版组织会话独立的自测路线。"""

from __future__ import annotations

import re
import sqlite3
from typing import Any

from papertrail.projects import ProjectStore, register_snapshot_access

_SIZE = 10
_PROMPTS = {
    "goal": ("明确目标", "用什么指标判断目标已达成？"),
    "constraint": ("复述约束", "哪些条件不能变？违反时如何处理？"),
    "progress": ("回顾进度", "上次解决了什么？下一步验证什么？"),
    "experiment": ("复现实验", "哪些条件、对照组和结果可用于复现？"),
    "question": ("提出问题", "研究对象和边界是什么？什么结果能回答它？"),
    "hypothesis": ("检验假设", "这个假设预测了什么？怎样的观察会推翻它？"),
    "finding": ("核对发现", "能指出原文和适用条件吗？哪些结论超出了证据？"),
    "failure": ("复盘失败", "失败如何复现？下次只改变哪个条件？"),
    "decision": ("解释决策", "为什么做这个选择？什么新证据会改变决定？"),
}


def learning_page(
    db: sqlite3.Connection, project: str, thread: str, page: int
) -> dict[str, Any]:
    """在已绑定的只读事务内排序并分页，只对当前页读取证据数量。

    Parameters
    ----------
    db : sqlite3.Connection
        使用 sqlite3.Row 的项目连接。
    project, thread : str
        当前项目和会话编号。
    page : int
        从一开始的页码。

    Returns
    -------
    dict
        当前页的自测条目、版本、来源说明和全项目自评计数。
    """
    marks = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='learning_marks'"
    ).fetchone()
    # 已有项目库可能尚未通过终端升级。桌面只读访问时视为没有自评。
    join = (
        "LEFT JOIN learning_marks m ON m.item_id=i.id AND m.project_id=i.project_id "
        "AND m.thread_id=:thread"
        if marks
        else "LEFT JOIN (SELECT NULL AS version,NULL AS status) m ON 0"
    )
    # 旧桌面库只读打开，未建立失效视图时不把未核验的收录内容当作学习材料。
    tables = {
        row[0]
        for row in db.execute(
            "SELECT name FROM sqlite_master WHERE name IN "
            "('retired_notes','pending_claims','claim_links')"
        )
    }
    eligible = (
        "AND i.id NOT IN (SELECT id FROM pending_claims WHERE project_id=:pid)"
        if "pending_claims" in tables
        else "AND NOT EXISTS (SELECT 1 FROM item_snapshots s WHERE s.item_id=i.id)"
    )
    if "pending_claims" not in tables and "claim_links" in tables:
        eligible += " AND NOT EXISTS (SELECT 1 FROM claim_links l WHERE l.target=i.id)"
    if "retired_notes" in tables:
        eligible += (
            " AND NOT EXISTS (SELECT 1 FROM retired_notes t "
            "WHERE t.item_id=i.id AND t.version=r.version)"
        )
    query = f"""
        WITH latest AS (
            SELECT i.id,i.kind,r.version,r.rowid AS revision,
                CASE WHEN m.version<>r.version THEN '版本更新'
                     ELSE coalesce(m.status,'待学习') END AS status
            FROM research_items i
            JOIN item_revisions r ON r.id=i.id AND r.project_id=i.project_id
            {join}
            WHERE i.project_id=:pid AND r.version=(
                SELECT max(v.version) FROM item_revisions v WHERE v.id=i.id
            )
            {eligible}
        )
    """
    params = {
        "pid": project,
        "thread": thread,
        "size": _SIZE,
        "offset": (page - 1) * _SIZE,
    }
    counts = dict(
        db.execute(query + "SELECT status,count(*) FROM latest GROUP BY status", params)
    )
    total = sum(counts.values())
    rows = db.execute(
        query
        + """
        SELECT l.*,r.text,s.item_id IS NOT NULL AS has_source,
          CASE WHEN json_valid(s.source_json)
               THEN json_array_length(s.source_json,'$.evidence') END AS evidence_count
        FROM latest l
        JOIN item_revisions r ON r.rowid=l.revision
        LEFT JOIN item_snapshots s ON s.item_id=l.id AND s.project_id=:pid
        ORDER BY CASE l.status WHEN '待复习' THEN 0 WHEN '版本更新' THEN 1
                     WHEN '待学习' THEN 2 ELSE 3 END,
                 CASE l.kind WHEN 'question' THEN 0 WHEN 'hypothesis' THEN 1
                     WHEN 'finding' THEN 2 WHEN 'failure' THEN 3 ELSE 4 END,
                 l.revision DESC LIMIT :size OFFSET :offset
    """,
        params,
    )
    items = []
    for row in rows:
        step, prompt = _PROMPTS[row["kind"]]
        count = row["evidence_count"]
        if count:
            evidence = f"首版有 {count} 条来源，需核对是否支持当前版本"
        elif row["kind"] in ("finding", "hypothesis"):
            evidence = "缺少首版证据，需补查原文"
        else:
            evidence = "请自行核对依据"
        items.append(
            {
                "id": row["id"],
                "kind": row["kind"],
                "version": row["version"],
                "text": row["text"],
                "has_source": bool(row["has_source"]),
                "status": row["status"],
                "step": step,
                "prompt": prompt,
                "evidence": evidence,
            }
        )
    return {
        "items": items,
        "total": total,
        "page": page,
        "pages": max(1, (total + _SIZE - 1) // _SIZE),
        "mastered": counts.get("已掌握", 0),
        "retry": counts.get("待复习", 0),
        "changed": counts.get("版本更新", 0),
    }


def learn_command(store: ProjectStore, project: str, thread: str, rest: str) -> str:
    """读取个人路线或按用户明确指定的条目版本记录一次自评。"""
    fields = rest.split()
    if fields and fields[0] == "mark":
        if len(fields) != 4 or not re.fullmatch("[1-9][0-9]{0,8}", fields[2]):
            raise ValueError(
                "用法：/project learn mark 条目ID 版本 待学习|待复习|已掌握"
            )
        _, key, version, status = fields
        store.mark_learning(project, thread, key, int(version), status)
        return f"本会话自评已保存：{key} v{version} · {status}。"
    if fields and (len(fields) != 1 or not re.fullmatch("[1-9][0-9]{0,5}", fields[0])):
        raise ValueError("用法：/project learn [正整数页码]")
    page = int(fields[0]) if fields else 1
    with store._transaction() as db:
        store._check_binding(db, project, thread)
        register_snapshot_access(db, store.path.parent, thread)
        route = learning_page(db, project, thread, page)
    if page > route["pages"]:
        raise ValueError("学习路线页码超出范围。")
    lines = [
        f"个人学习路线 · 第 {page}/{route['pages']} 页 · "
        f"自评已掌握 {route['mastered']}/{route['total']}",
        "仅本会话记录自评。排除已停用、待复核及受限材料，不自动判断证据是否充分。",
    ]
    if not route["total"]:
        lines.append(
            "暂无可学习条目。可用 /project pending 核对，"
            "或用 /project add 问题 研究内容 建立学习起点。"
        )
    for item in route["items"]:
        key = item["id"]
        lines.extend(
            [
                f"{item['status']} · {item['step']} · "
                f"{key} v{item['version']}  {item['text']}",
                f"  {item['prompt']}  {item['evidence']}",
            ]
        )
        if item["has_source"]:
            lines.append(f"  /project source {key}")
    if route["items"]:
        first = route["items"][0]
        lines.append(
            f"自评示例：/project learn mark {first['id']} {first['version']} 待复习"
        )
    if page < route["pages"]:
        lines.append(f"下一页：/project learn {page + 1}")
    return "\n".join(lines)
