"""只从本机项目记录生成分支材料清单，固定合并依赖和来源摘要。"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from typing import Any

from papertrail.finding_review import _hash
from papertrail.project_display import blocked_versions
from papertrail.project_experiment_audit import _snapshot
from papertrail.project_grants import sensitive_inputs
from papertrail.projects import ProjectStore, register_snapshot_access

Row = dict[str, Any]


def paper_snapshot(raw: str) -> dict[str, Any]:
    """校验已有片段摘要，拒绝损坏的冻结依据，绝不重读原文件。"""
    try:
        source = json.loads(raw)
        if not isinstance(source["evidence"], list):
            raise ValueError
        for entry in source["evidence"]:
            if not all(
                isinstance(entry[k], str)
                and entry[k].isprintable()
                and entry[k].strip()
                for k in ("paper_id", "chunk_id")
            ):
                raise ValueError
            if entry.get("locator_only"):
                continue
            if hashlib.sha256(entry["text"].encode()).hexdigest() != entry["sha256"]:
                raise ValueError
        return source
    except (ValueError, AttributeError, TypeError, KeyError, RecursionError):
        raise ValueError("论文冻结片段不完整或摘要不符，未复制材料。") from None


def _items(
    db: sqlite3.Connection, project: str, keys: set[str] | None
) -> dict[str, Row]:
    """沿当前版本的依据向上展开，只纳入显式引用的关联项。"""
    rows = db.execute(
        """WITH RECURSIVE scope(id) AS (
              SELECT id FROM research_items WHERE project_id=:project
                AND (:all_items OR id IN (SELECT value FROM json_each(:keys)))
              UNION
              SELECT l.source FROM current_claim_links l JOIN scope s ON l.target=s.id
                WHERE l.project_id=:project
           )
           SELECT r.id,r.version,i.kind,r.text,
                  t.item_id IS NOT NULL OR x.item_id IS NOT NULL AS retired,
                  p.id IS NOT NULL AS pending,
                  (SELECT max(seq) FROM finding_reviews WHERE item_id=r.id) AS review,
                  s.source_json AS paper,e.source_json,e.path_hash,e.line,
                  e.version AS registered
           FROM scope k JOIN item_revisions r ON r.id=k.id
           JOIN research_items i USING(project_id,id)
           LEFT JOIN retired_notes t ON t.item_id=r.id AND t.version=r.version
           LEFT JOIN source_invalidations x ON x.item_id=r.id
           LEFT JOIN pending_claims p ON p.id=r.id
           LEFT JOIN item_snapshots s ON s.item_id=r.id
           LEFT JOIN experiment_snapshots e ON e.item_id=r.id
           WHERE r.project_id=:project AND r.version=(
               SELECT max(version) FROM item_revisions WHERE id=r.id)
           ORDER BY r.id""",
        {
            "project": project,
            "all_items": keys is None,
            "keys": json.dumps(sorted(keys or [])),
        },
    )
    return {r["id"]: dict(r) for r in rows}


def _describe(
    db: sqlite3.Connection,
    project: str,
    items: dict[str, Row],
    hidden: set[tuple[str, int]],
) -> tuple[list[str], str]:
    """列明材料状态及关系，来源只输出标识，私有日志仅显示登记字段。"""
    papers = set()
    lines = []
    links = []
    for key, row in items.items():
        label = f"{key} v{row['version']}"
        if (key, row["version"]) in hidden:
            lines.append(f"{label} · 本会话不可核验，已隐藏材料和关联")
            continue
        if row["retired"]:
            label += "（已停用）"
        elif row["pending"]:
            label += "（依据待复核）"
        if row["paper"] is not None:
            snapshot = paper_snapshot(row["paper"])
            for evidence in snapshot["evidence"]:
                paper = evidence["paper_id"]
                if not row["retired"] and not evidence.get("source_url"):
                    papers.add(paper)
                kind = "网络来源" if evidence.get("source_url") else "论文"
                lines.append(f"{label} · {kind} {paper} · 片段 {evidence['chunk_id']}")
        elif row["source_json"] is not None:
            frozen = _snapshot(row)
            run = frozen["fields"]
            version = run["dataset_version"] or frozen["manual_version"] or "未知"
            if frozen["manual_version"]:
                version += "（人工补录）"
            if row["version"] != row["registered"]:
                label += "（手记已修订，不作原始结果）"
            lines.append(
                f"{label} · 登记实验 v{row['registered']} · 第 {row['line']} 行 · "
                f"{run['method']} · {run['dataset']} {version} · {run['split']} · "
                f"{run['epochs']} 轮 · 种子 {run['seed']} · "
                f"{run['metric']} {run['value']}"
                f"\n日志 SHA256 {frozen['log_sha256']} · /project show-run {key}"
            )
        elif row["kind"] in {"constraint", "decision"}:
            kind = "适用条件" if row["kind"] == "constraint" else "决策"
            lines.append(f"{label} · {kind} · {' '.join(row['text'].split())}")
        for edge in db.execute(
            """SELECT * FROM claim_links WHERE project_id=? AND target=?
               AND target_v=? ORDER BY source""",
            (project, key, row["version"]),
        ):
            links.append(dict(edge))
            source = edge["source"]
            if (source, edge["source_v"]) in hidden:
                continue
            status = "（跨分支待确认）" if edge["copied"] else ""
            if source in items and items[source]["version"] != edge["source_v"]:
                status += f"（现为 v{items[source]['version']}）"
            reason = " ".join(edge["reason"].split())
            lines.append(
                f"{label} ← {edge['relation']} {source} v{edge['source_v']}"
                f"{status} · {reason}"
            )
    if lines:
        lines.insert(0, "已收录本地论文集合：" + ("、".join(sorted(papers)) or "无"))
    return lines, _hash([items, links])


def check_transfer(
    db: sqlite3.Connection,
    versions: set[tuple[str, int]],
    hidden: set[tuple[str, int]],
) -> None:
    """禁止转授专属快照及其衍生正文，包括同文修订和历史副本。

    Parameters
    ----------
    versions
        本次合并或人工解冲突涉及的修订，不扫描无关条目的授权。
    hidden
        本会话不可展示的版本。普通解除关联的待核验历史可脱敏复制。
    """
    if sensitive_inputs(db, versions & hidden, blocked_only=True):
        raise ValueError("关联材料未获本会话授权，不能合并。请在目标项目独立核验。")


def merge_materials(
    db: sqlite3.Connection,
    branch: str,
    parent: str,
    keys: set[str],
    hidden: set[tuple[str, int]],
) -> tuple[list[str], str, set[tuple[str, int]]]:
    """签入双方受影响的材料、版本映射和固定关系，未选条目不触发无关冲突。"""
    if not keys:
        return [], "", set()
    children = _items(db, branch, keys)
    origins = [
        dict(row)
        for row in db.execute(
            "SELECT * FROM branch_origins WHERE branch_id=? ORDER BY child", (branch,)
        )
        if row["child"] in children
    ]
    parents = _items(db, parent, {row["parent"] for row in origins})
    versions = {
        (k, version)
        for items in (children, parents)
        for k, row in items.items()
        for version in ((1, row["version"]) if row["paper"] else (row["version"],))
    }
    check_transfer(db, versions, hidden)
    if any(item["retired"] for item in children.values()) or any(
        parents[origin["parent"]]["retired"] for origin in origins
    ):
        raise ValueError("关联材料已停用，不能合并。请先复核或移除对应依据。")
    left, left_hash = _describe(db, branch, children, hidden)
    right, right_hash = _describe(db, parent, parents, hidden)
    lines = []
    if left:
        lines.extend(["分支材料与关联依据（含沿用项）", *left])
    if right:
        lines.extend(["父项目当前相关材料", *right])
    for origin in origins:
        key = origin["parent"]
        current = parents[key]["version"]
        base = origin["parent_version"]
        if current != base:
            lines.append(
                f"父项目 {key} 已从 v{base} 改为 v{current}，"
                f"分支映射 {origin['child']}，请复核适用条件。"
            )
    if lines:
        lines.append("只复制项目已登记的快照，不改变选篇授权。跨分支关系需人工复核。")
    return lines, _hash([left_hash, right_hash, origins]), versions


def materials_command(store: ProjectStore, thread_id: str) -> str:
    """重开当前项目的材料清单。项目登记不授予文献库读取权限。

    Parameters
    ----------
    store, thread_id
        本地项目库和当前会话。这里只读项目中的冻结信息。
    """
    with store._transaction() as db:
        bound = db.execute(
            "SELECT project_id FROM project_threads WHERE thread_id=?", (thread_id,)
        ).fetchone()
        if not bound:
            raise ValueError("请先绑定研究项目。")
        project = bound[0]
        register_snapshot_access(db, store.path.parent, thread_id)
        lines, _ = _describe(
            db, project, _items(db, project, None), blocked_versions(db, project)
        )
        return "\n".join(
            [
                f"项目材料 · {project} · 未读取论文库或源日志",
                *(lines or ["暂无已登记材料。"]),
                "用 /project basis 判断ID 回看依据，/project pending 核对待确认项。",
            ]
        )
