"""项目内的独立研究路线与显式合并。"""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
from contextlib import ExitStack
from typing import Any

from papertrail.project_branch_materials import (
    check_transfer,
    merge_materials,
    paper_snapshot,
)
from papertrail.project_claims import _retired
from papertrail.project_display import blocked_versions
from papertrail.project_experiment_audit import _snapshot
from papertrail.project_grants import hold_grants, sensitive_inputs
from papertrail.projects import (
    _READ,
    CAPTURE_REASON,
    ProjectStore,
    _clean,
    register_snapshot_access,
)


def _check_active(db: sqlite3.Connection, item: str, version: int, side: str) -> None:
    """预览、确认和人工合成都在各自事务中核验相关版本的停用状态。"""
    if _retired(db, item, version):
        raise ValueError(
            f"{side}条目 {item} v{version} 已停用，不能合并。"
            "如需恢复，请先在对应项目明确修订，再重新预览。"
        )


def _copy(
    store: ProjectStore,
    db: sqlite3.Connection,
    project: str,
    thread: str,
    entry: dict[str, Any],
    hidden: set[tuple[str, int]],
) -> tuple[str, int]:
    """冻结来源绑定真实首版，后续手记单独成版，避免原值被误作新结果。"""
    paper = db.execute(
        "SELECT source_json FROM item_snapshots WHERE item_id=?", (entry["id"],)
    ).fetchone()
    run = db.execute(
        "SELECT * FROM experiment_snapshots WHERE item_id=?", (entry["id"],)
    ).fetchone()
    if paper:
        paper_snapshot(paper[0])
    if run:
        _snapshot(run)
    revised = bool(paper or run) and entry["version"] > 1
    initial = entry["text"]
    if revised:
        initial = db.execute(
            "SELECT text FROM item_revisions WHERE id=? AND version=1", (entry["id"],)
        ).fetchone()[0]
    item = store._insert_item(db, project, entry["kind"], initial, thread)
    if revised:
        # 先还原历史修订，再冻结来源。无法转授的资料仍可作为只读历史。
        store._append(db, project, item["id"], 2, entry["text"], thread)
    # 复制不等于再做一次模型提取，唯一键使用独立命名空间。
    db.execute(
        """INSERT INTO item_snapshots
        (item_id, project_id, thread_id, scope_id, turn_id, tool_call_id,
         kind, source_index, source_json)
        SELECT ?, ?, ?, scope_id, turn_id, 'copy:' || item_id,
               kind, source_index, source_json FROM item_snapshots WHERE item_id=?""",
        (item["id"], project, thread, entry["id"]),
    )
    db.execute(
        """INSERT INTO experiment_snapshots
        (project_id, item_id, version, path_hash, line, source_json)
        SELECT ?, ?, 1, path_hash, line, source_json FROM experiment_snapshots
        WHERE item_id=?""",
        (project, item["id"], entry["id"]),
    )
    if paper and (entry["id"], 1) not in hidden:
        # 首版可能通过挂载的手记间接依赖专属输入。修订后只映射最新关系，
        # 不能仅凭快照自身没有直接授权字段，就将首版标记成可自由读取。
        db.execute(
            """INSERT INTO snapshot_access
            SELECT ?, '[]' FROM item_snapshots s
            LEFT JOIN snapshot_access a USING(item_id)
            WHERE s.item_id=? AND (a.grants='[]' OR s.tool_call_id='manual-excerpt')""",
            (item["id"], entry["id"]),
        )
    return item["id"], 2 if revised else 1


def _copy_relations(
    db: sqlite3.Connection,
    destination: str,
    branch: str,
    entries: list[dict[str, Any]],
    *,
    to_parent: bool,
    thread: str,
) -> None:
    """完成所有编号映射后再复制依赖，跨分支的依据一律待人工确认。"""
    mapping = {}
    for row in db.execute("SELECT * FROM branch_origins WHERE branch_id=?", (branch,)):
        if to_parent:
            mapping[row["child"]] = (row["parent"], row["parent_version"])
        else:
            mapping[row["parent"]] = (row["child"], row["child_version"])
    for entry in entries:
        original, version = entry["id"], entry["version"]
        target, target_v = mapping[original]
        # 解冲突和后续合并会覆盖 branch_origins，复制时点须单独固定。
        db.execute(
            "INSERT INTO detached_claim_copies VALUES (?,?,?,?)",
            (original, version, target, target_v),
        )
        if to_parent:
            # 分支删去的关系也需在父项目复核，不能沿用父项目旧版本的确认。
            db.execute(
                "UPDATE claim_links SET copied=1 WHERE target=? AND target_v=?",
                (target, target_v),
            )
        invalid = db.execute(
            "SELECT 1 FROM source_invalidations WHERE item_id=?", (original,)
        ).fetchone()
        if invalid:
            db.execute(
                "INSERT INTO source_invalidations(project_id,item_id,version) "
                "VALUES (?,?,?)",
                (destination, target, target_v),
            )
        if (
            invalid
            or db.execute(
                "SELECT 1 FROM retired_notes WHERE item_id=? AND version=?",
                (original, version),
            ).fetchone()
        ):
            db.execute(
                "INSERT INTO retired_notes"
                "(item_id,version,project_id,thread_id,reason) "
                "VALUES (?,?,?,?,?)",
                (target, target_v, destination, thread, "原分支中此版本已停用"),
            )
        for link in db.execute(
            "SELECT * FROM claim_links WHERE target=? AND target_v=? "
            "AND relation<>'移除'",
            (original, version),
        ):
            source, source_v = mapping[link["source"]]
            if (
                to_parent
                and db.execute(
                    "SELECT 1 FROM claim_links WHERE target=? AND target_v=? "
                    "AND source=? AND reason=?",
                    (target, target_v, source, CAPTURE_REASON),
                ).fetchone()
            ):
                continue
            if db.execute(
                """WITH RECURSIVE parents(id) AS (
                    SELECT ? UNION SELECT l.source FROM current_claim_links l
                    JOIN parents p ON p.id=l.target
                ) SELECT 1 FROM parents WHERE id=?""",
                (source, target),
            ).fetchone():
                raise ValueError("跨分支关联将形成循环，请先核对双方的依据。")
            db.execute(
                """INSERT OR REPLACE INTO claim_links VALUES(?,?,?,?,?,?,?,0,1)""",
                (
                    destination,
                    target,
                    target_v,
                    source,
                    source_v,
                    link["relation"],
                    link["reason"],
                ),
            )


def fork(
    store: ProjectStore, thread_id: str, parent_id: str, through: int, name: str
) -> dict[str, str]:
    """从历史时点创建绑定新会话的独立分支。

    Parameters
    ----------
    store : ProjectStore
        本地项目库。
    thread_id : str
        尚未绑定项目的会话。
    parent_id : str
        父项目编号。
    through : int
        父项目内的修订序号，从 1 开始。
    name : str
        分支项目名称。
    """
    name = _clean(name, "分支名", 100)
    # 时间线只追加，固定前缀不受并发追加影响。
    entries = store.timeline(parent_id, through)
    branch = secrets.token_hex(6)
    with store._transaction(write=True) as db:
        if not db.execute(
            "INSERT INTO projects VALUES (?,?) ON CONFLICT(name) DO NOTHING",
            (branch, name),
        ).rowcount:
            raise ValueError("已有同名研究项目。")
        store._bind(db, thread_id, branch)
        register_snapshot_access(db, store.path.parent, thread_id)
        hidden = blocked_versions(db, parent_id)
        db.execute(
            "INSERT INTO project_branches VALUES (?,?,?)", (branch, parent_id, through)
        )
        for entry in entries:
            child, child_version = _copy(store, db, branch, thread_id, entry, hidden)
            db.execute(
                "INSERT INTO branch_origins VALUES (?,?,?,?,?)",
                (branch, child, entry["id"], child_version, entry["version"]),
            )
        _copy_relations(db, branch, branch, entries, to_parent=False, thread=thread_id)
    return {"id": branch, "name": name}


def _confirm_transfer(
    guards: ExitStack,
    db: sqlite3.Connection,
    store: ProjectStore,
    thread: str,
    branch: str,
    parent: str,
    versions: set[tuple[str, int]],
) -> None:
    """提交前清除授权缓存并检查参与本次写入的父子版本。

    Parameters
    ----------
    guards
        项目事务外层的锁管理器，直到提交或回滚后才释放资料库写锁。
    versions
        首次核验使用的版本，不能用刚更新的映射替代。
    """
    if sensitive_inputs(db, versions):
        guards.enter_context(hold_grants(store.path.parent))
        register_snapshot_access(db, store.path.parent, thread)
        check_transfer(
            db, versions, blocked_versions(db, branch) | blocked_versions(db, parent)
        )


def resolve(
    store: ProjectStore,
    thread_id: str,
    child: str,
    expected_child: int,
    expected_parent: int,
    text: str,
) -> None:
    """核对双方版本，把人工合成的正文写入分支，父项目仍需另行确认。

    Parameters
    ----------
    store : ProjectStore
        本地项目存储。
    thread_id : str
        分支绑定的会话。
    child : str
        分支内冲突条目编号。
    expected_child, expected_parent : int
        人工核对时双方的修订版本号。
    text : str
        解决冲突后的完整内容。
    """
    with ExitStack() as guards, store._transaction(write=True) as db:
        link = db.execute(
            """SELECT o.*, b.parent_id FROM branch_origins o
               JOIN project_branches b USING(branch_id)
               JOIN project_threads t ON t.project_id=b.branch_id
               WHERE t.thread_id=? AND o.child=?""",
            (thread_id, child),
        ).fetchone()
        if not link:
            raise ValueError("当前分支没有此来源条目。")
        register_snapshot_access(db, store.path.parent, thread_id)
        left = store._latest(db, link["branch_id"], child)
        right = store._latest(db, link["parent_id"], link["parent"])
        if left["version"] != expected_child or right["version"] != expected_parent:
            raise ValueError("版本已变化，请回到父项目重新预览。")
        versions = {(child, expected_child), (link["parent"], expected_parent)}
        check_transfer(
            db,
            versions,
            blocked_versions(db, link["branch_id"])
            | blocked_versions(db, link["parent_id"]),
        )
        _check_active(db, child, left["version"], "分支")
        _check_active(db, link["parent"], right["version"], "父项目")
        if (
            left["version"] == link["child_version"]
            or right["version"] == link["parent_version"]
        ):
            raise ValueError("当前没有需要解决的冲突。")
        store._append(db, link["branch_id"], child, expected_child + 1, text, thread_id)
        db.execute(
            "UPDATE branch_origins SET parent_version=? WHERE child=?",
            (expected_parent, child),
        )
        _confirm_transfer(
            guards, db, store, thread_id, link["branch_id"], link["parent_id"], versions
        )


def _visible_plan(plan: dict[str, Any], hidden: set[tuple[str, int]]) -> dict[str, Any]:
    """写入及签名使用真实版本，返回前另行隐藏不可核验的待复核历史。"""
    for change in plan["changes"] + plan["conflicts"]:
        for side in ("entry", "target"):
            item = change[side]
            if item and (item["id"], item["version"]) in hidden:
                change[side] = dict(
                    item, text="待复核历史，正文已隐藏", thread_id="已隐藏"
                )
                change["evidence"] = []
                change["turn"] = None
    return plan


def merge(
    store: ProjectStore, thread_id: str, branch_id: str, token: str | None = None
) -> dict[str, Any]:
    """预览变化，确认时在同一写事务内重新计算并核对所有版本。

    Parameters
    ----------
    store : ProjectStore
        本地项目库。
    thread_id : str
        绑定到直接父项目的会话。
    branch_id : str
        待合并分支的项目编号。
    token : str, optional
        上一次预览的确认码，缺省只读。过期或有冲突时全部拒绝。
    """
    with ExitStack() as guards, store._transaction(write=token is not None) as db:
        link = db.execute(
            "SELECT * FROM project_branches WHERE branch_id=?", (branch_id,)
        ).fetchone()
        if link is None:
            raise ValueError("未找到研究分支。")
        parent = link["parent_id"]
        store._check_binding(db, parent, thread_id)
        register_snapshot_access(db, store.path.parent, thread_id)
        hidden = blocked_versions(db, branch_id) | blocked_versions(db, parent)
        changes, conflicts = [], []
        rows = db.execute(
            _READ
            + """ AND r.version=(SELECT MAX(version) FROM item_revisions
            WHERE id=i.id) ORDER BY i.id""",
            (branch_id,),
        )
        for row in rows:
            origin = db.execute(
                "SELECT * FROM branch_origins WHERE branch_id=? AND child=?",
                (branch_id, row["id"]),
            ).fetchone()
            if origin and row["version"] == origin["child_version"]:
                continue
            _check_active(db, row["id"], row["version"], "分支")
            target = store._latest(db, parent, origin["parent"]) if origin else None
            if target:
                _check_active(db, target["id"], target["version"], "父项目")
            snapshot = db.execute(
                "SELECT source_json FROM item_snapshots WHERE item_id=?", (row["id"],)
            ).fetchone()
            source = paper_snapshot(snapshot[0]) if snapshot else {}
            run = db.execute(
                "SELECT 1 FROM experiment_snapshots WHERE item_id=?", (row["id"],)
            ).fetchone()
            record = {
                "source_kind": "paper" if snapshot else ("experiment" if run else ""),
                "entry": dict(row),
                "target": target,
                "base": origin["parent_version"] if origin else None,
                "evidence": [e["chunk_id"] for e in source.get("evidence", [])],
                "turn": source.get("turn_id"),
            }
            if target and target["version"] != record["base"]:
                conflicts.append(record)
            else:
                changes.append(record)
        result = dict(
            parent=parent,
            branch=branch_id,
            through=link["through"],
            changes=changes,
            conflicts=conflicts,
            applied=False,
        )
        result["materials"], digest, versions = merge_materials(
            db,
            branch_id,
            parent,
            {c["entry"]["id"] for c in changes + conflicts},
            hidden,
        )
        signature = json.dumps([thread_id, result, digest], sort_keys=True).encode()
        result["token"] = hashlib.sha256(signature).hexdigest()[:16]
        if token is None:
            return _visible_plan(result, hidden)
        if conflicts or token != result["token"] or not changes:
            raise ValueError("存在冲突、没有变化或预览已过期，请重新预览。")
        result["mapped"] = []
        for change in changes:
            entry, target = change["entry"], change["target"]
            if target:
                key = target["id"]
                version = target["version"] + 1
                store._append(db, parent, key, version, entry["text"], thread_id)
            else:
                key, version = _copy(store, db, parent, thread_id, entry, hidden)
            result["mapped"].append(
                f"分支 {entry['id']} v{entry['version']} → 父项目 {key} v{version}"
            )
            db.execute(
                """INSERT INTO branch_origins VALUES (?,?,?,?,?)
                ON CONFLICT(child) DO UPDATE SET child_version=excluded.child_version,
                parent_version=excluded.parent_version""",
                (branch_id, entry["id"], key, entry["version"], version),
            )
        _copy_relations(
            db,
            parent,
            branch_id,
            [c["entry"] for c in changes],
            to_parent=True,
            thread=thread_id,
        )
        _confirm_transfer(guards, db, store, thread_id, branch_id, parent, versions)
        result["applied"] = True
        return _visible_plan(result, hidden)
