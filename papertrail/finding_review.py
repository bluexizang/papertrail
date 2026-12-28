"""追加式人工复核，区分原文快照、程序提示和研究者判断。"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import ExitStack
from typing import Any

from papertrail.claim_review import STANCE_LABELS
from papertrail.project_display import blocked_versions
from papertrail.project_grants import hold_grants, sensitive_inputs
from papertrail.project_review import current_digests
from papertrail.projects import ProjectStore, _clean, register_snapshot_access
from papertrail.statement_review import statement_warnings

_HELP = "用法：/project review 发现ID 版本 支持|反驳|证据不足 理由"


def _hash(value: Any) -> str:
    """对确认时使用的字段做稳定摘要。"""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _index_state(
    store: ProjectStore,
    source: dict[str, Any],
    current: dict[tuple[str, str], str] | None = None,
) -> tuple[str, list[str]]:
    """记录本地文本摘要，网络和图片仅说明可核验边界。"""
    evidence = source["evidence"]
    if current is None:
        current = current_digests(store.path.with_name("library.sqlite3"), evidence)
    values = []
    lines = []
    for entry in evidence:
        key = entry["paper_id"], entry["chunk_id"]
        digest = current.get(key)
        if entry.get("locator_only"):
            status = "仅有图像定位"
        elif entry.get("source_url"):
            status = "网络来源未在线核对"
        elif digest is None:
            status = "本地未找到，按快照复核"
        elif digest != entry.get("sha256"):
            status = "当前原文已变化，按快照复核"
        else:
            status = "索引文本一致"
        values.append([key, digest])
        lines.append(f"[{key[1]}] {status}")
    return _hash(values), lines


def read_finding(
    db: sqlite3.Connection,
    store: ProjectStore,
    project: str,
    thread: str,
    item: str,
    *,
    history: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], set[tuple[str, int]]]:
    """在同一事务核对发现的当前正文与首版依据，再读取快照。

    Returns
    -------
    tuple
        当前记录、首版快照、同项目不可展示的版本。历史回查也受会话限制。
    """
    store._check_binding(db, project, thread)
    register_snapshot_access(db, store.path.parent, thread)
    hidden = blocked_versions(db, project)
    entry = store._latest(db, project, item)
    if (item, 1) in hidden or (item, entry["version"]) in hidden:
        raise ValueError("当前项目中没有该条目。")
    if not history:
        check_active(db, entry)
    row = db.execute(
        "SELECT source_json FROM item_snapshots WHERE project_id=? "
        "AND item_id=? AND kind='finding'",
        (project, item),
    ).fetchone()
    if not row or entry["kind"] != "finding":
        raise ValueError("请先收录有首版依据的发现。")
    source = json.loads(row["source_json"])
    if not source.get("evidence"):
        raise ValueError("缺少首版依据。")
    return entry, source, hidden


def check_active(db: sqlite3.Connection, entry: dict[str, Any]) -> None:
    """新复核或迁移仅接受未停用且无待复核上游的当前版本。"""
    item = entry["id"]
    ProjectStore._check_snapshot(db, item)
    if db.execute(
        "SELECT 1 FROM retired_notes WHERE item_id=? AND version=? "
        "UNION ALL SELECT 1 FROM pending_claims WHERE id=?",
        (item, entry["version"], item),
    ).fetchone():
        raise ValueError("来源已停用或待复核，请重新核对。")


def transfer_review(
    db: sqlite3.Connection,
    store: ProjectStore,
    project: str,
    finding: dict[str, Any],
    source: dict[str, Any],
    hidden: set[tuple[str, int]],
) -> tuple[int, str]:
    """给迁移预览附上最新判断，旧版本和索引变化时不沿用其结论。"""
    latest = db.execute(
        "SELECT * FROM finding_reviews WHERE project_id=? AND item_id=? "
        "ORDER BY seq DESC LIMIT 1",
        (project, finding["id"]),
    ).fetchone()
    if not latest:
        return 0, "尚无人工复核。"
    seq = latest["seq"]
    if (finding["id"], latest["version"]) in hidden:
        return seq, "尚无可用的人工复核。"
    if (
        latest["version"] != finding["version"]
        or latest["snapshot_hash"] != _hash(source)
        or latest["index_state"] != _index_state(store, source)[0]
    ):
        return seq, f"人工复核 #{seq} 对应旧版本或不同索引状态，请重新核对。"
    return seq, f"最新人工复核 #{seq} · {latest['verdict']} · {latest['reason']}"


def _history(
    rows: list[dict[str, Any]], version: int, snapshot: str, index: str
) -> list[str]:
    """逐条标明历史意见适用的正文版本及原文状态。"""
    lines = []
    for row in rows:
        tags = []
        if row["version"] != version:
            tags.append("历史版本")
        if row["snapshot_hash"] != snapshot:
            tags.append("快照已变化")
        if row["index_state"] != index:
            tags.append("索引状态已变化")
        status = "、".join(tags) or "版本及索引状态未变"
        lines.append(
            f"人工复核 #{row['seq']} · v{row['version']} · {status} · "
            f"{row['created_at']} UTC · {row['verdict']} · {row['reason']}"
        )
    return lines or ["暂无人工复核记录。"]


def review_command(
    store: ProjectStore, project: str, thread: str, action: str, argument: str
) -> str:
    """预览、确认或回看绑定在指定发现版本上的人工意见。

    Parameters
    ----------
    store : ProjectStore
        本机项目库。
    project, thread : str
        当前项目和已绑定会话。
    action, argument : str
        复核子命令和原始参数，理由可包含空格。
    """
    save = action == "review-save"
    listing = action == "reviews"
    fields = argument.split(maxsplit=4 if save else 3)
    if listing:
        if len(fields) != 1:
            raise ValueError("用法：/project reviews 发现ID")
        item = fields[0]
    else:
        if len(fields) != (5 if save else 4):
            raise ValueError(_HELP)
        item, version, verdict, reason = fields[-4:]
        reason = _clean(reason, "复核理由", 2000)
        if verdict not in {"支持", "反驳", "证据不足"} or len(reason.splitlines()) != 1:
            raise ValueError(_HELP)
    # 先取得项目写锁，授权锁由外层持有至项目提交或回滚结束。
    with ExitStack() as guards, store._transaction(write=save) as db:
        entry, source, hidden = read_finding(
            db, store, project, thread, item, history=listing
        )
        if not listing and version != str(entry["version"]):
            raise ValueError(f"发现已是 v{entry['version']}，请核对后重新预览。")
        snapshot = _hash(source)
        index, notes = _index_state(store, source)
        history = [
            dict(r)
            for r in db.execute(
                "SELECT * FROM finding_reviews WHERE project_id=? AND item_id=? "
                "ORDER BY seq",
                (project, item),
            )
        ]
        lines = [
            f"发现 {item} v{entry['version']} · {entry['text']}",
            "首版依据 · " + "；".join(notes),
        ]
        citations = source["payload"].get("citations", [])
        quotes = [c["quote"] for c in citations if c.get("quote")]
        lines.extend(f"原始摘录 · {quote}" for quote in quotes)
        for opinion in source.get("model_reviews", []):
            label = STANCE_LABELS[opinion["stance"]]
            lines.append(
                f"模型意见 [{opinion['chunk_id']}] · 针对原主张“{opinion['claim']}”"
                f"判断为{label} · {opinion['reason']}（不代表人工结论）"
            )
        if quotes:
            statement = (
                source["payload"].get("text", entry["text"])
                if entry["version"] == 1
                else entry["text"]
            )
            hints = statement_warnings(statement, quotes)
            lines.extend("程序提示 · " + hint for hint in hints)
        visible = [r for r in history if (item, r["version"]) not in hidden]
        lines.extend(_history(visible, entry["version"], snapshot, index))
        if listing:
            return "\n".join(lines)
        previous = history[-1]["seq"] if history else 0
        proposal = [project, thread, item, version, verdict, reason, snapshot, index]
        token = _hash([proposal, previous])[:16]
        if not save:
            lines.extend(
                [
                    f"拟追加人工判断 · {verdict} · {reason}",
                    "仅针对所示版本与首版依据，不改变正文。",
                    f"/project review-save {token} {item} {version} {verdict} {reason}",
                ]
            )
            return "\n".join(lines)
        versions = {(item, 1), (item, entry["version"])}
        if sensitive_inputs(db, versions):
            guards.enter_context(hold_grants(store.path.parent))
            # 索引核对期间另一连接可能已撤权，不能复用第一次读取的授权缓存。
            register_snapshot_access(db, store.path.parent, thread)
            if versions & blocked_versions(db, project):
                raise ValueError("资料授权已变化，请重新预览。")
        if fields[0] != token:
            for i, prior in enumerate(history):
                predecessor = history[i - 1]["seq"] if i else 0
                if prior["token"] == fields[0] == _hash([proposal, predecessor])[:16]:
                    return f"已记录人工复核 #{prior['seq']}，未重复写入。"
            raise ValueError("预览已变化，请重新核对原文、版本和已有意见。")
        cursor = db.execute(
            "INSERT INTO finding_reviews(project_id,item_id,version,thread_id,"
            "verdict,reason,token,snapshot_hash,index_state) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (
                project,
                item,
                entry["version"],
                thread,
                verdict,
                reason,
                token,
                snapshot,
                index,
            ),
        )
        return f"已追加人工复核 #{cursor.lastrowid}。\n/project reviews {item}"
