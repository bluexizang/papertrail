"""按明确选择的研究记录生成本地组会或答辩提纲。"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from papertrail.claim_review import STANCE_LABELS
from papertrail.finding_review import _hash, _index_state
from papertrail.local_export import literal, write_markdown
from papertrail.project_display import blocked_versions
from papertrail.project_export_access import confirm_grants, export_grants
from papertrail.project_review import current_digests
from papertrail.projects import ProjectStore

_HELP = "用法：/project brief meeting|defense 条目ID [更多条目ID]，最多 24 条。"
_TITLES = {"meeting": "组会提纲", "defense": "答辩提纲"}
_SECTIONS = {
    "goal": ("研究目标", "本阶段目标是什么？", "如何判断目标达到？"),
    "constraint": ("约束", "哪些条件没有改变？", "这些约束如何影响结论？"),
    "progress": ("当前进度", "下一步要做什么？", "还有哪些未解决的问题？"),
    "experiment": ("实验手记", "实验条件是否一致？", "原始日志在哪里？"),
    "question": ("研究问题", "这次要解决哪一项不确定性？", "为什么值得研究这个问题？"),
    "finding": ("研究发现", "哪些原文或结果改变了判断？", "依据能支持多强的结论？"),
    "hypothesis": (
        "待验证假设",
        "下一步如何用最小实验排除替代解释？",
        "什么结果能推翻假设？",
    ),
    "failure": ("失败记录", "下一次如何复现和排查？", "这个失败限制了哪些适用条件？"),
    "decision": ("研究决策", "下一次检查要满足什么条件？", "为何没有采用其他方案？"),
}


def _record(
    store: ProjectStore,
    item: dict[str, Any],
    source: dict[str, Any] | None,
    review: dict[str, Any] | None,
    current: dict[tuple[str, str], str],
) -> tuple[list[str], list[str], str]:
    """区分所选正文、首版出处、同片段模型意见和人工结论。"""
    key, version = item["id"], item["version"]
    lines = [f"### {key} · v{version}", literal(item["text"])]
    checks = []
    if not source or not source.get("evidence"):
        if item["kind"] in {"finding", "hypothesis"}:
            checks.append(f"{key} · 未附原文依据，不能作为已核实事实。")
        return lines, checks, ""
    index, notes = _index_state(store, source, current)
    lines.extend(["**首版依据**", literal(f"轮次 {source['turn_id']}")])
    if version != 1:
        checks.append(f"{key} · 正文已修订，需核对首版依据是否仍适用。")
    for entry, note in zip(source["evidence"], notes, strict=True):
        title = entry.get("title") or entry["paper_id"]
        location = f"{title} · 页 {entry.get('page') or '未知'}"
        lines.append(literal(f"{location} · {note}"))
        if (
            entry.get("locator_only")
            or entry.get("source_url")
            or not entry.get("sha256")
            or current.get((entry["paper_id"], entry["chunk_id"])) != entry["sha256"]
        ):
            checks.append(f"{key} · 存在已变化或无法本地核实的来源。")
    lines.append(f"回查命令　`/project source {key}`")
    for opinion in source.get("model_reviews", []):
        lines.extend(
            [
                "**模型意见，仅针对原主张**",
                literal(
                    f"{opinion['claim']} · {STANCE_LABELS[opinion['stance']]} · "
                    f"{opinion['reason']} [{opinion['chunk_id']}]"
                ),
            ]
        )
    if review:
        stale = (
            review["version"] != version
            or review["snapshot_hash"] != _hash(source)
            or review["index_state"] != index
        )
        label = "历史意见，需重新复核" if stale else "当前版本的人工意见"
        lines.extend(
            [
                f"**{label} · 人工复核 #{review['seq']} · v{review['version']}**",
                literal(f"{review['verdict']} · {review['reason']}"),
            ]
        )
        if stale or review["verdict"] != "支持":
            checks.append(f"{key} · 复查人工判断和反证，不能直接作为支持依据。")
    elif item["kind"] == "finding":
        checks.append(f"{key} · 尚无人工复核意见。")
    return lines, checks, index


def brief_command(
    store: ProjectStore, project: dict[str, str], thread: str, action: str, rest: str
) -> str:
    """预览所选版本，确认后在同一项目事务内复核并导出。

    Parameters
    ----------
    store, project, thread
        当前项目库、项目和会话。
    action, rest
        brief 或 brief-save 及其参数。不会自动选取项目中的其他记录。
    """
    args = rest.split()
    save = action == "brief-save"
    token = args.pop(0) if save and args else ""
    if not 2 <= len(args) <= 25 or args[0] not in _TITLES:
        raise ValueError(_HELP)
    mode, *keys = args
    if len(set(keys)) != len(keys) or any(
        not re.fullmatch("[0-9a-f]{12}", k) for k in keys
    ):
        raise ValueError(_HELP)
    pid = project["id"]
    with store._transaction(write=save) as db:
        store._check_binding(db, pid, thread)
        grants = export_grants(db, store.path.parent, pid, thread)
        hidden = blocked_versions(db, pid)
        # 上游修订会使判断失效，却不改变判断正文或预览码。两条路径都需重查。
        placeholders = ",".join("?" for _ in keys)
        stale = db.execute(
            "SELECT id FROM pending_claims WHERE project_id=? "
            f"AND id IN ({placeholders}) LIMIT 1",
            (pid, *keys),
        ).fetchone()
        if stale:
            raise ValueError(f"{stale[0]} 的依据待复核，请先查看 /project pending。")
        records = []
        evidence = []
        for key in keys:
            item = store._latest(db, pid, key)
            if (key, item["version"]) in hidden:
                raise ValueError("当前项目中没有该条目。")
            if db.execute(
                "SELECT 1 FROM retired_notes WHERE project_id=? AND item_id=? "
                "AND version=?",
                (pid, key, item["version"]),
            ).fetchone():
                raise ValueError(f"{key} 的当前版本已停用，请重新选择条目。")
            frozen = db.execute(
                "SELECT source_json FROM item_snapshots "
                "WHERE project_id=? AND item_id=?",
                (pid, key),
            ).fetchone()
            if frozen and (key, 1) in hidden:
                raise ValueError("当前项目中没有该条目。")
            source = json.loads(frozen[0]) if frozen else None
            if source:
                evidence.extend(source["evidence"])
            row = db.execute(
                "SELECT * FROM finding_reviews WHERE project_id=? AND item_id=? "
                "ORDER BY seq DESC LIMIT 1",
                (pid, key),
            ).fetchone()
            # 独立改写使当前版本可见，不会同时解除旧意见所依赖的授权。
            review = dict(row) if row and (key, row["version"]) not in hidden else None
            records.append((item, source, review))
        current = current_digests(store.path.with_name("library.sqlite3"), evidence)
        blocks = [
            f"# {_TITLES[mode]}",
            literal(project["name"]),
            f"项目 {pid} · 选取 {len(keys)} 条 · 依据按首版快照列示",
        ]
        pending = []
        versions = []
        for kind, (title, meeting, defense) in _SECTIONS.items():
            group = [row for row in records if row[0]["kind"] == kind]
            if not group:
                continue
            prompt = meeting if mode == "meeting" else defense
            blocks.extend(
                [
                    f"## {title}",
                    f"**讨论**　{prompt}"
                    if mode == "meeting"
                    else f"**追问**　{prompt}",
                ]
            )
            for entry, source, review in group:
                body, checks, index = _record(store, entry, source, review, current)
                blocks.extend(body)
                pending.extend(checks)
                versions.append([entry["id"], entry["version"], _hash(source), index])
        if pending:
            blocks.append("## 会前待核对" if mode == "meeting" else "## 答辩前待核对")
            blocks.extend("- " + check for check in dict.fromkeys(pending))
        text = "\n\n".join(blocks) + "\n"
        data = text.encode("utf8")
        digest = hashlib.sha256(data).hexdigest()
        expected = _hash([thread, keys, digest, versions])[:16]
        name = f"{mode}-{pid}-{digest[:16]}.md"
        if not save:
            return (
                f"{text}\n本地预览，未保存 · {name}\n"
                f"/project brief-save {expected} {' '.join(args)}"
            )
        if token != expected:
            raise ValueError("条目、复核、资料或会话已变化，请重新预览。")
        with confirm_grants(db, store.path.parent, pid, thread, grants):
            return write_markdown(store.path.parent / "exports", name, data)
