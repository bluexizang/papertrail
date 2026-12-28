"""按已收录的文献发现构建只读对照表。"""

from __future__ import annotations

import html
import json
from collections import defaultdict
from typing import Any

from papertrail.project_display import blocked_versions
from papertrail.projects import ProjectStore, register_snapshot_access


def _cell(value: str) -> str:
    """把正文作为单个 Markdown 单元格中的纯文本呈现。"""
    value = html.escape(" ".join(value.split()))
    for char in ("\\", "|", "*", "_", "[", "]", "`", "~"):
        value = value.replace(char, "\\" + char)
    return value


def research_matrix(
    store: ProjectStore,
    project_id: str,
    columns: list[str],
    *,
    thread: str | None = None,
    gaps: bool = False,
    paper_id: str | None = None,
) -> str:
    """从单篇论文的快照发现生成矩阵，多篇合成结论单列。

    Parameters
    ----------
    store : ProjectStore
        当前本机项目库。
    project_id : str
        调用会话所属的项目。
    columns : list[str]
        精确匹配的栏目名称，空列表表示显示全部已有栏目。
    thread : str, optional
        当前会话。未提供时只展示不需要用户资料授权的记录。
    gaps : bool
        仅列出当前项目缺少单篇证据的位置。
    paper_id : str, optional
        指定论文时仅展开该论文的原始证据。

    Returns
    -------
    str
        Markdown 表格和来源说明，未收录的单元格不补猜。
    """
    aliases = store.column_aliases(project_id)
    fields = list(dict.fromkeys(aliases.get(c, c) for c in columns))
    detail: list[str] = []
    titles: dict[str, str] = {}
    cells: dict[tuple[str, str], list[str]] = defaultdict(list)
    grouped: list[str] = []
    refs: list[str] = []
    with store._transaction() as db:
        if thread is None:
            store._check_project(db, project_id)
        else:
            store._check_binding(db, project_id, thread)
        # 注册函数的 None 表示按原会话检查，缺少调用会话时不能沿用该权限。
        register_snapshot_access(db, store.path.parent, thread or "")
        hidden = blocked_versions(db, project_id)
        rows = db.execute(
            """SELECT s.item_id, s.source_json, r.text, r.version
               FROM item_snapshots s JOIN item_revisions r
               ON r.project_id=s.project_id AND r.id=s.item_id
               WHERE s.project_id=? AND s.kind='finding'
                 AND NOT EXISTS (SELECT 1 FROM source_invalidations x
                                 WHERE x.item_id=s.item_id)
                 AND NOT EXISTS (SELECT 1 FROM pending_claims p WHERE p.id=s.item_id)
                 AND r.version=(SELECT MAX(version) FROM item_revisions
                                WHERE id=s.item_id)
               ORDER BY s.rowid""",
            (project_id,),
        )
        for row in rows:
            item = row["item_id"]
            if (item, 1) in hidden or (item, row["version"]) in hidden:
                continue
            source: dict[str, Any] = json.loads(row["source_json"])
            payload = source["payload"]
            evidence = source["evidence"]
            if not evidence or not payload.get("text"):
                continue
            raw = payload.get("section", "").strip() or "研究结论"
            section = aliases.get(raw, raw)
            papers = {entry["paper_id"] for entry in evidence}
            for entry in evidence:
                titles.setdefault(
                    entry["paper_id"], entry.get("title") or entry["paper_id"]
                )
            if columns and section not in fields:
                continue
            if section not in fields:
                fields.append(section)
            if paper_id is not None and papers != {paper_id}:
                continue
            number = len(refs) + 1
            original = payload["text"]
            expected = original
            for citation in payload.get("citations", []):
                expected += f"\n引文 [{citation['chunk_id']}]：{citation['quote']}"
            if any(e.get("locator_only") for e in evidence):
                expected += "\n图像依据仅保存页面定位，未保存像素。"
            revision = row["version"] > 1 or row["text"] != expected.strip()
            if revision:
                value = "修订待复核 · " + row["text"]
            else:
                value = original
            if paper_id is not None:
                detail.append(
                    f"{row['item_id']} v{row['version']} · 原栏目 {raw}\n{value}"
                )
                for e in evidence:
                    detail.append(
                        f"{e['chunk_id']} · 页 {e.get('page') or '未知'}\n"
                        f"{e.get('text') or '仅保存定位，需查看原页'}"
                    )
                continue
            label = f"{_cell(value)} 〔{number}〕"
            if len(papers) == 1:
                cells[next(iter(papers)), section].append(label)
            else:
                grouped.append(f"- {_cell(section)} · {label}")
            locations = "、".join(_cell(e["chunk_id"]) for e in evidence)
            refs.append(f"〔{number}〕{row['item_id']} v{row['version']} · {locations}")
    if paper_id is not None:
        if not detail:
            return "未收录该论文在此栏目的单篇证据。"
        return "\n".join(
            [f"{titles[paper_id]} · {paper_id} · 首版依据，修订须复核", *detail]
        )
    if not titles:
        return "尚无带来源的发现。用 /project candidates 查看并保存发现。"
    if gaps:
        missing = [
            f"{key} · {name} · 未收录单篇依据"
            for key in titles
            for name in fields
            if (key, name) not in cells
        ]
        return "\n".join(missing) or "当前矩阵所选栏目均有记录，仍需核对依据。"
    if not refs:
        return "指定栏目没有已收录的发现。用 /project matrix 查看现有栏目。"
    lines = [
        "| 论文 | " + " | ".join(map(_cell, fields)) + " |",
        "| --- |" + " --- |" * len(fields),
    ]
    for key, title in titles.items():
        values = [
            "<br>".join(cells.get((key, section), [])) or "—" for section in fields
        ]
        lines.append(f"| {_cell(title)} ({_cell(key)}) | " + " | ".join(values) + " |")
    if grouped:
        lines.extend(["", "跨论文综合（不分配给单篇）", *grouped])
    lines.extend(
        [
            "",
            "— 表示项目未收录该字段。表格未核实实验可比性。",
            "首版依据可用 /project source 条目ID 查看。",
            *refs,
        ]
    )
    return "\n".join(lines)
