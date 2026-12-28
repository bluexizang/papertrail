"""按北京时间自然周回顾项目活动，预览确认后导出本地组会 Markdown。"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal, localcontext
from itertools import combinations
from typing import Any

from papertrail.experiment_log import dataset_version_key
from papertrail.experiment_units import UNIT_WARNING, mixed_units
from papertrail.finding_review import _hash
from papertrail.local_export import literal, write_markdown
from papertrail.project_display import blocked_versions
from papertrail.project_experiment_audit import _describe, _snapshot
from papertrail.project_export_access import confirm_grants, export_grants
from papertrail.projects import NOTE_KINDS, ProjectStore

_BEIJING = timezone(timedelta(hours=8))
_HELP = "用法：/project weekly [YYYY-MM-DD]，日期为目标周内任意已到达的一天。"
_ADVISER = re.compile(
    r"^导师(?:决策|确认|决定)(?:\[([^\]\n]+)\]|【([^】\n]+)】)[：:\s]*[^：:\s]"
)
_KIND = {**NOTE_KINDS, "finding": "发现", "hypothesis": "假设"}
_HEADINGS = (
    "目标与进展",
    "导师决策",
    "项目决策",
    "实验与观察",
    "失败与限制",
    "撤回与停用",
    "待议与复核",
    "后续安排",
)
_SECTIONS = {
    "goal": 0,
    "progress": 0,
    "decision": 2,
    "experiment": 3,
    "finding": 3,
    "failure": 4,
    "constraint": 4,
    "question": 6,
    "hypothesis": 6,
}
Row = dict[str, Any]


def _window(day: str) -> tuple[date, date, str, str]:
    """周一零点至下周一零点，SQLite 秒级 UTC 记录用左闭右开区间。"""
    now = datetime.now(_BEIJING)
    try:
        selected = date.fromisoformat(day) if day else now.date()
        if selected > now.date() or (day and selected.isoformat() != day):
            raise ValueError
        monday = selected - timedelta(days=selected.weekday())
        start = datetime.combine(monday, time.min, _BEIJING)
        boundary = start + timedelta(days=7)
        stop = min(boundary, now.replace(microsecond=0) + timedelta(seconds=1))
        low = start.astimezone(timezone.utc).replace(tzinfo=None)
        high = stop.astimezone(timezone.utc).replace(tzinfo=None)
    except (ValueError, OverflowError):
        raise ValueError(_HELP) from None
    return monday, (boundary - timedelta(days=1)).date(), str(low), str(high)


def _local(stamp: str) -> str:
    """把项目库 UTC 时间转换为周报所用的北京时间。"""
    utc = datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc)
    return utc.astimezone(_BEIJING).strftime("%m-%d %H:%M:%S")


def _pending(db: sqlite3.Connection, project: str, stop: str) -> set[str]:
    """重建截止时有效的依赖，避免当前 pending_claims 把后续修订倒填。"""
    rows = db.execute(
        """WITH RECURSIVE latest AS (
               SELECT id,max(version) AS v FROM item_revisions
               WHERE project_id=:pid AND created_at<:stop GROUP BY id
           ), links AS (
               SELECT l.* FROM claim_links l JOIN latest t
                 ON t.id=l.target AND t.v=l.target_v
               WHERE l.project_id=:pid AND l.relation<>'移除'
           ), pending(id) AS (
               SELECT l.target FROM links l LEFT JOIN latest s ON s.id=l.source
               WHERE l.copied OR s.v IS NULL OR s.v<>l.source_v
                  OR EXISTS (SELECT 1 FROM retired_notes r WHERE r.item_id=l.source
                      AND r.version=l.source_v AND r.created_at<:stop)
                  OR EXISTS (SELECT 1 FROM finding_reviews f WHERE f.item_id=l.source
                      AND f.seq>l.review_seq AND f.created_at<:stop)
               UNION
               SELECT l.target FROM links l JOIN pending p ON p.id=l.source
           ) SELECT id FROM pending""",
        {"pid": project, "stop": stop},
    )
    return {row[0] for row in rows}


def _chart(rows: list[Row]) -> tuple[str, int]:
    r"""按同版本、同划分、同轮数、同指标的唯一同种子配对绘制差值图。

    Notes
    -----
    方法名排序固定左右，不推断指标的优化方向。各对照组单独缩放。

    .. math::
        d_i = y_{i,R}-y_{i,L},\quad \bar d=\sum_i d_i/n,\quad
        w_i = \operatorname{round}(12 |d_i| / \max_j |d_j|).
    """
    groups: dict[tuple[Any, ...], dict[str, list[Row]]] = {}
    output = []
    for row in rows:
        version = dataset_version_key(row["dataset_version"])
        if not version:
            output.append(f"{row['id']} 缺少数据版本，未配对。")
            continue
        key = (row["dataset"], version, row["split"], row["epochs"], row["metric"])
        methods = groups.setdefault(key, defaultdict(list))
        methods[row["method"]].append(row)
    count = 0
    for key, methods in sorted(groups.items()):
        dataset, version, split, epochs, metric = key
        output.append(f"{dataset} {version} / {split} / {epochs} 轮 / {metric}")
        if not 2 <= len(methods) <= 8:
            output.append("仅有一种方法或超过八种，未自动展开两两对照。")
            continue
        for left, right in combinations(sorted(methods), 2):
            output.append(f"{left} → {right}（右值减左值）")
            bucket: dict[int, dict[str, list[Row]]] = {}
            for method in (left, right):
                for row in methods[method]:
                    bucket.setdefault(row["seed"], defaultdict(list))[method].append(
                        row
                    )
            pairs = []
            for seed, sides in sorted(bucket.items()):
                if len(sides[left]) != 1 or len(sides[right]) != 1:
                    output.append(f"种子 {seed} 缺项或重复，未配对。")
                    continue
                pairs.append((seed, sides[left][0], sides[right][0]))
            if not pairs:
                continue
            if mixed_units(
                metric, (Decimal(r["value"]) for _, a, b in pairs for r in (a, b))
            ):
                output.append(f"{UNIT_WARNING}，未绘制差值图。")
                continue
            versions = [
                {(p[index]["commit"], p[index]["config_hash"]) for p in pairs}
                for index in (1, 2)
            ]
            if any(len(v) > 1 for v in versions):
                output.append("同一方法跨种子的代码或配置不一致，不合并。")
                continue
            if any(not commit or not config for v in versions for commit, config in v):
                output.append("代码或配置未标全，仅作描述，需补核。")
            with localcontext() as ctx:
                ctx.prec = 256
                diffs = [Decimal(b["value"]) - Decimal(a["value"]) for _, a, b in pairs]
                scale = max(map(abs, diffs)) or Decimal(1)
                for (seed, a, b), diff in zip(pairs, diffs, strict=True):
                    width = round(abs(diff) * 12 / scale)
                    bar = "█" * width or ("·" if diff else "")
                    neg, pos = (bar, "") if diff < 0 else ("", bar)
                    output.append(
                        f"{neg:>12}│{pos:<12} {diff:+} · 种子 {seed} · "
                        f"{a['id']}={a['value']} → {b['id']}={b['value']}"
                    )
                count += len(pairs)
                output.append(
                    f"配对 {len(pairs)} · 平均差 {sum(diffs) / len(pairs):.12g}"
                )
    if not count:
        output.append("本周没有满足条件的可比配对。")
    return literal("\n".join(output)), count


def _section(kind: str, text: str) -> int:
    """仅以明确标记归类，不把常规决策或转述推断成导师意见。"""
    mark = _ADVISER.match(text)
    if kind == "decision" and mark and (mark[1] or mark[2]).strip():
        return 1
    if kind == "progress" and re.match(r"^(?:下一步|后续|待办)[：:]", text):
        return 7
    return _SECTIONS[kind]


def _report(
    db: sqlite3.Connection,
    project: str,
    monday: date,
    sunday: date,
    low: str,
    high: str,
) -> str:
    """合并同周修订，只展开该周最后一版的有效手记和当周登记实验。"""
    params = (project, low, high)
    records = db.execute(
        """SELECT i.kind,r.id,r.version,r.created_at,
                  CASE WHEN s.item_id IS NULL AND e.item_id IS NULL
                       THEN r.text END AS body,
                  s.item_id AS excerpt,e.version AS registered,
                  e.line,e.path_hash,e.source_json
           FROM item_revisions r JOIN research_items i USING(project_id,id)
           LEFT JOIN item_snapshots s ON s.item_id=r.id
           LEFT JOIN experiment_snapshots e ON e.item_id=r.id
             AND e.project_id=r.project_id
           WHERE r.project_id=? AND r.created_at>=? AND r.created_at<?
           ORDER BY r.created_at,r.rowid""",
        params,
    ).fetchall()
    retired = db.execute(
        """SELECT item_id,version,created_at,reason FROM retired_notes
           WHERE project_id=? AND created_at>=? AND created_at<?
           ORDER BY created_at,rowid""",
        params,
    ).fetchall()
    reviews = db.execute(
        """SELECT item_id,version,created_at,seq,verdict FROM finding_reviews
           WHERE project_id=? AND created_at>=? AND created_at<?
           ORDER BY created_at,seq""",
        params,
    ).fetchall()
    edits = db.execute(
        """SELECT count(*) FROM matrix_edits
           WHERE project_id=? AND created_at>=? AND created_at<?""",
        params,
    ).fetchone()[0]
    if not (records or retired or reviews or edits):
        raise ValueError("该周没有可汇总的项目活动。")
    withdrawn = {(r["item_id"], r["version"]) for r in retired}
    pending = _pending(db, project, high)
    blocked = blocked_versions(db, project)
    grouped: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for row in records:
        grouped[row["id"]].append(row)
    sections: list[list[str]] = [[] for _ in _HEADINGS]
    experiments = []
    for key, events in grouped.items():
        row = events[-1]
        kind, version = row["kind"], row["version"]
        if (key, version) in withdrawn:
            continue
        stamp = _local(row["created_at"])
        ref = f"{stamp} · {_KIND[kind]} {key} v{version}"
        if len(events) > 1:
            ref += f"（本周 {len(events)} 版）"
        if (key, version) in blocked:
            notice = "仅列来源活动，" if row["excerpt"] else ""
            sections[6].append(f"{ref} · {notice}依据待复核或授权受限，暂不引用。")
        elif key in pending:
            sections[6].append(f"{ref} · 依据待复核，暂不引用。")
        elif row["excerpt"]:
            sections[3].append(f"{ref} · 仅列来源活动，需在授权范围内核对。")
        elif row["registered"] is not None:
            if row["registered"] != version:
                sections[6].append(f"{ref} · 手记已修订，冻结实验不自动参与配对。")
                continue
            frozen = _snapshot(row)
            fields = dict(frozen["fields"], id=key)
            if frozen["manual_version"]:
                fields["dataset_version"] = frozen["manual_version"]
            experiments.append(fields)
            sections[3].append(
                f"{ref} · {_describe(frozen, row['line'])}\n"
                f"/project show-run {key}"
            )
        else:
            text = row["body"]
            sections[_section(kind, text)].append(f"{ref}\n{text}")
    for row in retired:
        reason = (
            "依据待复核或授权受限，未展开原因。"
            if (row["item_id"], row["version"]) in blocked
            else row["reason"]
        )
        sections[5].append(
            f"{_local(row['created_at'])} · {row['item_id']} v{row['version']} 已停用"
            f"\n原因：{reason}"
        )
    for row in reviews:
        sections[6].append(
            f"{_local(row['created_at'])} · {row['item_id']} v{row['version']} "
            f"人工意见 #{row['seq']} · {row['verdict']}（记录当时的意见）"
        )
    chart, pairs = _chart(experiments)
    blocks = [
        f"# 每周组会 · {monday} 至 {sunday}（北京时间）",
        f"项目 {project} · 修订 {len(records)} 次 / {len(grouped)} 项 · "
        f"停用 {len(retired)} · 人工复核 {len(reviews)} · 矩阵订正 {edits}",
        "按登记时间统计，进行中的周截至预览时。仅列周内末版，不代表今天仍有效。"
        "导师决策按手记署名及范围归类，未核实作者身份。",
    ]
    for title, entries in zip(_HEADINGS, sections, strict=True):
        blocks.append(f"## {title}")
        blocks.extend([literal(entry) for entry in entries] or ["本周无对应记录。"])
    blocks.extend(
        [
            "## 登记实验对比图",
            "按方法名排序，同组每个种子的差值为右减左。零线左负右正，"
            "每组独立缩放，微小非零用点标记。未重读日志，不推断优劣、显著性或因果。",
            chart,
            "## 幻灯片大纲",
        ]
    )
    for index, (title, indices) in enumerate(
        (
            ("进展与目标", (0,)),
            ("实验与观察", (3,)),
            ("失败与撤回", (4, 5)),
            ("导师与项目决策", (1, 2)),
            ("待议与下一步", (6, 7)),
        ),
        1,
    ):
        entries = [entry for i in indices for entry in sections[i]]
        suffix = f" · 引用上图 {pairs} 对" if index == 2 else ""
        blocks.append(f"### 第 {index} 页 · {title}{suffix}")
        points = [" ".join(entry.split())[:150] for entry in entries[:3]]
        blocks.append(literal("\n".join(points)) if points else "无记录，建议略过。")
        if len(entries) > 3:
            blocks.append(f"另有 {len(entries) - 3} 条，详见上文。")
    return "\n\n".join(blocks) + "\n"


def weekly_command(store: ProjectStore, thread_id: str, action: str, rest: str) -> str:
    """预览或确认导出当前项目的自然周组会报告。

    Parameters
    ----------
    store, thread_id
        项目存储及当前绑定会话。只读项目记录，不访问论文库或原始实验日志。
    action, rest
        weekly 后可给周内日期；weekly-save 需确认码和预览给出的周一。
    """
    args = rest.split()
    save = action == "weekly-save"
    if action not in {"weekly", "weekly-save"} or (
        len(args) != 2 if save else len(args) > 1
    ):
        raise ValueError(_HELP)
    week = _window(args[-1] if args else "")
    with store._transaction(write=save) as db:
        bound = db.execute(
            "SELECT project_id FROM project_threads WHERE thread_id=?", (thread_id,)
        ).fetchone()
        if not bound:
            raise ValueError("请先绑定研究项目。")
        project = bound[0]
        grants = export_grants(db, store.path.parent, project, thread_id)
        report = _report(db, project, *week)
        data = report.encode()
        digest = hashlib.sha256(data).hexdigest()
        token = _hash(["weekly", thread_id, project, digest])[:16]
        name = f"weekly-{project}-{week[0]}-{digest[:16]}.md"
        if not save:
            return (
                f"{report}\n本机预览，未保存 · {name}\n"
                f"/project weekly-save {token} {week[0]}"
            )
        if token != args[0] or args[1] != str(week[0]):
            raise ValueError("周报、日期、项目或会话已变化，请重新预览。")
        try:
            with confirm_grants(db, store.path.parent, project, thread_id, grants):
                return write_markdown(store.path.parent / "exports", name, data)
        except OSError:
            raise ValueError("组会文件保存失败，请检查导出目录和权限后重试。") from None
