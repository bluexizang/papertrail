"""按本次授权构造跨论文矩阵，机器候选与人工修订分开保存。"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from papertrail import project_matrix_auto as extractor
from papertrail.finding_review import _hash
from papertrail.projects import ProjectStore, _clean

Row = dict[str, Any]
_DEFAULT = ("目标域训练标签", "数据划分", "训练轮数", "OA", "AA")
_ENGINE = hashlib.sha256(Path(extractor.__file__).read_bytes()).hexdigest()
_HELP = (
    "/project matrix-auto [--papers ID1,ID2] [--split 划分] [--page 页码] "
    "[训练轮数 目标域训练标签 数据划分 OA AA]\n"
    "/project matrix-cell 论文ID 栏目 [证据页码] [--context]\n"
    "轮数列可加 --context，核对报告时点、停止条件和模型范围，线索不参与填值。\n"
    '/project matrix-edit 论文ID 栏目 片段序号 "逐字摘录" "人工值" "理由"\n'
    '/project matrix-reset 论文ID 栏目 "理由"\n'
    '限定指标示例 /project matrix-auto "Dataset B test OA" "数据集甲验证集 OA"\n'
    "划分编号保留原文，split 与数据划分共享修订。未识别的限定条件不自动填值。\n"
    "多词列名请用引号。仅按本机索引提取，不生成排名或发送给模型。"
)
_PAGE = 40
_CITATIONS = 8
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")


def _text(value: str, label: str, limit: int) -> str:
    """禁止把控制字符写入命令、表格或人工修订记录。"""
    if _CONTROL.search(value):
        raise ValueError(f"{label}不能含控制字符。")
    return _clean(value, label, limit)


def _display(value: str) -> str:
    """原文保留在索引中，终端行内显示时转义分隔符。"""
    return _CONTROL.sub(" ", value).replace("|", r"\|")


def _number(raw: str) -> int:
    if not re.fullmatch(r"[1-9]\d{0,5}", raw):
        raise ValueError("片段序号和页码从 1 开始，最多六位。")
    return int(raw)


def _cell_key(project: str, paper: str, field: str) -> tuple[str, str, str]:
    return project, paper, _text(field, "栏目", 60)


def _passages(db: sqlite3.Connection, paper: str) -> list[Row]:
    """在同一只读快照中加载单篇，顺序和 /project read 一致。"""
    return [
        dict(row)
        for row in db.execute(
            "SELECT c.chunk_id,c.paper_id,c.page,c.text,p.title "
            "FROM passages c JOIN papers p USING(paper_id) "
            "WHERE c.paper_id=? ORDER BY c.page,c.chunk_id",
            (paper,),
        )
    ]


def _fingerprint(passages: list[Row]) -> str:
    """逐段摘要同时涵盖正文、位置和题名，防止索引变动后沿用旧引用。"""
    return _hash([_hash(row) for row in passages])


def _is_split(field: str) -> bool:
    """只合并确定等价的通用划分列，不把带有特定条件的人工栏目归并。"""
    return extractor.field_kind(field) == "split"


def _edits(
    db: sqlite3.Connection, key: tuple[str, str, str], *, history: bool = False
) -> list[Row]:
    """读取原栏目或等价划分栏目的版本，保留旧库中的原始键和证据。"""
    project, paper, field = key
    aliases = _is_split(field)
    params = (project, paper) if aliases else key
    condition = "project_id=? AND paper_id=?" + ("" if aliases else " AND field=?")
    if history:
        sql = (
            f"SELECT * FROM matrix_edits WHERE {condition} "
            "ORDER BY created_at DESC,field,version DESC"
        )
    else:
        sql = (
            "SELECT e.* FROM matrix_edits e JOIN ("
            "SELECT project_id,paper_id,field,MAX(version) AS version "
            "FROM matrix_edits "
            f"WHERE {condition} GROUP BY project_id,paper_id,field"
            ") USING(project_id,paper_id,field,version) ORDER BY field"
        )
    return [
        dict(row)
        for row in db.execute(sql, params)
        if not aliases or _is_split(row["field"])
    ]


def _cache_result(cell: Row) -> str:
    """缓存仅保存定位信息和派生值，不在项目库重复存储原文及标题。"""
    compact = {
        **cell,
        "evidence": [
            {
                key: value
                for key, value in hit.items()
                if key not in {"quote", "title", "header"}
            }
            for hit in cell["evidence"]
        ],
    }
    return json.dumps(compact, ensure_ascii=False, separators=(",", ":"))


def _cells(
    store: ProjectStore,
    project: str,
    thread: str,
    paper: str,
    fields: list[str],
    passages: list[Row],
    source: str,
    *,
    read_only: bool = False,
) -> tuple[dict[str, Row], int]:
    """按论文和栏目复用结果，缺失栏目合并抽取，写锁仅用于提交变化。"""
    fingerprint = _hash([source, _ENGINE])
    cells: dict[str, Row] = {}
    with store._transaction() as db:
        store._check_binding(db, project, thread)
        for field in fields:
            key = _cell_key(project, paper, field)
            row = db.execute(
                "SELECT result,digest FROM matrix_cache "
                "WHERE project_id=? AND paper_id=? AND field=? AND fingerprint=?",
                (*key, fingerprint),
            ).fetchone()
            if row and _hash([key, fingerprint, row["result"]]) == row["digest"]:
                cells[field] = json.loads(row["result"])
    missing = [f for f in fields if f not in cells]
    if missing:
        updates = extractor.extract_fields(passages, missing)
        if read_only:
            return {**cells, **updates}, len(missing)
        with store._transaction(write=True) as db:
            store._check_binding(db, project, thread)
            for field, cell in updates.items():
                key = _cell_key(project, paper, field)
                result = _cache_result(cell)
                db.execute(
                    "INSERT INTO matrix_cache VALUES (?,?,?,?,?,?) "
                    "ON CONFLICT(project_id,paper_id,field) DO UPDATE SET "
                    "fingerprint=excluded.fingerprint,result=excluded.result,"
                    "digest=excluded.digest",
                    (*key, fingerprint, result, _hash([key, fingerprint, result])),
                )
                cells[field] = json.loads(result)
    return cells, len(missing)


def _effective(cell: Row, edits: list[Row], source: str) -> tuple[str, str]:
    """人工值仅对核对过的原文有效，原文变化时整格待复核。"""
    active = [e for e in edits if e["value"]]
    if len({(e["value"], e["source_hash"]) for e in active}) > 1:
        return "同义列冲突，待复核", ""
    if active:
        edit = active[0]
        if edit["source_hash"] != source:
            return "待复核", ""
        return f"人工 v{edit['version']}", edit["value"]
    state = {
        "missing": "未提取",
        "unsupported": "暂不支持",
        "conflict": "冲突",
        "found": "候选",
    }[cell["status"]]
    return state, cell["value"]


def _overview(
    store: ProjectStore,
    project: str,
    thread: str,
    library: sqlite3.Connection,
    args: list[str],
    allowed: set[str] | None,
) -> str:
    """逐篇处理当前范围，按划分分组，不用近似字段或分数做排名。"""
    options: dict[str, str] = {}
    fields = []
    it = iter(args)
    for arg in it:
        if arg.startswith("--"):
            if arg not in {"--papers", "--page", "--split"} or arg in options:
                raise ValueError(_HELP)
            value = next(it, "")
            if not value or value.startswith("--"):
                raise ValueError(_HELP)
            options[arg] = value
        else:
            fields.extend(_text(f, "栏目", 60) for f in re.split(r"[,，、]", arg))
    page = _number(options.get("--page", "1"))
    if not fields:
        fields = list(_DEFAULT)
    if len(fields) > 12 or len(set(fields)) != len(fields):
        raise ValueError("每次最多 12 个不同栏目。")
    requested = options.get("--papers")
    if requested:
        ids = list(dict.fromkeys(re.split(r"[,，、]", requested)))
        if "" in ids or (allowed is not None and not set(ids) <= allowed):
            raise ValueError("论文不在当前资料范围内。")
        if any(
            not library.execute(
                "SELECT 1 FROM papers WHERE paper_id=?", (pid,)
            ).fetchone()
            for pid in ids
        ):
            raise ValueError("所选论文没有入库，请核对编号。")
    elif allowed is not None:
        ids = [
            pid
            for pid in sorted(allowed)
            if library.execute(
                "SELECT 1 FROM papers WHERE paper_id=?", (pid,)
            ).fetchone()
        ]
    else:
        ids = [
            r[0]
            for r in library.execute("SELECT paper_id FROM papers ORDER BY paper_id")
        ]
    if not ids:
        return "当前资料范围内没有已入库论文。"
    start = (page - 1) * _PAGE
    if start >= len(ids):
        raise ValueError("矩阵页码超出当前资料范围。")
    split = next((field for field in fields if _is_split(field)), "数据划分")
    columns = list(dict.fromkeys([*fields, split]))
    selected = ids[start : start + _PAGE]
    groups: dict[str, list[str]] = {}
    changed = computed = 0
    for paper in selected:
        passages = _passages(library, paper)
        source = _fingerprint(passages)
        cells, count = _cells(store, project, thread, paper, columns, passages, source)
        changed += int(bool(count))
        computed += count
        with store._transaction() as db:
            store._check_binding(db, project, thread)
            values = {
                f: _effective(cells[f], _edits(db, (project, paper, f)), source)
                for f in columns
            }
        label = values[split][1]
        if "--split" in options and options["--split"] != label:
            continue
        key = label or "划分未确定，禁止合并比较"
        title = passages[0]["title"] if passages else "无可读片段"
        parts = [paper, _display(title)]
        for f in fields:
            state, value = values[f]
            if value:
                suffix = "" if state == "候选" else f"〔{state}〕"
                parts.append(_display(value) + suffix)
            else:
                parts.append(f"—〔{state}〕")
        groups.setdefault(key, []).append(" | ".join(parts))
    total = len(selected) * len(columns)
    lines = [
        f"本机矩阵 · 范围 {len(ids)} 篇 · 第 {page} 页检查 {len(selected)} 篇 · "
        f"重算 {changed} 篇 {computed} 格 · 复用 {total - computed} 格（含划分）",
        "自动值是待核对候选。仅按划分文本分组，数据集、协议与监督条件仍须核对，不排名。",
        "论文ID | 题名 | " + " | ".join(_display(f) for f in fields),
    ]
    for key, rows in groups.items():
        lines.extend([f"划分组 · {_display(key)}", *rows])
    if not groups:
        lines.append("本页没有符合筛选条件的论文。")
    if start + _PAGE < len(ids):
        lines.append(f"按原检索条件使用 --page {page + 1} 查看下一页。")
    lines.append("逐格回查 /project matrix-cell 论文ID 栏目")
    return "\n".join(lines)


def _cite(hit: Row, positions: dict[str, tuple[int, Row]]) -> str:
    """回到当前原文字符区间，表头和数据行分别显示。"""
    number, passage = positions[hit["chunk_id"]]
    start, end = hit["start"], hit["end"]
    location = f"第 {passage['page']} 页 · " if passage["page"] else ""
    quote = passage["text"][start:end]
    label = hit.get("value") or hit.get("role") or "原文"
    if hit.get("role") == "待复核设置":
        label = f"待复核设置 · {label}"
    return (
        f"{location}片段 {number} [{start},{end}) · "
        f"{_display(label)} · {_display(quote)}"
    )


def _detail(
    store: ProjectStore,
    key: tuple[str, str, str],
    thread: str,
    passages: list[Row],
    source: str,
    page: int,
    *,
    context: bool = False,
) -> str:
    project, paper, field = key
    cells, _ = _cells(
        store, project, thread, paper, [field], passages, source, read_only=context
    )
    cell = cells[field]
    with store._transaction() as db:
        store._check_binding(db, project, thread)
        edits = _edits(db, key)
        history = [] if context else _edits(db, key, history=True)
    state, value = _effective(cell, edits, source)
    if context:
        from papertrail.project_matrix_context import render_context

        return render_context(
            key, thread, passages, cell, state, value, page, _CITATIONS
        )
    positions = {p["chunk_id"]: (n, p) for n, p in enumerate(passages, 1)}
    lines = [
        f"{paper} · {_display(field)} · {state} · {_display(value) or '—'}",
        f"机器提取 {cell['status']} · {_display(cell['value']) or '—'} · "
        f"原文依据 {len(cell['evidence'])} 处",
    ]
    if len([e for e in edits if e["value"]]) > 1:
        lines.append(
            "多个旧划分栏目均有修订，请按原栏目逐项核对，使用 matrix-reset 撤回多余值。"
        )
    for row in history:
        label = f"〔{_display(row['field'])}〕" if _is_split(field) else ""
        if row["source_hash"] != source:
            lines.append(
                f"{label}人工 v{row['version']} · 索引已变化，保留历史，须重新核对"
            )
            continue
        lines.append(
            f"{label}人工 v{row['version']} · {_display(row['value']) or '恢复自动'}"
            f" · {_display(row['reason'])}"
        )
        if row["value"]:
            lines.append("  " + _cite(json.loads(row["citation"]), positions))
    index = (page - 1) * _CITATIONS
    hits = cell["evidence"]
    if index and index >= len(hits):
        raise ValueError("证据页码超出范围。")
    for hit in hits[index : index + _CITATIONS]:
        lines.append(_cite(hit, positions))
    if index + _CITATIONS < len(hits):
        lines.append(
            shlex.join(["/project", "matrix-cell", paper, field, str(page + 1)])
        )
    lines.append("使用 /project read 论文ID 片段序号 查看连续原文。")
    return "\n".join(lines)


def _edit(
    store: ProjectStore,
    key: tuple[str, str, str],
    thread: str,
    args: list[str],
    passages: list[Row],
    source: str,
) -> str:
    """仅追加用户确认的值和出处。并发修订会使先前预览失效。"""
    action = args[0].removesuffix("-save")
    save = action != args[0]
    rest = args[2:] if save else args[1:]
    project, paper, field = key
    value = ""
    hit: Row = {}
    if action == "matrix-edit" and len(rest) == 6:
        number = _number(rest[2])
        if number > len(passages):
            raise ValueError("片段序号超出范围。")
        passage = passages[number - 1]
        quote = _text(rest[3], "逐字摘录", 1200)
        position = passage["text"].find(quote)
        if position < 0 or passage["text"].find(quote, position + 1) >= 0:
            raise ValueError("摘录须在指定片段内逐字且唯一匹配，请补足上下文。")
        hit = {
            "chunk_id": passage["chunk_id"],
            "start": position,
            "end": position + len(quote),
        }
        value = _text(rest[4], "人工值", 150)
    elif action != "matrix-reset" or len(rest) != 3:
        raise ValueError(_HELP)
    reason = _text(rest[-1], "修订理由", 300)
    with store._transaction(write=save) as db:
        store._check_binding(db, project, thread)
        latest = _edits(db, key)
        active = [e for e in latest if e["value"]]
        if len(active) > 1 and (value or field not in {e["field"] for e in active}):
            raise ValueError("存在多个旧划分修订，请逐格核对并按原栏目 matrix-reset。")
        if len(active) == 1:
            field = active[0]["field"]
        previous = next((row for row in latest if row["field"] == field), None)
        if not value and not (previous and previous["value"]):
            raise ValueError("当前没有需要恢复自动提取的人工值。")
        version = previous["version"] + 1 if previous else 1
        versions = [(row["field"], row["version"]) for row in latest]
        token = _hash(
            [key, thread, source, action, version, hit, value, reason, versions]
        )[:16]
        if not save:
            preview = shlex.join(["/project", action + "-save", token, *rest])
            return (
                f"拟修订 {paper} · {field} · 人工 v{version} · "
                f"{value or '恢复自动提取'}\n"
                f"理由 {reason} · 仅核对摘录位置，判断由研究者负责。\n{preview}"
            )
        if token != args[1]:
            raise ValueError("预览已变化，请重新核对论文、会话或修订版本。")
        db.execute(
            "INSERT INTO matrix_edits "
            "(project_id,paper_id,field,version,thread_id,source_hash,"
            "value,reason,citation) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (
                project,
                paper,
                field,
                version,
                thread,
                source,
                value,
                reason,
                json.dumps(hit),
            ),
        )
    return f"已保存单元格修订 v{version} · {paper} · {field}。原机器候选仍可回查。"


def matrix_command(
    store: ProjectStore, thread: str, args: list[str], allowed: list[str] | None
) -> str:
    """从终端现行的授权集合构造矩阵或核查单格。

    Parameters
    ----------
    store, thread
        本机项目档案与已绑定会话。
    args
        包含子命令的已分词参数。
    allowed
        None 表示全部本机索引，空列表表示没有被授权的论文。

    Returns
    -------
    str
        本机预览。只有人工修订保存命令会增加人工版本。
    """
    project = store.current(thread)
    if not project:
        raise ValueError("请先绑定研究项目。")
    if args[1:] == ["--help"]:
        return _HELP
    permitted = None if allowed is None else set(allowed)
    if permitted == set():
        raise ValueError("当前资料范围内没有可用论文。")
    path = store.path.with_name("library.sqlite3")
    try:
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN")
            if args[0] == "matrix-auto":
                return _overview(store, project["id"], thread, db, args[1:], permitted)
            start = 2 if args[0].endswith("-save") else 1
            if len(args) < start + 2:
                raise ValueError(_HELP)
            paper, field = args[start : start + 2]
            if permitted is not None and paper not in permitted:
                raise ValueError("论文不在当前资料范围内。")
            key = _cell_key(project["id"], paper, field)
            passages = _passages(db, paper)
            if not passages:
                raise ValueError("未找到该论文的入库片段。")
            if args[0] == "matrix-cell":
                context = args[-1] == "--context" and len(args) > 3
                tail = args[3:-1] if context else args[3:]
                if len(tail) > 1:
                    raise ValueError(_HELP)
                if context and extractor.field_kind(key[2]) != "epochs":
                    raise ValueError("--context 仅用于训练、预训练和微调轮数列。")
                if context:
                    from papertrail.project_matrix_context import check_source

                    check_source(paper, passages)
                page = _number(tail[0]) if tail else 1
                return _detail(
                    store,
                    key,
                    thread,
                    passages,
                    _fingerprint(passages),
                    page,
                    context=context,
                )
            return _edit(store, key, thread, args, passages, _fingerprint(passages))
    except sqlite3.Error as error:
        raise ValueError("本地文献或项目库暂不可读写，请检查入库状态。") from error
