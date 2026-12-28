"""按矩阵缺项在单篇本地文献中定位原文，确认前不写入项目。"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import sqlite3
from contextlib import closing
from pathlib import Path
from textwrap import indent
from typing import Any

from papertrail.project_frontier import frontier
from papertrail.project_source_audit import source_audit_command
from papertrail.project_transfer import transfer_command
from papertrail.project_watch import watch_command
from papertrail.projects import ProjectStore

# 终端的范围校验和可复制的长文本显示共用这份路由清单。
SCOPED_ACTIONS = frozenset({
    "find", "accept", "read", "watch", "watches", "scan", "unwatch",
    "transfer", "transfer-save", "frontier", "challenge",
    "sandbox",
    "design-gaps",
    "tutor", "tutor-answer", "tutor-retest",
    "analogy", "evidence", "review-agents",
    "audit-source", "audit-source-save", "study", "asof",
    "matrix-auto", "matrix-cell", "matrix-edit", "matrix-edit-save",
    "matrix-reset", "matrix-reset-save",
})


def _read(path: Path, paper: str) -> list[dict[str, Any]]:
    """只读取得指定论文的有序片段，缺库时不新建数据库。"""
    try:
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            db.row_factory = sqlite3.Row
            return [
                dict(row)
                for row in db.execute(
                    """SELECT c.chunk_id,c.paper_id,c.page,c.text,p.title
                       FROM passages c JOIN papers p USING(paper_id)
                       WHERE c.paper_id=? ORDER BY c.page,c.chunk_id""",
                    (paper,),
                )
            ]
    except sqlite3.Error as error:
        raise ValueError("本地文献库暂不可读，请检查入库状态后重试。") from error


def _save(
    store: ProjectStore,
    project: str,
    thread: str,
    entry: dict[str, Any],
    section: str,
    excerpt: str,
    digest: str,
) -> str:
    """只冻结用户确认的中心片段，相邻内容仅用于判断上下文。"""
    entry = dict(
        entry,
        evidence_level="fulltext",
        sha256=hashlib.sha256(entry["text"].encode()).hexdigest(),
    )
    label = "原文摘录 · " + excerpt
    payload = {
        "section": section,
        "text": label,
        "citations": [{"chunk_id": entry["chunk_id"], "quote": excerpt}],
    }
    source = {
        "scope_id": "local-paper:" + entry["paper_id"],
        "turn_id": "local-lookup:" + digest,
        "tool_call_id": "manual-excerpt",
        "index": 1,
        "evidence": [entry],
        "payload": payload,
    }
    item = store.save_snapshot(
        project,
        thread,
        "finding",
        f"{label}\n引文 [{entry['chunk_id']}]：{excerpt}",
        source,
    )
    return f"已收录原文摘录 {item['id']}，重复确认不新增。请人工核对适用条件。"


def _passage(row: dict[str, Any], number: int, label: str) -> str:
    """把资料正文和操作命令分开显示。"""
    return f"{label} #{number} · {row['chunk_id']} · 页 {row['page']}\n" + indent(
        row["text"], "│ "
    )


_HEADING = re.compile(
    r"(?:#{1,6}\s+.{1,80}|"
    r"(?:第[一二三四五六七八九十百\d]+[章节]|[一二三四五六七八九十]+、)\s*.{1,60}|"
    r"(?:[IVX]+\.|\d{1,2}(?:\.\d{1,2})*\.?)\s+[^\W\d_].{0,70}|"
    r"abstract|introduction|related work|background|materials and methods|"
    r"methods?|methodology|experiments?|experimental setup|results(?: and discussion)?|"
    r"discussion|conclusions?|limitations|references|appendix|"
    r"摘要|引言|相关工作|研究方法|实验设置|实验结果|讨论|结论|参考文献)",
    re.IGNORECASE,
)


def _sections(passages: list[dict[str, Any]], paper: str, keyword: str) -> str:
    """从独立文本行推测章节，重叠切分的同页同名标题只显示首次出现处。"""
    seen: set[tuple[int, str]] = set()
    headings: list[str] = []
    for index, entry in enumerate(passages, 1):
        for line in entry["text"].splitlines():
            title = " ".join(line.split())
            if not _HEADING.fullmatch(title) or title.endswith((".", "。", "；")):
                continue
            key = (entry["page"], title.casefold())
            if key in seen or keyword.casefold() not in key[1]:
                continue
            seen.add(key)
            command = shlex.join(["/project", "read", paper, str(index)])
            headings.append(f"页 {entry['page']} · {title}\n{command}")
    if not passages:
        return "该论文尚无可读的入库片段。"
    if not headings:
        start = shlex.join(["/project", "read", paper, "1"])
        return f"未识别到符合条件的独立标题，可从首段开始阅读。\n{start}"
    return "候选章节（由入库文本推测，可能有遗漏或误判）\n" + "\n".join(headings)


def lookup(
    store: ProjectStore, thread_id: str, argument: str, allowed: list[str] | None
) -> str:
    """预览或按确认码收录单篇原文，不调用模型。

    Parameters
    ----------
    store : ProjectStore
        当前项目存储。
    thread_id : str
        已绑定项目的终端会话。
    argument : str
        find 论文ID 栏目 关键词，或预览中给出的 accept 命令。
    allowed : list[str] or None
        当前允许的本地论文。空列表拒绝读取，None 代表未限定。
    """
    project = store.current(thread_id)
    if not project:
        raise ValueError("请先绑定研究项目。")
    # 英文问句中的撇号应当作原文保留，不能作为未闭合的 shell 引号。
    fields = argument.split(maxsplit=2)
    if fields and fields[0] == "review-agents":
        from papertrail.project_review_agents import review_agents_command

        return review_agents_command(
            store, thread_id, argument.split(maxsplit=3), allowed
        )
    if fields and fields[0] == "evidence":
        from papertrail.project_evidence import evidence_command

        return evidence_command(store, thread_id, fields, allowed)
    args = shlex.split(argument)
    if args and args[0] == "analogy":
        from papertrail.project_analogy import analogy_command

        return analogy_command(store, thread_id, args, allowed)
    if args and args[0] in {"tutor", "tutor-answer", "tutor-retest"}:
        from papertrail.project_tutor import tutor_command

        return tutor_command(store, thread_id, args, allowed)
    if args and args[0] == "design-gaps":
        from papertrail.project_gaps import design_gaps_command

        return design_gaps_command(store, thread_id, args, allowed)
    if args and args[0] == "sandbox":
        from papertrail.project_sandbox import sandbox_command

        return sandbox_command(store, thread_id, args, allowed)
    if args and args[0] == "challenge":
        from papertrail.project_challenge import challenge_command

        return challenge_command(store, thread_id, args, allowed)
    if args and args[0] == "asof":
        from papertrail.project_asof import asof_command

        return asof_command(store, thread_id, args, allowed)
    if args and args[0] in {
        "matrix-auto", "matrix-cell", "matrix-edit", "matrix-edit-save",
        "matrix-reset", "matrix-reset-save",
    }:
        from papertrail.project_matrix_workspace import matrix_command

        return matrix_command(store, thread_id, args, allowed)
    if args and args[0] == "study":
        from papertrail.project_reading import reading_command

        return reading_command(store, thread_id, args, allowed)
    if args and args[0] in {"audit-source", "audit-source-save"}:
        return source_audit_command(
            store, thread_id, args[0], " ".join(args[1:]), allowed
        )
    if args and args[0] == "frontier":
        return frontier(store, project["id"], args, allowed)
    if args and args[0] in {"transfer", "transfer-save"}:
        return transfer_command(store, project["id"], thread_id, args, allowed)
    if args and args[0] in {"watch", "watches", "scan", "unwatch"}:
        return watch_command(store, project["id"], thread_id, args, allowed)
    token = None
    if args and args[0] == "accept" and len(args) >= 2:
        token = args.pop(1)
        if not re.fullmatch("[0-9a-f]{16}", token):
            raise ValueError("请使用预览给出的完整确认命令。")
    if args and args[0] == "read":
        if len(args) < 3:
            raise ValueError("用法：/project read 论文ID 起始片段序号或 sections")
        paper = args[1]
        if allowed is not None and paper not in allowed:
            raise ValueError("论文不在当前资料范围内。")
        passages = _read(store.path.with_name("library.sqlite3"), paper)
        if args[2] == "sections":
            return _sections(passages, paper, " ".join(args[3:]))
        if len(args) != 3 or not args[2].isdecimal():
            raise ValueError("用法：/project read 论文ID 起始片段序号")
        number = int(args[2])
        if not 1 <= number <= len(passages):
            raise ValueError("序号超出已入库的片段范围。")
        blocks = [
            _passage(row, pos, "原文")
            for pos, row in enumerate(passages[number - 1 : number + 2], number)
        ]
        if number + 3 <= len(passages):
            blocks.append(shlex.join(["/project", "read", paper, str(number + 3)]))
        return "\n".join(blocks)
    position = None
    if len(args) >= 6 and args[1] == "--at":
        if not args[2].isdecimal() or int(args[2]) < 1:
            raise ValueError("请指定从 1 开始的片段序号。")
        position = int(args[2])
        del args[1:3]
    if len(args) < 4 or args[0] not in ("find", "accept"):
        raise ValueError("用法：/project find 论文ID 栏目 关键词")
    paper, section = args[1], args[2].strip()
    query = " ".join(args[3:]).strip()
    if not 1 <= len(section) <= 60 or not 1 <= len(query) <= 200:
        raise ValueError("栏目需 1–60 字，关键词需 1–200 字。")
    if allowed is not None and paper not in allowed:
        raise ValueError("论文不在当前资料范围内。")
    passages = _read(store.path.with_name("library.sqlite3"), paper)
    pattern = re.compile(re.escape(query), re.IGNORECASE)
    # 已停用的快照不能复用同一收录键。原文恢复后必须重新预览才会产生新编号。
    with store._transaction() as db:
        store._check_binding(db, project["id"], thread_id)
        retired = db.execute(
            "SELECT count(*) FROM source_invalidations WHERE project_id=?",
            (project["id"],),
        ).fetchone()[0]
    lines: list[str] = []
    for i, entry in enumerate(passages):
        if position is not None and i + 1 != position:
            continue
        text = entry["text"]
        hit = pattern.search(text)
        if not hit:
            continue
        if len(lines) == 5:
            lines.append("仅显示前五个命中片段，可用更具体的关键词缩小范围。")
            break
        excerpt = text[max(0, hit.start() - 120) : hit.end() + 120].strip()
        window = passages[max(0, i - 1) : i + 2]
        binding = [project["id"], thread_id, section, query, entry["chunk_id"], window]
        if retired:
            binding.append(retired)
        digest = hashlib.sha256(
            json.dumps(binding, sort_keys=True).encode()
        ).hexdigest()
        if token == digest[:16]:
            return _save(
                store, project["id"], thread_id, entry, section, excerpt, digest
            )
        context = [
            _passage(row, pos, "命中" if row is entry else "相邻")
            for pos, row in enumerate(window, max(1, i))
        ]
        target = ["--at", str(position)] if position is not None else []
        command = shlex.join(
            ["/project", "accept", digest[:16], *target, paper, section, query]
        )
        preview = indent(excerpt, "│ ")
        lines.append("\n".join([*context, f"拟收录到 {section}", preview, command]))
    if token is not None:
        raise ValueError("预览已失效或来源发生变化，请重新查找。")
    if not lines:
        return "未命中。请尝试其他关键词或检查入库文本，不能据此断言论文未报告。"
    return "仅预览，确认前不会写入。\n" + "\n\n".join(lines)
