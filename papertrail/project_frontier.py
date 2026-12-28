"""按当前可读文本检查多个研究概念的覆盖和共现。"""

from __future__ import annotations

import shlex
import sqlite3
from collections import Counter
from contextlib import closing
from itertools import groupby
from operator import itemgetter
from pathlib import Path

from papertrail.projects import ProjectStore


def _concepts(labels: list[str]) -> list[tuple[str, ...]]:
    """解析同义词组，拒绝重复或空白词造成的虚假共现。"""
    groups = []
    seen: set[str] = set()
    for label in labels:
        words = tuple(word.strip().casefold() for word in label.split("|"))
        if len(words) > 6 or any(not w or len(w) > 100 for w in words):
            raise ValueError("每组允许 1–6 个非空词，每词最多 100 字符。")
        if seen.intersection(words) or len(set(words)) != len(words):
            raise ValueError("关键词重复，请将同义词放在同一组内。")
        seen.update(words)
        groups.append(words)
    return groups


def _coverage(
    path: Path, allowed: list[str] | None, groups: list[tuple[str, ...]]
) -> tuple[Counter[int], Counter[str], list[list[str]]]:
    """一次遍历当前范围，每篇只计一次，每类保留三篇回读示例。"""
    terms: Counter[int] = Counter()
    totals: Counter[str] = Counter()
    samples: list[list[str]] = [[], [], []]
    if allowed == []:
        return terms, totals, samples
    where = ""
    if allowed is not None:
        where = "WHERE c.paper_id IN (" + ",".join("?" for _ in allowed) + ")"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute(
            "SELECT c.paper_id,c.chunk_id,c.text FROM passages c "
            "JOIN papers p USING(paper_id) "
            + where
            + " ORDER BY c.paper_id,c.page,c.chunk_id",
            allowed or [],
        )
        for paper, passages in groupby(rows, key=itemgetter(0)):
            first: dict[int, tuple[int, str]] = {}
            together = None
            for number, (_, chunk, text) in enumerate(passages, 1):
                totals["chunks"] += 1
                folded = text.casefold()
                hits = [
                    i
                    for i, words in enumerate(groups)
                    if any(word in folded for word in words)
                ]
                for i in hits:
                    first.setdefault(i, (number, chunk))
                if len(hits) == len(groups) and together is None:
                    together = (number, chunk)
            totals["papers"] += 1
            terms.update(first.keys())
            if not first:
                continue
            if together is not None:
                category, sample = "同段共现", 0
                positions = [together]
            elif len(first) == len(groups):
                category, sample = "同篇分段", 1
                positions = sorted(set(first.values()))
            else:
                category, sample = "仅命中部分概念", 2
                positions = sorted(set(first.values()))
            totals[category] += 1
            if len(samples[sample]) < 3:
                labels = "、".join(str(i + 1) for i in sorted(first))
                lines = [f"{category} · {paper} · 概念 {labels}"]
                for index, chunk in positions:
                    lines.append(
                        f"[{chunk}] "
                        + shlex.join(["/project", "read", paper, str(index)])
                    )
                samples[sample].append("\n".join(lines))
    return terms, totals, samples


def frontier(
    store: ProjectStore, project: str, args: list[str], allowed: list[str] | None
) -> str:
    """列出研究问题的局部覆盖与回查入口，不将共现解释为语义证据。"""
    if not 4 <= len(args) <= 6:
        raise ValueError("用法：/project frontier 问题ID 概念1 概念2 [概念3] [概念4]")
    question = store.history(project, args[1])[-1]
    if question["kind"] != "question":
        raise ValueError("请指定当前项目的研究问题。")
    groups = _concepts(args[2:])
    try:
        terms, totals, samples = _coverage(
            store.path.with_name("library.sqlite3"), allowed, groups
        )
    except sqlite3.Error as exc:
        raise ValueError("本地索引不可读，无法判断覆盖。") from exc
    rows = [
        f"覆盖核查 · 问题 v{question['version']} · {question['text']}",
        f"可检索文本 · {totals['papers']} 篇 · {totals['chunks']} 段",
    ]
    if not totals["papers"]:
        return "\n".join([*rows, "当前范围没有可读片段，无法判断。"])
    if allowed is not None:
        missing = len(set(allowed)) - totals["papers"]
        if missing:
            rows.append(f"另有 {missing} 篇选定资料没有可读片段，未纳入。")
    for i, label in enumerate(args[2:]):
        rows.append(f"概念 {i + 1} · {label} · {terms[i]} 篇")
    for label in ("同段共现", "同篇分段", "仅命中部分概念"):
        rows.append(f"{label} · {totals[label]} 篇")
    if totals["同段共现"] or totals["同篇分段"]:
        rows.append("已有同篇候选，先核对方法与实验条件是否真的相关。")
    elif len(terms) == len(groups):
        rows.append("待核查的组合：各概念分别出现，当前范围未检出同篇共现。")
    else:
        rows.append("概念覆盖不足，先用 | 补充同义词或扩大选篇范围。")
    rows.append(
        "仅作忽略大小写的字面匹配，不能证明研究空白或首次性。每类最多展示三篇。"
    )
    return "\n".join([*rows, *(line for sample in samples for line in sample)])
