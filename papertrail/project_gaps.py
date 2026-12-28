"""对当前可读范围按研究设计组合检查正文、附录和提及证据。"""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from textwrap import indent

from papertrail.project_reading import _UNSAFE
from papertrail.projects import ProjectStore

_AXES = ("数据集", "机制", "监督", "成本", "鲁棒性")
_HELP = (
    "用法：/project design-gaps 数据集 机制 [监督] [成本] [鲁棒性]\n"
    "各轴用逗号枚举，| 连接同义词，含空格加双引号。后三轴可填 任意。最多 24 格。\n"
    '例 /project design-gaps A,B M1,M2 有监督 "50 epochs" 噪声'
)
_APPENDIX = re.compile(
    r"(?im)^[ \t#]*(?:附录|补充材料|appendix|appendices|"
    r"supplementary (?:material|results|experiments))"
    r"(?:[ \t]*[A-Z0-9一二三四五六七八九]+)?(?:[ \t.:：-]+[^。！？.!?\n]{1,60})?[ \t]*$"
)
_SENTENCE = re.compile(r"[^\n]+?(?:[。！？!?；;]|\.(?=\s|$)|(?=\n|$))")
_PAIR_BOUNDARY = re.compile(
    r"[，,]\s*(?=(?:而|在|另|并在|我们|本文|对|we\b|while\b|whereas\b))|"
    r"以及在|而在|\b(?:while|whereas|and we|and evaluated)\b",
    re.I,
)
_ACTION = re.compile(
    r"(?:我们|本文|本研究|本工作).{0,100}(?:评估|测试|验证|训练|比较|运行|开展|实验|测得|取得|达到)|"
    r"实验(?:结果)?(?:表明|显示|采用|基于)|(?:准确率|精度|召回率|F1)(?:为|达到|为?[:：=])\s*\d|"
    r"\b(?:we|our (?:method|model|system|approach))\b.{0,120}?"
    r"\b(?:evaluat\w*|train\w*|test\w*|achiev\w*|obtain\w*|compar\w*|run|ran|report\w*)\b|"
    r"\bexperiments? (?:are|were|is|was) (?:based on|conducted|performed|run)|"
    r"\b(?:achieved|obtained|scored|yielded|reached) (?:an? )?(?:accuracy of )?\d",
    re.I,
)
_BLOCK = re.compile(
    r"未来|今后|计划|拟在|拟用|尚未|未(?:在|做|进行|开展|验证|测试|评估|实验|运行|采用|使用)|"
    r"不(?:做|在|进行|包括|含|使用|涉及)|没有|并非|假设|已有工作|相关工作|他人|是否|可能|"
    r"见附录|参见|详见|如需|如果|有待|建议|可考虑|"
    r"\b(?:no|not|never|without|instead of|future|will|could|would|may|might|if|"
    r"plan to|previous work|prior work|et al|related work|see appendix|propose to)\b",
    re.I,
)
_FACETS = (
    re.compile(
        r"半监督|弱监督|无监督|自监督|有监督|全监督|目标域标签|"
        r"\b(?:(?:semi|self|weakly|fully)[ -])?(?:un)?supervised\b",
        re.I,
    ),
    re.compile(
        r"\d+(?:\.\d+)?\s*(?:轮|步|小时|张卡|epochs?\b|steps?\b|"
        r"GPU[ -]hours?\b|GPUs?\b)",
        re.I,
    ),
    re.compile(
        r"噪声|遮挡|扰动|分布偏移|鲁棒性|跨域|"
        r"\b(?:noise|noisy|occlusion|perturbations?|domain shift|robustness)\b",
        re.I,
    ),
)


@dataclass(frozen=True)
class _Term:
    """轴上的一个取值及等价写法。"""

    label: str
    matcher: re.Pattern[str]


def _options(value: str, index: int) -> list[_Term | None]:
    """限制每轴取值和模式长度，所有输入作为字面量。"""
    if index >= 2 and value == "任意":
        return [None]
    choices = re.split("[,，]", value)
    if len(choices) > 8 or not value.isprintable():
        raise ValueError(_HELP)
    result: list[_Term | None] = []
    seen = set()
    for choice in choices:
        words = [word.strip() for word in choice.split("|")]
        if len(words) > 6:
            raise ValueError(_HELP)
        alternatives = []
        for word in words:
            if not 1 <= len(word) <= 80 or word == "任意" or word.casefold() in seen:
                raise ValueError(_HELP)
            seen.add(word.casefold())
            start = r"(?<![a-z0-9_])" if word[0].isascii() and word[0].isalnum() else ""
            if word.casefold() == "supervised":
                start += r"(?<!semi-)(?<!self-)(?<!semi )(?<!self )"
            end = r"(?![a-z0-9_])" if word[-1].isascii() and word[-1].isalnum() else ""
            alternatives.append(start + re.escape(word) + end)
        result.append(_Term(choice, re.compile("|".join(alternatives), re.I)))
    return result


@dataclass(frozen=True)
class _Source:
    """定位到唯一段落的逐字选区。"""

    paper: str
    chunk: str
    page: int
    number: int
    start: int
    quote: str
    heading: str = ""

    def display(self, kind: str) -> str:
        """长段只展示两端，精读命令保留完整区间。"""
        span = f"{self.start}:{self.start + len(self.quote)}"
        sample = (
            self.quote
            if len(self.quote) <= 512
            else self.quote[:245] + "…（中略）…" + self.quote[-245:]
        )
        return (
            f"【{kind}】{self.paper} · 页 {self.page} · {self.chunk} · 字符 {span}\n"
            + indent(sample, "│ ")
            + f"\n/project study {self.paper} {self.number} 复现 {span}"
            + self.heading
        )


@dataclass
class _Cell:
    """同一组合按篇去重，正文与附录各保留一次。"""

    axes: tuple[_Term | None, ...]
    body: dict[str, _Source] = field(default_factory=dict)
    appendix: dict[str, _Source] = field(default_factory=dict)
    mentions: dict[str, _Source] = field(default_factory=dict)

    def collect(
        self,
        source: _Source,
        positions: dict[_Term, re.Match[str]],
        appendix: int | None,
    ) -> None:
        """同段先记录提及，只升级到条件在同句内明确对应的实验候选。"""
        terms = [term for term in self.axes if term]
        if any(term not in positions for term in terms):
            return
        start = max(0, min(positions[t].start() for t in terms) - 80)
        end = max(positions[t].end() for t in terms) + 80
        self.mentions.setdefault(
            source.paper,
            _Source(
                source.paper,
                source.chunk,
                source.page,
                source.number,
                start,
                source.quote[start:end],
            ),
        )
        for match in _SENTENCE.finditer(source.quote):
            sentence = match[0].strip()
            if (
                not 4 <= len(sentence) <= 512
                or sentence.endswith(("?", "？"))
                or _BLOCK.search(sentence)
            ):
                continue
            clause = next(
                (
                    part.strip()
                    for part in _PAIR_BOUNDARY.split(sentence)
                    if _ACTION.search(part)
                    and all(term.matcher.search(part) for term in terms)
                ),
                "",
            )
            if not clause:
                continue
            begin = match.start() + match[0].index(clause)
            bucket = (
                self.appendix
                if appendix is not None and begin >= appendix
                else self.body
            )
            bucket.setdefault(
                source.paper,
                _Source(
                    source.paper,
                    source.chunk,
                    source.page,
                    source.number,
                    begin,
                    clause,
                    source.heading if bucket is self.appendix else "",
                ),
            )

    def render(self, partial: bool, terms_seen: set[_Term]) -> list[str]:
        """限定证据强度，空格不推断全球研究空白。"""
        papers = set(self.body) | set(self.appendix)
        mention_only = set(self.mentions) - papers
        labels = " · ".join(
            f"{axis} {term.label if term else '任意'}"
            for axis, term in zip(_AXES, self.axes, strict=True)
        )
        if papers:
            status = (
                "少量工作（本地 1–2 篇）" if len(papers) <= 2 else "已有多篇工作候选"
            )
        elif self.mentions:
            status = "同段提及，实验关系证据不足"
        elif partial or any(t not in terms_seen for t in self.axes if t):
            status = "未知，证据不足（可读范围或轴词覆盖不全）"
        else:
            status = "本地未见该组合的同段证据，待查全文与外部来源"
        lines = [
            labels,
            f"{status} · 实验候选 {len(papers)} 篇"
            f"（正文 {len(self.body)}，附录 {len(self.appendix)}）"
            f" · 仅提及 {len(mention_only)} 篇",
        ]
        for kind, items in (
            ("正文实验候选", self.body),
            ("附录实验候选", self.appendix),
            ("同段提及", self.mentions),
        ):
            shown = 0
            for paper, source in items.items():
                if kind == "同段提及" and paper in papers:
                    continue
                lines.append(source.display(kind))
                if kind != "同段提及":
                    values = []
                    for axis, term, pattern in zip(
                        _AXES[2:], self.axes[2:], _FACETS, strict=True
                    ):
                        found = (term.matcher if term else pattern).search(source.quote)
                        values.append(f"{axis} {found[0] if found else '未知'}")
                    lines.append("同句条件线索 · " + " · ".join(values))
                    if any(v.endswith(" 未知") for v in values):
                        lines.append(
                            "设计条件未齐，先查实验设置与附录，暂缓充分性判断。"
                        )
                    else:
                        lines.append("三项均有线索，仍需核对对照组是否同预算同划分。")
                shown += 1
                if shown >= 2:
                    break
        return lines


def _scan(
    path: Path, allowed: list[str] | None, cells: list[_Cell]
) -> tuple[int, int, set[_Term]]:
    """在授权 SQL 内读取原文，附录状态只在同篇内从独立标题开始。"""
    if allowed == []:
        return 0, 0, set()
    terms = {term for cell in cells for term in cell.axes if term}
    seen: set[_Term] = set()
    readable = set()
    indexed = set()
    where = (
        ""
        if allowed is None
        else " WHERE c.paper_id IN (" + ",".join("?" for _ in allowed) + ")"
    )
    try:
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            db.execute("BEGIN")
            indexed.update(
                row[0]
                for row in db.execute(
                    "SELECT c.paper_id FROM papers c" + where, allowed or []
                )
            )
            rows = db.execute(
                """SELECT c.paper_id,c.chunk_id,c.page,c.text FROM passages c
                   JOIN papers p USING(paper_id)"""
                + where
                + " ORDER BY c.paper_id,c.page,c.chunk_id",
                allowed or [],
            )
            previous = None
            heading_command = ""
            number = 0
            for paper, chunk, page, text in rows:
                if (
                    not isinstance(paper, str)
                    or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", paper)
                    or paper == "open"
                    or not isinstance(chunk, str)
                    or not chunk.strip()
                    or not chunk.isprintable()
                    or type(page) is not int
                    or page < 0
                    or not isinstance(text, str)
                    or _UNSAFE.search(text)
                ):
                    raise ValueError("片段定位或原文异常，无法核查范围。")
                if previous != paper:
                    previous = paper
                    number = 0
                    heading_command = ""
                number += 1
                if not text.strip():
                    continue
                readable.add(paper)
                boundary = 0 if heading_command else None
                if heading := _APPENDIX.search(text):
                    boundary = heading.end()
                    heading_command = (
                        f"\n附录标题回读 · {chunk}\n/project study {paper} {number} "
                        f"复现 {heading.start()}:{heading.end()}"
                    )
                positions = {
                    term: m for term in terms if (m := term.matcher.search(text))
                }
                seen.update(positions)
                if len(positions) < 2:
                    continue
                source = _Source(paper, chunk, page, number, 0, text, heading_command)
                for cell in cells:
                    cell.collect(source, positions, boundary)
    except sqlite3.Error as exc:
        raise ValueError("本地文献库不可读，无法核查研究设计。") from exc
    total = indexed if allowed is None else set(allowed)
    return len(readable), len(total - readable), seen


def design_gaps_command(
    store: ProjectStore, thread_id: str, args: list[str], allowed: list[str] | None
) -> str:
    """列出各设计格的实验依据、未覆盖组合和未知条件。

    Parameters
    ----------
    store, thread_id
        项目库和已绑定会话。
    args
        design-gaps 后依次给出数据集、机制、监督、成本和鲁棒性。
    allowed
        当前授权论文。空列表不读库，None 表示不限定。

    Returns
    -------
    str
        每格分开统计正文、附录和仅提及论文，提供原文回读入口。
    """
    if not store.current(thread_id):
        raise ValueError("请先绑定研究项目。")
    if args == ["design-gaps"]:
        return _HELP
    if not 3 <= len(args) <= 6 or args[0] != "design-gaps":
        raise ValueError(_HELP)
    axes = [
        _options(value, i)
        for i, value in enumerate(args[1:] + ["任意"] * (6 - len(args)))
    ]
    cells = []
    for choices in product(*axes):
        if len(cells) >= 24:
            raise ValueError(_HELP)
        words = [w.strip().casefold() for t in choices if t for w in t.label.split("|")]
        if len(set(words)) != len(words):
            raise ValueError("不同设计轴不能使用相同关键词。")
        cells.append(_Cell(choices))
    count, missing, seen = _scan(
        store.path.with_name("library.sqlite3"), allowed, cells
    )
    lines = [
        f"研究设计矩阵 · 授权可读 {count} 篇 · 缺文 {missing} 篇 · {len(cells)} 格",
        "外部检索未执行，不能记为外部检索未见。按论文编号计，正文与附录可重合。",
        "每类最多展示两篇。请核对对照、种子、指标和样本量，不能据此认定首创。",
    ]
    if not count:
        return "\n".join([*lines, "未知，证据不足。当前范围没有可读片段。"])
    for cell in cells:
        lines.extend(cell.render(bool(missing), seen))
    return "\n".join(lines)
