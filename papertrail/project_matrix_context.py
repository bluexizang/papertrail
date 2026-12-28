"""只在用户请求时从矩阵单格的同一索引快照生成复核提示。"""

from __future__ import annotations

import re
import shlex
from typing import Any

from papertrail import project_matrix_auto as extractor
from papertrail import project_reading as reading

Row = dict[str, Any]
Span = tuple[int, int, int]
_TIME = re.compile(r"\bafter\s+\d{1,7}\s+epochs?\b|(?<!\d)\d{1,7}\s*轮后", re.I)
_MODELS = re.compile(
    r"\b(?:two|three|multiple) (?:types of )?models\b|"
    r"\bjointly train(?:ed|ing)?\b|联合训练|两类模型",
    re.I,
)
_CUES = (
    ("报告时点可能不同于总轮数", _TIME),
    ("核对停止条件适用于哪个模型", extractor._STOP_RULE),
    ("核对轮数是否适用于所有模型", _MODELS),
)
_LIMIT = 200_000


def check_source(paper: str, passages: list[Row]) -> None:
    """按精读入口的约束检查同一快照，避免再次开库读到不同版本。"""
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", paper):
        raise ValueError("论文编号无效。")
    if len(passages) > 4096:
        raise ValueError("超出单格上下文的片段上限，请查看普通单格详情。")
    size = 0
    seen: set[str] = set()
    for row in passages:
        chunk, text = row["chunk_id"], row["text"]
        if (
            row["paper_id"] != paper
            or type(row["page"]) is not int
            or row["page"] < 0
            or not isinstance(chunk, str)
            or not chunk.strip()
            or len(chunk) > 256
            or not chunk.isprintable()
            or chunk in seen
            or not isinstance(text, str)
            or not isinstance(row["title"], str)
        ):
            raise ValueError("入库片段定位或文本异常，无法精读。")
        seen.add(chunk)
        size += len(text) + len(row["title"])
        if size > 1_000_000:
            raise ValueError("超出单格上下文的字符上限，请查看普通单格详情。")
        if reading._UNSAFE.search(text):
            raise ValueError("入库片段含控制符，无法精读。")


def _hints(passages: list[Row], cell: Row) -> tuple[dict[str, Span], bool]:
    """只补充机器整句依据以外的原句，每类最多一条。"""
    found: dict[str, Span] = {}
    if cell["status"] == "conflict":
        return found, False
    occupied = {(h["chunk_id"], h["start"], h["end"]) for h in cell["evidence"]}
    cues = _CUES if cell["status"] == "found" else _CUES[:1]
    remaining = _LIMIT
    for number, row in enumerate(passages, 1):
        text = row["text"]
        clipped = len(text) > remaining
        # 扫描截断时不把残句当成完整陈述，保留下一字符供句点前瞻。
        scan = text[: remaining + 1] if clipped else text + "\n"
        pos = 0
        for match in extractor._SENTENCE.finditer(scan):
            if match.start() >= remaining and clipped:
                break
            quote = text[pos : match.start()].strip()
            start = text.find(quote, pos, match.start())
            pos = match.end()
            end = start + len(quote)
            if (
                not quote
                or len(quote) > 1200
                or (row["chunk_id"], start, end) in occupied
                or match[0][0] in "?？"
                or quote.endswith(("吗", "么"))
                or quote.count("|") >= 2
                or extractor._OTHER.search(quote)
            ):
                continue
            for label, pattern in cues:
                if pattern.search(quote):
                    found.setdefault(label, (number, start, end))
                    if len(found) == len(cues):
                        return found, False
                    break
        if clipped:
            return found, True
        remaining -= len(text)
    return found, False


def _preview(text: str) -> str:
    """限制终端单行长度，精读命令仍指向完整原句。"""
    safe = "".join(c if c.isprintable() else " " for c in text[:140])
    return safe + ("…" if len(text) > 140 else "")


def render_context(
    key: tuple[str, str, str],
    thread: str,
    passages: list[Row],
    cell: Row,
    state: str,
    value: str,
    page: int,
    per_page: int,
) -> str:
    """显示当前机器依据与独立的复核线索，不修改人工版本。

    Parameters
    ----------
    key, thread
        已授权的项目、论文、字段与绑定会话。
    passages, cell
        已检查的有序索引快照与同版本机器结果。
    state, value
        按普通详情规则解析的当前状态和显示值。
    page, per_page
        与普通详情一致的机器依据页码和每页条数。

    Returns
    -------
    str
        带版本校验的精读命令和限长原文预览。
    """
    project, paper, field = key
    hits = cell["evidence"]
    index = (page - 1) * per_page
    if index and index >= len(hits):
        raise ValueError("证据页码超出范围。")
    positions = {row["chunk_id"]: n for n, row in enumerate(passages, 1)}
    version = reading._hash([project, thread, passages])
    header = f"{paper} · {field} · {state}"
    display = _preview(value) or "—"
    lines = [f"{header} · {display}"]
    if len(lines[0]) > 256:
        lines = [header, "当前值 · " + display]
    lines.append(
        f"机器提取 {cell['status']} · 依据 {len(hits)} 条 · 第 {page} 页"
        "（本页相同区间合并）"
    )

    def append(label: str, span: Span) -> None:
        """按原字符区间生成预览和可复验命令。"""
        number, start, end = span
        row = passages[number - 1]
        lines.extend(
            [
                f"{label} · 页 {row['page']} · 片段 {number} [{start},{end})",
                "│ " + _preview(row["text"][start:end]),
                reading.selection_command(version, paper, number, start, end, "复现"),
            ]
        )

    grouped: dict[Span, list[str]] = {}
    for hit in hits[index : index + per_page]:
        span = (positions[hit["chunk_id"]], hit["start"], hit["end"])
        label = _preview(hit.get("value") or "原文")
        if hit.get("role") == "待复核设置":
            label = "待复核设置 · " + label
        grouped.setdefault(span, []).append(label)
    for span, labels in grouped.items():
        append("机器依据 · " + _preview(" / ".join(labels)), span)
    if index + per_page < len(hits):
        lines.append(
            shlex.join(
                ["/project", "matrix-cell", paper, field, str(page + 1), "--context"]
            )
        )
    if not index:
        lines.append("以下仅供核对，不参与填值。请区分模型、训练阶段和报告时点。")
        if cell["status"] == "conflict":
            lines.append("请逐项回读上方冲突依据，不按数值大小或出现顺序取舍。")
        else:
            hints, clipped = _hints(passages, cell)
            for label, span in hints.items():
                append(label, span)
            if not hints:
                lines.append("未找到额外线索，不能据此断言论文未报告。")
            if clipped:
                lines.append("线索仅扫描前 20 万字符内的完整句。")
    lines.append(shlex.join(["/project", "matrix-cell", paper, field, str(page)]))
    return "\n".join(lines)
