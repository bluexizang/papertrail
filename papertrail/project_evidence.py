"""按授权单篇对问题排序，逐条输出可重新验证的精读位置。"""

from __future__ import annotations

import threading
from collections import OrderedDict

from papertrail.evidence_ranking import EvidenceRanker
from papertrail.project_reading import (
    Row,
    _hash,
    _quote,
    reading_passages,
    selection_command,
)
from papertrail.projects import ProjectStore

_USAGE = (
    "/project evidence 论文ID 问题\n"
    "例：/project evidence paper1 How many epochs did the model train?\n"
    "按原文词项排序，最多五段。中英文跨语言改写可能漏检。"
)
_MAX_ENTRIES = 6
_MAX_CHARACTERS = 250_000
_LOCK = threading.Lock()
_CACHE: OrderedDict[str, tuple[str, EvidenceRanker]] = OrderedDict()


def _index(key: str, fingerprint: str, rows: list[Row]) -> EvidenceRanker:
    """复用相同会话、范围和材料版本的倒排表，缓存不保存整段原文或问题。"""
    with _LOCK:
        cache = _CACHE.get(key)
        if cache is not None and cache[0] == fingerprint:
            _CACHE.move_to_end(key)
            return cache[1]
        _CACHE.pop(key, None)
    parts = {row["chunk_id"]: row["text"] for row in rows}
    index = EvidenceRanker(parts)
    if sum(map(len, parts.values())) <= _MAX_CHARACTERS:
        with _LOCK:
            _CACHE[key] = (fingerprint, index)
            _CACHE.move_to_end(key)
            while len(_CACHE) > _MAX_ENTRIES:
                _CACHE.popitem(last=False)
    return index


def evidence_command(
    store: ProjectStore, thread_id: str, args: list[str], allowed: list[str] | None
) -> str:
    """从一篇获准的论文中返回问题相关原段，不生成答案或保存摘录。

    Parameters
    ----------
    store, thread_id
        当前项目库和已绑定的会话。
    args
        命令、论文编号及完整问题，问题内允许英文撇号和空格。
    allowed
        当前允许阅读的论文。空列表禁止读取，None 代表未指定范围。

    Returns
    -------
    str
        带原文、真实位置及版本定位码的候选。空结果不推断论文未报告。
    """
    project = store.current(thread_id)
    if not project:
        raise ValueError("请先绑定研究项目。")
    if args in (["evidence"], ["evidence", "--help"]):
        return _USAGE
    if len(args) != 3 or args[0] != "evidence":
        raise ValueError(_USAGE)
    _, paper, question = args
    question = question.strip()
    if not 1 <= len(question) <= 2000 or not question.isprintable():
        raise ValueError("问题须为 1 至 2000 个可打印字符。")
    rows = reading_passages(store, paper, allowed)
    if not rows:
        return "当前范围内没有可读片段，请核对论文编号和入库状态。"
    key = _hash([str(store.path.resolve()), project["id"], thread_id, paper])
    version = _hash([project["id"], thread_id, rows])
    scope = sorted(set(allowed)) if allowed is not None else None
    index = _index(key, _hash([version, scope]), rows)
    selected = index.rank(question, top_k=5)
    if not selected:
        return "没有匹配词项。可改用原文中的术语，不能据此断言论文未报告。"
    numbers = {row["chunk_id"]: pos for pos, row in enumerate(rows, 1)}
    blocks = [f"论文 {paper} · 证据候选 {len(selected)} 段 · 仅本机索引，相关性待核对"]
    for rank, identifier in enumerate(selected, 1):
        number = numbers[identifier]
        row = rows[number - 1]
        end = len(row["text"])
        excerpt = _quote(row, number, 0, end)
        command = selection_command(version, paper, number, 0, end, "批判")
        blocks.append(f"候选 {rank} · {excerpt}\n{command}")
    return "\n\n".join(blocks)
