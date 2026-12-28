"""离线研究角色的可复现决策，仅定位线索，不断言论文结论。"""

from __future__ import annotations

import re
from typing import Any

from papertrail.citations import compact_text

_FACT = re.compile(
    r"多少|几篇|何时|哪年|全称|缩写|作者是谁|\b(?:how many|when|who|abbreviat\w*)\b",
    re.I,
)
_REVIEW = re.compile(
    r"反证|反例|比较|对比|局限|是否|证据|争议|为什么|"
    r"\b(?:compare|why|evidence|limitations?|contradict\w*|counter\w*)\b",
    re.I,
)
_CAUTION = re.compile(
    r"未能|未见|无显著|下降|失败|局限|不足|然而|限制|"
    r"\b(?:no|not|fails?|failed|limitations?|however|worse|decreased?)\b",
    re.I,
)


def roles_for(question: str, count: int) -> list[str]:
    """单篇事实问题只分配一次阅读，复杂问题保留反证。"""
    if count == 1 and _FACT.search(question) and not _REVIEW.search(question):
        return ["reader"]
    return ["reader", "counter"]


def _terms(text: str) -> list[str]:
    """保留专名和中文关键词，按出现顺序去重。"""
    terms = re.findall(r"[a-zA-Z0-9][\w-]{2,47}|[\u4e00-\u9fff]{2,12}", text)
    skip = {"how", "does", "the", "and", "what", "are", "did", "this", "many"}
    return list(dict.fromkeys(t for t in terms if t.lower() not in skip))


def local_decision(view: dict[str, Any]) -> dict[str, Any]:
    """按角色和实际命中选择检索、补查或提交摘录。

    Parameters
    ----------
    view : dict
        仅含分配给该角色的本轮可见回执。

    Returns
    -------
    dict
        只读检索请求或候选摘录，不生成未经核对的断言。
    """
    question, role = view["question"], view["role"]
    counter = role == "counter"
    own = [r for r in view["receipts"] if r["role"] == role]
    items = [item for r in own for item in r["items"]]
    terms = _terms(question)
    anchors = " ".join(terms[:8]) or question[:250]
    if not own and view["can_search"]:
        query = question
        if counter:
            # 单上下文可据先前阅读中的专名定向复核，独立角色只见问题。
            prior = " ".join(
                item["text"] for r in view["receipts"] for item in r["items"]
            )
            names = [t for t in _terms(prior) if t.isupper() and t not in terms]
            query = f"{anchors} {' '.join(names[:2])} limitations failed 局限 下降"
        return {"action": "search", "query": compact_text(query)}

    candidates = []
    for item in items:
        text = compact_text(item["text"])
        marker = _CAUTION.search(text) if counter else None
        if len(text) < 8 or (counter and not marker):
            continue
        start = max(0, marker.start() - 95) if marker else 0
        candidates.append(
            {"chunk_id": item["chunk_id"], "quote": text[start : start + 280]}
        )
    if not candidates and view["can_search"]:
        # 空结果放宽检索；已有命中但缺少反证时，改查局限或消融。
        suffix = "ablation worse 不足" if items else "failure 失败" if counter else ""
        retry = compact_text(f"{' '.join(terms[:3]) or anchors} {suffix}")
        if retry not in {r["query"] for r in own}:
            return {"action": "search", "query": retry}
    return {"action": "stop", "citations": candidates[:3]}
