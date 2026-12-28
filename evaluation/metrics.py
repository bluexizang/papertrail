"""离线评测指标：稳定文本锚点、多证据匹配和缺失值语义。"""

from __future__ import annotations

import math
import re
from typing import Any


def normalized(text: str) -> str:
    """仅合并空白，保留数字、符号和大小写的证据语义。"""
    return re.sub(r"\s+", " ", text).strip()


def retrieval_scores(
    gold: list[dict[str, Any]],
    matches: list[dict[str, Any]],
    k: int,
    relevant_count: int | None = None,
) -> dict[str, float | int | None]:
    r"""按稳定原文锚点计分，一个命中可以覆盖多个不同证据。

    Notes
    -----
    :math:`R=|G_{hit}|/|G|`，:math:`P=|D_{relevant}|/k`；
    :math:`DCG=\sum_i rel_i/\log_2(i+1)`。
    nDCG 使用当前切分下全语料的相关片段数量形成理想排名；未知时不报分。
    无答案题的检索召回指标不适用；返回片段本身不证明模型幻觉。
    """
    if not gold:
        return {
            "recall": None,
            "precision": None,
            "hit": None,
            "mrr": None,
            "ndcg": None,
            "all_evidence": None,
            "first_rank": None,
        }
    covered: set[int] = set()
    relevant = 0
    first = None
    dcg = 0.0
    for rank, match in enumerate(matches[:k], 1):
        indices = {
            i
            for i, item in enumerate(gold)
            if item["paper_id"] == match["paper_id"]
            and normalized(item["text"]) in normalized(match["text"])
        }
        if indices:
            relevant += 1
            first = first or rank
        dcg += bool(indices) / math.log2(rank + 1)
        covered |= indices
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, relevant_count or 0) + 1))
    return {
        "recall": len(covered) / len(gold),
        "precision": relevant / k,
        "hit": float(bool(covered)),
        "mrr": 1 / first if first else 0.0,
        "ndcg": dcg / ideal if ideal else None,
        "all_evidence": float(len(covered) == len(gold)),
        "first_rank": first,
    }


def mean_known(values: list[float | int | None]) -> float | None:
    """仅统计适用且已测量的数据，不把未知值补零。"""
    known = [x for x in values if x is not None]
    return sum(known) / len(known) if known else None


def percentile(values: list[float], quantile: float) -> float | None:
    """用线性插值计算分位数，空数据返回未知。"""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)
