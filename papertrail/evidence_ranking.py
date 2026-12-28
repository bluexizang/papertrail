"""按单篇原始片段构建内存倒排表，返回可回读的片段编号。"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping

from papertrail.indexing import lexical_tokens

_VARIANTS = ("A", "B", "C", "D")
SELECTED = "B"
_STOP = frozenset(
    """
a an the and or as at by for from in into of on to with about over than
is are was were be being been does do did will have has had would could can should
how what which where when why who whose whom there here any some all most much many
their its it they them this that these those he she his her you your our we i
also both only if such each other based using used use describe described
""".split()
)
_QUANT = re.compile(
    r"\b(?:how many|how much|percent|percentage|number|amount|"
    r"size|ratio|rate|count|score)\b|多少|比例|数量",
    re.I,
)
_DIGIT = re.compile(r"\d")
_JOINER = re.compile(r"[-_]")


def _stem(word: str) -> str:
    """合并常见英文屈折词尾和复合词，不改写数字、中文和短缩写。"""
    if len(word) < 5 or not word.isascii() or not word.isalpha():
        return word
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    for suffix in ("ing", "ed", "ion", "e"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def _terms(text: str, variant: str) -> list[str]:
    """保留内容词，并统一文档与问题的归一化方式。"""
    words = []
    for token in lexical_tokens(text):
        for word in _JOINER.split(token):
            if word and word not in _STOP:
                words.append(word if variant == "A" else _stem(word))
    return words


class EvidenceRanker:
    r"""复用当前单篇的片段倒排表，无外部依赖服务。

    Parameters
    ----------
    parts : Mapping[str,str]
        已按论文顺序筛选的片段 ID 与原文。调用方负责限定在同一篇论文。
    variant : str
        默认采用开发组选定参数，显式版本只供对照。

    Notes
    -----
    设 \(N\) 为片段数，\(d_t\) 为包含词项 \(t\) 的段数，\(f_t\) 为
    段内频次。采用 \(w_t=\log(1+(N-d_t+0.5)/(d_t+0.5))\)，
    累加 \(w_t f_t(1+k)/(f_t+k(1-b+bL/\bar L))\)。
    C 和 D 额外按查询相邻词对的命中数加分，D 加入段序与数字线索。
    """

    def __init__(self, parts: Mapping[str, str], *, variant: str = SELECTED) -> None:
        if variant not in _VARIANTS:
            raise ValueError("未知的检索对照版本。")
        self.variant = variant
        self.ids: list[str] = []
        self.pairs: list[set[tuple[str, str]]] = []
        self.numeric: list[bool] = []
        self.postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        docs = []
        seen = set()
        for key, text in parts.items():
            normalized = " ".join(text.split())
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            terms = _terms(text, variant)
            self.ids.append(key)
            docs.append(Counter(terms))
            if variant == "D":
                self.numeric.append(bool(_DIGIT.search(text)))
            if variant in ("C", "D"):
                self.pairs.append(set(zip(terms, terms[1:])))
        count = len(docs)
        df = Counter(t for doc in docs for t in doc)
        mean = sum(sum(doc.values()) for doc in docs) / max(count, 1) or 1.0
        b = 0.38 if variant in ("C", "D") else 0.75
        k = 1.2
        idf = {t: math.log1p((count - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        for i, doc in enumerate(docs):
            norm = k * (1 - b + b * sum(doc.values()) / mean)
            for term, freq in doc.items():
                self.postings[term].append(
                    (i, idf[term] * freq * (1 + k) / (freq + norm))
                )

    def rank(self, query: str, top_k: int = 5) -> list[str]:
        """按词项得分降序、原文次序升序返回，零匹配时不凑数。"""
        if not 1 <= top_k <= 8 or not query.strip() or len(query) > 2000:
            raise ValueError("问题须为 1 至 2000 字符，片段上限为 1 至 8。")
        terms = _terms(query, self.variant)[:40]
        scores: dict[int, float] = defaultdict(float)
        for term in dict.fromkeys(terms):
            for index, weight in self.postings.get(term, ()):
                scores[index] += weight
        if self.pairs:
            pairs = set(zip(terms, terms[1:]))
            quantitative = bool(_QUANT.search(query))
            for i in scores:
                scores[i] += 1.5 * len(pairs & self.pairs[i])
                if self.variant == "D":
                    scores[i] += 1.25 / math.sqrt(1 + i) + 0.65 * (
                        quantitative and self.numeric[i]
                    )
        return [
            self.ids[i] for i in sorted(scores, key=lambda i: (-scores[i], i))[:top_k]
        ]


def rank_evidence(query: str, parts: Mapping[str, str], top_k: int = 5) -> list[str]:
    """根据获准的单篇原文排序，反复提问时可复用 EvidenceRanker。"""
    return EvidenceRanker(parts).rank(query, top_k)
