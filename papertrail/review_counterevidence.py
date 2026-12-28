"""在单篇已授权索引内按正文线索划分候选，不共享角色回执或结论。"""

from __future__ import annotations

import re
from collections.abc import Mapping
from copy import copy

from papertrail.evidence_ranking import EvidenceRanker, _terms
from papertrail.review_policy import _CAUTION

_NAME = re.compile(r"\b[A-Z][a-zA-Z0-9-]{2,}\b")


class CounterIndex:
    """构建仅供显式 team 实验选用的单篇反查分区。

    Parameters
    ----------
    paper_id, parts
        调用方已授权的单篇编号与片段原文。与普通索引一样只接收正文。

    Notes
    -----
    标记在建索引时计算，查询只查倒排表。反查提示词不是反驳判定。
    """

    def __init__(self, paper_id: str, parts: Mapping[str, str]) -> None:
        self.paper_id = paper_id
        self._parts = dict(parts)
        self._index = EvidenceRanker(self._parts, variant="B")
        self._marked = {
            i
            for i, key in enumerate(self._index.ids)
            if _CAUTION.search(self._parts[key])
        }

    def _matches(self, words: list[str]) -> set[int]:
        """取得至少命中一个指定内容词的原段编号。"""
        return {i for word in words for i, _ in self._index.postings.get(word, ())}

    async def select(
        self,
        question: str,
        query: str,
        role: str,
        top_k: int,
        *,
        paired: bool,
        seen: set[str],
    ) -> list[dict[str, str]]:
        """按角色先过滤再排序，保留全篇词频和原始权重。

        Parameters
        ----------
        question, query
            原始问题和本次检索请求。
        role, paired, seen
            角色、是否双角色、该角色已回读的编号。
        top_k
            本次允许返回的片段数。

        Returns
        -------
        list
            仅返回分给本角色的候选，字符上限仍由协调器执行。
        """
        index = self._index
        if paired:
            eligible = self._matches(_terms(question, "B")[:40])
            # 非句首大写词是较弱的实体线索，避免仅由 improve 等谓词搭桥。
            names = [
                m.group()
                for m in _NAME.finditer(question)
                if m.start() or m.group().isupper()
            ]
            terms = _terms(" ".join(names), "B")[:40]
            if terms:
                eligible &= self._matches(terms)
            if role == "counter":
                eligible &= self._marked
            else:
                eligible -= self._marked
            index = copy(self._index)
            index.postings = {
                word: [
                    (i, w)
                    for i, w in self._index.postings.get(word, ())
                    if i in eligible and index.ids[i] not in seen
                ]
                for word in set(_terms(query, "B")[:40])
            }
        return [
            {"paper_id": self.paper_id, "chunk_id": key, "text": self._parts[key]}
            for key in index.rank(query, top_k)
        ]
