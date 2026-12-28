"""限定在本次检索回执内的主张核对。"""

import hashlib
from collections.abc import Callable
from typing import Any, Literal

from pydantic import ConfigDict, Field

from papertrail.citations import Citation, compact_text

STANCE_LABELS = {
    "supports": "支持",
    "refutes": "反驳",
    "unclear": "不足以判断",
}


class Review(Citation):
    """模型针对指定主张提出的逐段判断。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    stance: Literal["supports", "refutes", "unclear"]
    reason: str = Field(min_length=1, max_length=300)


def passage_digest(passage: dict[str, Any]) -> str:
    """绑定论文和片段正文，拒绝同编号的后续内容替换。"""
    text = passage["paper_id"] + "\0" + compact_text(passage["text"])
    return hashlib.sha256(text.encode()).hexdigest()


def assess(
    task: dict[str, Any],
    review: Review,
    state: dict[str, Any],
    lookup: Callable[[str], dict[str, Any] | None] | None,
) -> dict[str, Any]:
    """验证回执、范围与摘录，保留模型解释，不推断语义正确性。"""
    if not task.get("claim") or task.get("summary"):
        raise ValueError("仅可核对未完成且已指定 claim 的反证任务。")
    key = review.chunk_id
    reviews = task.get("reviews", {})
    if key in reviews:
        raise ValueError("此片段已有判断，请勿重复提交。")
    if len(reviews) >= 24:
        raise ValueError("每项主张最多核对 24 个片段。")
    receipt = next(
        (r for r in reversed(task.get("receipts", [])) if key in r["chunk_ids"]),
        None,
    )
    if not receipt:
        raise ValueError("该片段不属于本项反证检索。")
    passage = state.get("evidence", {}).get(key)
    if passage is None and lookup:
        passage = lookup(key)
    scope = state["scope"]["paper_ids"]
    if not passage or (scope is not None and passage["paper_id"] not in scope):
        raise ValueError("本轮范围内无法找到对应证据。")
    digest = receipt.get("digests", {}).get(key)
    if not digest or digest != passage_digest(passage):
        raise ValueError("原文与检索回执不一致，请重新核对。")
    quote = compact_text(review.quote)
    if len(quote) < 8 or quote not in compact_text(passage["text"]):
        raise ValueError("请提供至少 8 个字符的逐字原文摘录。")
    item = {**review.model_dump(), "call_id": receipt["call_id"]}
    return {**task, "reviews": {**reviews, key: item}}


def review_counts(task: dict[str, Any]) -> dict[str, int]:
    """按唯一候选片段计数，未核对与无法判断分别保留。"""
    candidates = {c for r in task.get("receipts", []) for c in r["chunk_ids"]}
    reviewed = task.get("reviews", {})
    counts = {name: 0 for name in STANCE_LABELS}
    for item in reviewed.values():
        counts[item["stance"]] += 1
    return {"pending": len(candidates - reviewed.keys()), **counts}
