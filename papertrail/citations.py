"""结构化科研结论与可确定验证的原文引用检查。"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Citation(BaseModel):
    """描述一个可定位、可逐字核对的片段引用。"""

    model_config = ConfigDict(extra="forbid")
    chunk_id: str = Field(min_length=1, max_length=384)
    quote: str = Field(min_length=8, max_length=500)


class Claim(BaseModel):
    """将单个结论与一个或多个引用绑定。"""

    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=1500)
    section: str = Field(default="研究结论", max_length=60)
    citations: list[Citation] = Field(min_length=1, max_length=4)


class AnswerDraft(BaseModel):
    """约束模型输出，禁止把无引用文本直接当成最终答案。"""

    model_config = ConfigDict(extra="forbid")
    claims: list[Claim] = Field(default_factory=list, max_length=8)
    limitations: list[str] = Field(default_factory=list, max_length=10)


def compact_text(text: str) -> str:
    """仅规范化空白，避免 PDF 换行导致逐字引用检查误拒。"""
    return re.sub(r"\s+", " ", text).strip()


def validate_answer(
    draft: AnswerDraft,
    evidence: dict[str, dict[str, Any]],
    paper_ids: list[str] | None = None,
) -> dict[str, Any]:
    """丢弃来源或摘录不匹配的结论，并生成可读 Markdown。

    Parameters
    ----------
    draft : AnswerDraft
        云端模型生成的结构化结论。
    evidence : dict
        本次通过 MCP 实际取得的片段，按 chunk_id 索引。
    paper_ids : list[str] | None
        用户选择的论文范围。

    Returns
    -------
    dict
        校验状态、保留的结论、拒绝数量和 Markdown。

    Notes
    -----
    本检查证明出处存在、摘录匹配，不证明原文在语义上支持结论。
    """
    accepted: list[dict[str, Any]] = []
    rejected = 0
    for claim in draft.claims:
        valid = bool(compact_text(claim.text))
        for citation in claim.citations:
            passage = evidence.get(citation.chunk_id)
            if passage is None or (
                paper_ids is not None and passage["paper_id"] not in paper_ids
            ):
                valid = False
                break
            quote = compact_text(citation.quote)
            if len(quote) < 8 or quote not in compact_text(passage["text"]):
                valid = False
                break
        if valid:
            accepted.append(claim.model_dump())
        else:
            rejected += 1
    lines = []
    references: list[dict[str, Any]] = []
    reference_keys: dict[tuple[str, str], int] = {}
    current_section = ""
    for claim in accepted:
        if claim.get("section") != current_section:
            current_section = claim.get("section", "研究结论")
            lines.append("\n### " + current_section + "\n")
        indices = []
        for citation in claim["citations"]:
            key = (citation["chunk_id"], compact_text(citation["quote"]))
            if key not in reference_keys:
                number = len(references) + 1
                reference_keys[key] = number
                references.append(
                    {
                        **evidence[citation["chunk_id"]],
                        "id": number,
                        "quote": citation["quote"],
                        "evidence_level": evidence[citation["chunk_id"]].get(
                            "evidence_level", "fulltext"
                        ),
                    }
                )
            number = reference_keys[key]
            citation["reference_number"] = number
            indices.append(f"[{number}]")
        lines.append(f"- {claim['text']} {' '.join(indices)}")
    if not accepted:
        lines.append("未找到可以通过原文引用检查的结论，请补充论文或调整问题。")
    if references:
        lines.append("\n原文依据：")
        for index, passage in enumerate(references, start=1):
            title = compact_text(passage["title"])
            location = (
                f"PDF 第 {passage['page']} 页"
                if passage.get("page")
                else passage.get("location")
                or (
                    "在线摘要"
                    if passage.get("evidence_level") == "abstract"
                    else "文献元数据"
                )
            )
            lines.append(f"\n[{index}] {title}，{location}")
            lines.append(f"> {compact_text(passage['quote'])}")
            lines.append(f"\n片段：`{passage['chunk_id']}`")
    limitations = list(draft.limitations)
    if rejected:
        limitations.append(f"{rejected} 条结论因引用缺失或摘录不匹配被移除。")
    limitations.append("引用程序检查不替代对结论与证据关系的人工核验。")
    lines.append("\n限制：\n" + "\n".join(f"- {item}" for item in limitations))
    return {
        "status": "insufficient_evidence"
        if not accepted
        else ("partial" if rejected else "cited"),
        "claims": accepted,
        "references": references,
        "rejected_claims": rejected,
        "limitations": limitations,
        "markdown": "\n".join(lines),
    }
