"""结构化科研结论与可确定验证的原文引用检查。"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from papertrail.fact_conflicts import detect_fact_conflict


class Citation(BaseModel):
    """描述一个可定位、可逐字核对的片段引用。"""

    model_config = ConfigDict(extra="forbid")
    chunk_id: str = Field(min_length=1, max_length=384)
    quote: str = Field(
        default="",
        max_length=500,
        description="文本证据填写逐字摘录；PDF 页面图片可留空。",
    )


class Claim(BaseModel):
    """将单个结论与一个或多个引用绑定。"""

    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=1500)
    section: str = Field(default="研究结论", max_length=60)
    citations: list[Citation] = Field(min_length=1, max_length=4)


class AnswerDraft(BaseModel):
    """约束模型输出，禁止把无引用文本直接当成最终答案。"""

    model_config = ConfigDict(extra="forbid")
    claims: list[Claim] = Field(default_factory=list, max_length=24)
    limitations: list[str] = Field(default_factory=list, max_length=20)


def compact_text(text: str) -> str:
    """仅规范化空白，避免 PDF 换行导致逐字引用检查误拒。"""
    return re.sub(r"\s+", " ", text).strip()


def validate_answer(
    draft: AnswerDraft,
    evidence: dict[str, dict[str, Any]],
    paper_ids: list[str] | None = None,
) -> dict[str, Any]:
    """检查完整草稿；失败时返回原稿与问题，不生成删减后的回答。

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
        校验状态、完整结论、逐项问题及通过校验后的 Markdown。

    Notes
    -----
    核对出处与摘录，额外拒绝少量可明确判定的本地训练事实冲突。
    通过检查不能保证原文在语义上支持结论。
    """
    claims = [claim.model_dump() for claim in draft.claims]
    errors: list[dict[str, Any]] = []
    validation_details: list[dict[str, Any]] = []
    for claim_index, claim in enumerate(draft.claims):
        reasons: list[dict[str, Any]] = []

        def problem(reason: str, message: str, **details: Any) -> None:
            item = {
                "path": f"facts[{claim_index}]",
                "claim_index": claim_index,
                "claim_text": claim.text,
                "reason": reason,
                "message": message,
                **details,
            }
            reasons.append(item)
            errors.append(item)

        if not compact_text(claim.text):
            problem("empty_claim", "结论正文为空，请补充完整表述。")
        for citation_index, citation in enumerate(claim.citations):
            details = {
                "path": f"facts[{claim_index}].citations[{citation_index}]",
                "citation_index": citation_index,
                "chunk_id": citation.chunk_id,
                "quote": citation.quote,
            }
            passage = evidence.get(citation.chunk_id)
            if passage is None:
                problem(
                    "unknown_evidence",
                    "尚未取得此证据；请先调用检索或阅读工具，再使用真实 chunk_id。",
                    **details,
                )
                continue
            if paper_ids is not None and passage["paper_id"] not in paper_ids:
                problem(
                    "outside_scope",
                    "引用超出当前资料范围，请改用范围内来源。",
                    **details,
                )
                continue
            quote = compact_text(citation.quote)
            if passage.get("evidence_level") != "page_image" and (
                len(quote) < 8 or quote not in compact_text(passage["text"])
            ):
                problem(
                    "quote_mismatch",
                    "摘录过短、为空或并非该片段的逐字原文；请核对 read_evidence。",
                    evidence_excerpt=passage["text"][:600],
                    **details,
                )
        if not reasons and len(claim.citations) == 1:
            citation = claim.citations[0]
            passage = evidence[citation.chunk_id]
            if not passage.get("source_url") and passage.get("evidence_level") in (
                None,
                "text",
                "fulltext",
            ):
                conflict = detect_fact_conflict(
                    claim.text,
                    [citation.quote],
                    passage=passage["text"],
                    section=claim.section,
                )
                if conflict:
                    problem(**conflict, chunk_id=citation.chunk_id)
        validation_details.append(
            {
                "claim_index": claim_index,
                "claim": claim.model_dump(),
                "accepted": not reasons,
                "reasons": reasons,
            }
        )
    invalid = sum(not item["accepted"] for item in validation_details)
    if errors:
        return {
            "valid": False,
            "status": "needs_revision",
            "claims": claims,
            "references": [],
            "invalid_claims": invalid,
            "validation_details": validation_details,
            "validation_errors": errors,
            "limitations": list(draft.limitations),
            "markdown": "",
        }
    lines = []
    references: list[dict[str, Any]] = []
    reference_keys: dict[tuple[str, str], int] = {}
    current_section = ""
    for claim in claims:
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
    if not claims:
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
            if passage.get("evidence_level") == "page_image":
                lines.append("\n来源：PDF 页面图像")
            else:
                lines.append(f"> {compact_text(passage['quote'])}")
            lines.append(f"\n片段：`{passage['chunk_id']}`")
    limitations = list(draft.limitations)
    limitations.append("引用程序检查不替代对结论与证据关系的人工核验。")
    lines.append("\n限制：\n" + "\n".join(f"- {item}" for item in limitations))
    return {
        "status": "insufficient_evidence" if not claims else "cited",
        "valid": True,
        "claims": claims,
        "references": references,
        "invalid_claims": 0,
        "validation_details": validation_details,
        "validation_errors": [],
        "limitations": limitations,
        "markdown": "\n".join(lines),
    }
