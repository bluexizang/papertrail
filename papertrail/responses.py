"""区分可引用事实、分析、研究假设与澄清问题。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from papertrail.citations import AnswerDraft, Claim, compact_text, validate_answer
from papertrail.discussion_attribution import analysis_conflict
from papertrail.fact_conflicts import answer_conflict


class Analysis(BaseModel):
    """由已知证据出发的推论，不宣称已经证明。"""

    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=3000)
    basis: list[str] = Field(
        min_length=1,
        max_length=12,
        description="实际已取得的 chunk_id 列表，不能填写理由文字。",
    )


class Hypothesis(BaseModel):
    """待验证研究方案及最小实验和失败判据。"""

    model_config = ConfigDict(extra="forbid")
    idea: str = Field(min_length=1, max_length=3000)
    basis: list[str] = Field(
        default_factory=list,
        max_length=12,
        description=(
            "实际证据 chunk_id 列表；没有文献依据的讨论假设请用空数组 []，"
            "不得填写理由文字。"
        ),
    )
    experiment: str = Field(min_length=1, max_length=3000)
    failure_condition: str = Field(min_length=1, max_length=1500)


class Response(BaseModel):
    """模型可以自由交流，文献事实单独接受引用检查。"""

    model_config = ConfigDict(extra="forbid")
    message: str = Field(default="", max_length=200000)
    facts: list[Claim] = Field(default_factory=list, max_length=24)
    analyses: list[Analysis] = Field(default_factory=list, max_length=12)
    hypotheses: list[Hypothesis] = Field(default_factory=list, max_length=8)
    limitations: list[str] = Field(default_factory=list, max_length=20)


class AskUser(BaseModel):
    """缺少目标或关键信息时提出一个具体问题并等待。"""

    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=3000)
    reason: str = Field(default="", max_length=1500)
    options: list[str] = Field(default_factory=list, max_length=6)


def _message_conflict(
    draft: Response, evidence: dict[str, Any]
) -> dict[str, str] | None:
    """在事实出处校验通过后，仅对一条完整本地引文核对同一对象的正文。"""
    if not draft.message.strip() or len(draft.facts) != 1:
        return None
    fact = draft.facts[0]
    if len(fact.citations) != 1:
        return None
    citation = fact.citations[0]
    passage = evidence[citation.chunk_id]
    if (
        passage.get("source_url")
        or passage.get("evidence_level") not in (None, "text", "fulltext")
        or compact_text(citation.quote) != compact_text(passage["text"])
    ):
        return None
    if answer_conflict(
        draft.message, fact.text, passage=passage["text"], section=fact.section
    ):
        path = "message"
    elif answer_conflict(
        fact.text, draft.message, passage=passage["text"], section=fact.section
    ):
        path = "facts[0]"
    else:
        return None
    return {
        "path": path,
        "chunk_id": citation.chunk_id,
        "reason": "message_fact_conflict",
        "message": (
            f"自由正文“{draft.message.strip()}”与结构化事实“{fact.text.strip()}”冲突。"
            f"请对照原文核对 {path} 的数值，或补充区分实验条件的证据。"
        ),
    }


def render_response(
    draft: Response, evidence: dict[str, Any], paper_ids: list[str] | None
) -> dict[str, Any]:
    """校验事实出处和推论依据，输出统一的会话结果。"""
    allowed = (
        None
        if paper_ids is None
        else [
            *paper_ids,
            *[item["paper_id"] for item in evidence.values() if item.get("source_url")],
        ]
    )
    checked = validate_answer(
        AnswerDraft(claims=draft.facts, limitations=draft.limitations),
        evidence,
        allowed,
    )
    errors = checked["validation_errors"]
    if not errors and (conflict := _message_conflict(draft, evidence)):
        errors.append(conflict)
    if not any((draft.message.strip(), draft.facts, draft.analyses, draft.hypotheses)):
        errors.append(
            {"path": "response", "reason": "empty_answer", "message": "回答不能为空。"}
        )
    for kind in ("analyses", "hypotheses"):
        for index, item in enumerate(getattr(draft, kind)):
            for basis_index, identifier in enumerate(item.basis):
                passage = evidence.get(identifier)
                if passage is None or (
                    allowed is not None and passage["paper_id"] not in allowed
                ):
                    errors.append(
                        {
                            "path": f"{kind}[{index}].basis[{basis_index}]",
                            "chunk_id": identifier,
                            "reason": "unknown_evidence"
                            if passage is None
                            else "outside_scope",
                            "message": "依据必须是当前范围内已取得的真实 chunk_id；"
                            "请补查或调整表述。",
                        }
                    )
    if not errors and (conflict := analysis_conflict(draft, evidence)):
        errors.append(conflict)
    if errors:
        return {
            **checked,
            "valid": False,
            "status": "needs_revision",
            "kind": "draft",
            "draft": draft.model_dump(),
            "message": draft.message,
            "analyses": [item.model_dump() for item in draft.analyses],
            "hypotheses": [item.model_dump() for item in draft.hypotheses],
            "markdown": "",
        }
    lines = [draft.message] if draft.message else []
    if draft.facts:
        lines.append(checked["markdown"])
    for analysis in draft.analyses:
        lines.append(
            "\n### 分析（推论）\n"
            + analysis.text
            + "\n依据："
            + ", ".join(analysis.basis)
        )
    for hypothesis in draft.hypotheses:
        lines.append(
            "\n### 研究假设（待验证）\n"
            + hypothesis.idea
            + "\n最小实验："
            + hypothesis.experiment
            + "\n失败判据："
            + hypothesis.failure_condition
            + "\n依据："
            + (", ".join(hypothesis.basis) or "尚无文献依据")
        )
    if not draft.facts and draft.limitations:
        lines.append("\n局限：\n" + "\n".join(draft.limitations))
    return {
        **checked,
        "kind": "answer",
        "status": checked["status"] if draft.facts else "discussion",
        "message": draft.message,
        "analyses": [item.model_dump() for item in draft.analyses],
        "hypotheses": [item.model_dump() for item in draft.hypotheses],
        "markdown": "\n".join(lines),
    }
