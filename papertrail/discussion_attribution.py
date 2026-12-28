"""区分无绑定的数值陈述与能由一条分析依据直接核对的划分归属。"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from papertrail.statement_values import _parse, score_conflict

if TYPE_CHECKING:
    from papertrail.responses import Response

_REPORT = re.compile(
    r"^(?:(?:原文|论文|文中)(?:报告|指出|显示)[：:]|The paper reports that )\s*"
)


def _statement(text: str) -> str:
    """只去除明确复述引导语和末尾句号，保留否定、条件和疑问。"""
    if len(text) > 1500:
        return ""
    value = _REPORT.sub("", " ".join(text.split()), count=1)
    return re.sub(r"[。.]$", "", value)


def unbound_split_note(text: str) -> str | None:
    """仅为单句划分结果提醒补出处，句末单个数字脚注不提供引用绑定。"""
    if len(text) > 1500:
        return None
    sentence = re.sub(r"\[[1-9][0-9]{0,3}\](?=[。.]?$)", "", text.strip())
    score = _parse(_statement(sentence).rstrip())
    if score and score.split:
        start = len(text) - len(text.lstrip()) + 1
        return (
            f"未绑定出处 · 正文字符 {start} 起 · "
            f"{score.subject} 的 {score.metric} 无法核实划分归属。"
            "若为论文结果，请在事实中列出对应划分的原文摘录。"
        )
    return None


def analysis_conflict(
    draft: Response, evidence: dict[str, Any]
) -> dict[str, str] | None:
    """仅核对独立分析中对单一已授权本地文字片段的完整复述。

    Parameters
    ----------
    draft
        已通过依据存在性和范围检查的答复。其他字段可能声明假设或修正。
    evidence
        核验节点传入的可见证据，只使用该分析明确选择的一个片段。

    Returns
    -------
    dict or None
        可定位到分析字段和依据的冲突。返回空值不表示结论已证实。
    """
    if (
        len(draft.analyses) != 1
        or draft.message.strip()
        or draft.facts
        or draft.hypotheses
        or draft.limitations
    ):
        return None
    analysis = draft.analyses[0]
    if len(analysis.basis) != 1:
        return None
    key = analysis.basis[0]
    passage = evidence[key]
    source = passage.get("text")
    if (
        passage.get("source_url")
        or passage.get("truncated")
        or passage.get("evidence_level") not in (None, "text", "fulltext")
        or not isinstance(source, str)
        or len(source) > 1500
    ):
        return None
    sentence = re.sub(r"[。.]$", "", " ".join(source.split()))
    conflict = score_conflict(_statement(analysis.text), sentence)
    if not conflict or conflict["reason"] != "f1_split_conflict":
        return None
    return {
        "reason": "analysis_f1_split_conflict",
        "path": "analyses[0].text",
        "chunk_id": key,
        "message": f"分析与依据 [{key}] 的划分冲突。{conflict['message']}",
    }
