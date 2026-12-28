"""从当前轮次的既有答复和校验记录生成本地审查视图。"""

from __future__ import annotations

from collections import Counter
from typing import Any

from papertrail.citations import compact_text
from papertrail.claim_alignment import unbound_notes
from papertrail.claim_review import STANCE_LABELS
from papertrail.discussion_attribution import unbound_split_note
from papertrail.statement_review import statement_warnings


def _fact(
    claim: dict[str, Any],
    references: dict[int, dict[str, Any]],
    accepted: bool,
) -> tuple[str, list[str]]:
    """按编号、片段和摘录复核已交付事实，不以引用数量替代核对。"""
    details = []
    quotes = []
    images = 0
    missing = False
    for citation in claim.get("citations", []):
        chunk = citation["chunk_id"]
        ref = references.get(citation.get("reference_number"))
        quote = compact_text(citation.get("quote", ""))
        if not ref or ref.get("chunk_id") != chunk:
            details.append(f"[{chunk}] 未确认出处 · {quote}")
            missing = True
            continue
        location = f"[{chunk}] {ref.get('title', '')} · 页 {ref.get('page') or '未知'}"
        if ref.get("evidence_level") == "page_image":
            images += 1
            details.append(location + " · 图像仅定位，需看原图")
        elif (
            len(quote) < 8
            or quote != compact_text(ref.get("quote", ""))
            or quote not in compact_text(ref.get("text", ""))
        ):
            missing = True
            details.append(location + " · 摘录不匹配")
        else:
            quotes.append(quote)
            details.append(f"{location}\n  原文 · {quote}")
    if not accepted or missing or not (quotes or images):
        return "待核对", details
    if images:
        return "含图像", details
    details.extend("复核提示 · " + w for w in statement_warnings(claim["text"], quotes))
    return "摘录匹配", details


def _lines(
    data: dict[str, Any],
    completed: bool,
    errors: list[dict[str, Any]],
    plan: dict[str, Any],
) -> dict[str, tuple[str, str, list[str]]]:
    """按回答字段生成稳定的回查编号。"""
    entries = {}
    refs = {r["id"]: r for r in data.get("references", [])}
    message = data.get("message", "")
    if message.strip():
        note = unbound_split_note(message)
        entries["M1"] = (
            "自由正文未逐句核对",
            message,
            [note] if note else unbound_notes(message),
        )
    for index, claim in enumerate(data.get("claims" if completed else "facts", [])):
        label, details = _fact(claim, refs, completed)
        if completed and label != "待核对":
            cited = {c["chunk_id"] for c in claim["citations"]}
            for task in plan.values():
                for chunk, review in task.get("reviews", {}).items():
                    if chunk not in cited:
                        continue
                    stance = STANCE_LABELS[review["stance"]]
                    details.append(
                        f"同片段模型判断 [{chunk}] · 对计划主张“{task['claim']}”"
                        f"标为{stance} · {review['reason']}（请另核对本句）"
                    )
        entries[f"F{index + 1}"] = (label, claim["text"], details)
    for field, prefix in (("analyses", "A"), ("hypotheses", "H")):
        for index, item in enumerate(data.get(field, [])):
            basis = item.get("basis", [])
            status = "已列依据" if basis else "未列依据"
            if not completed and basis:
                status = "依据待核对"
            text = item["text"] if prefix == "A" else item["idea"]
            notes = ["依据 · " + "、".join(basis)] if basis else []
            if prefix == "A":
                notes.extend(
                    error["message"]
                    for error in errors
                    if error.get("reason") == "analysis_f1_split_conflict"
                    and error.get("path") == f"analyses[{index}].text"
                )
            if prefix == "H":
                notes += [
                    "最小实验 · " + item["experiment"],
                    "失败条件 · " + item["failure_condition"],
                ]
            entries[f"{prefix}{index + 1}"] = (status, text, notes)
    for index, text in enumerate(data.get("limitations", [])):
        entries[f"L{index + 1}"] = ("局限", text, [])
    for index, error in enumerate(errors):
        entries[f"E{index + 1}"] = (
            "校验反馈",
            error.get("message", ""),
            [error.get("path", "")],
        )
    return entries


def render_audit(state: dict[str, Any], selection: str = "") -> str:
    """显示当前回答或最近被退回的草稿，不查询用户资料库。

    Parameters
    ----------
    state : dict
        当前会话保存的图状态。
    selection : str
        可选的条目编号，留空显示全部条目的摘要。
    """
    result = state.get("result") or {}
    check = state.get("verification") or {}
    completed = result.get("kind") == "answer" and result.get("valid") is True
    if completed:
        data = dict(result)
        if not result.get("claims"):
            data["limitations"] = (check.get("draft") or {}).get("limitations", [])
        errors = []
        title = "已交付回答"
    elif check.get("status") == "needs_revision" and check.get("draft"):
        data = check["draft"]
        errors = check.get("validation_errors", [])
        title = "最近退回的草稿 · 未交付"
    else:
        return "本轮暂无可审查的回答或退回草稿。"
    entries = _lines(data, completed, errors, state.get("plan", {}))
    header = f"{title} · 轮次 {state.get('turn_id', '未知')}"
    key = selection.strip().upper()
    if key:
        if key not in entries:
            raise ValueError("请用 /audit 查看本轮可选编号，再输入 /audit 编号。")
        label, text, notes = entries[key]
        return "\n".join([header, f"{key} · {label}", text, *notes])
    facts = Counter(v[0] for k, v in entries.items() if k.startswith("F"))
    lines = [
        header,
        f"结构化事实 {sum(facts.values())} 条 · 纯文本摘录匹配 {facts['摘录匹配']} "
        f"· 含图像 {facts['含图像']} · 待核对 {facts['待核对']}",
        "M 自由正文 · F 事实 · A 推断 · H 假设 · L 局限 · E 反馈",
        "摘录匹配只表示文字可定位，语义支持和因果关系仍需人工判断。",
    ]
    for code, (label, text, notes) in entries.items():
        short = compact_text(text)
        lines.append(
            f"{code} · {label} · {short[:90]}" + ("…" if len(short) > 90 else "")
        )
        if code.startswith(("F", "M")):
            lines.extend(
                "  " + compact_text(note)
                for note in notes
                if note.startswith(("复核提示", "同片段模型判断", "未绑定出处"))
            )
    if entries:
        lines.append(f"查看详情 · /audit {next(iter(entries))}")
    return "\n".join(lines)
