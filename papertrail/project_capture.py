"""将用户选中的已交付研究内容和对应证据固化到本地项目。"""

from __future__ import annotations

import hashlib
from typing import Any

from papertrail.citations import Claim, compact_text
from papertrail.claim_review import passage_digest
from papertrail.project_visibility import capture_inputs
from papertrail.projects import ProjectStore
from papertrail.responses import Hypothesis


def _required(record: dict[str, Any], key: str) -> str:
    """拒绝缺少来源标识或空白字段的记录。"""
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"记录缺少有效的 {key}。")
    return value


def _freeze(chunk_id: str, passage: Any, scope: dict[str, Any]) -> dict[str, Any]:
    """检查证据范围，仅保存原文和可定位来源字段。"""
    if not isinstance(passage, dict) or passage.get("chunk_id") != chunk_id:
        raise ValueError(f"找不到原始证据 {chunk_id}，无法保存。")
    paper_id = _required(passage, "paper_id")
    mode = scope.get("source_mode", "local")
    level = passage.get("evidence_level", "fulltext")
    online = bool(passage.get("source_url")) and level in (
        "abstract",
        "metadata",
        "webpage",
        "snippet",
    )
    permitted = scope.get("paper_ids")
    if online:
        allowed = mode in ("online", "combined")
    else:
        allowed = mode in ("local", "combined") and (
            permitted is None or isinstance(permitted, list) and paper_id in permitted
        )
    if not allowed:
        raise ValueError(f"证据 {chunk_id} 超出本轮资料范围。")
    text = "" if level == "page_image" else _required(passage, "text")
    snapshot = {
        "chunk_id": chunk_id,
        "paper_id": paper_id,
        "text": text,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "evidence_level": level,
    }
    for field in ("title", "page", "location", "source_url", "region"):
        if field in passage:
            snapshot[field] = passage[field]
    if level == "page_image":
        snapshot["locator_only"] = True
    return snapshot


def capture_answer(
    store: ProjectStore,
    thread_id: str,
    state: dict[str, Any],
    kind: str,
    index: int,
) -> dict[str, Any]:
    """保存最近一轮已交付回答中的一条假设或发现。

    Parameters
    ----------
    store : ProjectStore
        当前本地项目库。
    thread_id : str
        已绑定项目的会话标识。
    state : dict
        该会话的已交付状态，必要时由调用方补入同范围归档证据。
    kind : str
        hypothesis 或 finding。
    index : int
        在该类型结果中从 1 开始的序号。

    Returns
    -------
    dict
        项目库返回的研究记录。

    Raises
    ------
    ValueError
        会话未绑定、回答未交付、序号错误或证据无法核实。
    """
    project = store.current(thread_id)
    if not project:
        raise ValueError("请先绑定研究项目。")
    versions, grants = capture_inputs(store.path.parent, thread_id, state)
    if kind not in ("hypothesis", "finding") or type(index) is not int or index < 1:
        raise ValueError("请选择 hypothesis 或 finding 及从 1 开始的序号。")
    verification = state.get("verification")
    result = state.get("result")
    scope = state.get("scope")
    if (
        state.get("status") != "ready"
        or state.get("answer_draft") is not None
        or not isinstance(verification, dict)
        or verification.get("status") != "delivered"
        or verification.get("validation_errors")
        or not isinstance(result, dict)
        or result.get("valid") is not True
        or result.get("kind") != "answer"
        or not isinstance(scope, dict)
        or "paper_ids" not in scope
    ):
        raise ValueError("只能保存已通过校验并交付的当前范围回答。")
    items = result.get("hypotheses" if kind == "hypothesis" else "claims")
    if not isinstance(items, list) or index > len(items):
        raise ValueError("当前回答中没有该序号的记录。")
    item = items[index - 1]
    if not isinstance(item, dict):
        raise ValueError("记录格式无效。")
    if kind == "hypothesis":
        hypothesis = Hypothesis.model_validate(item)
        payload = hypothesis.model_dump()
        identifiers = hypothesis.basis
        text = (
            f"{hypothesis.idea}\n最小实验：{hypothesis.experiment}"
            f"\n失败判据：{hypothesis.failure_condition}"
            f"\n依据：{'、'.join(identifiers) or '尚无文献依据'}"
        )
    else:
        citations = item.get("citations")
        if not isinstance(citations, list) or not all(
            isinstance(citation, dict) for citation in citations
        ):
            raise ValueError("找不到有效引文。")
        claim = Claim.model_validate(
            {
                **item,
                "citations": [
                    {"chunk_id": c.get("chunk_id"), "quote": c.get("quote", "")}
                    for c in citations
                ],
            }
        )
        payload = claim.model_dump()
        identifiers = [citation.chunk_id for citation in claim.citations]
        text = claim.text

    draft = verification.get("draft")
    if draft is not None:
        field = "hypotheses" if kind == "hypothesis" else "facts"
        submitted = draft.get(field) if isinstance(draft, dict) else None
        if not isinstance(submitted, list) or len(submitted) < index:
            raise ValueError("选中记录与已校验稿不一致，无法保存。")
        schema = Hypothesis if kind == "hypothesis" else Claim
        if schema.model_validate(submitted[index - 1]).model_dump() != payload:
            raise ValueError("选中记录与已校验稿不一致，无法保存。")
    refs = result.get("references", [])
    if not isinstance(refs, list):
        raise ValueError("引文目录格式无效。")
    references = {
        ref["chunk_id"]: ref
        for ref in refs
        if isinstance(ref, dict) and isinstance(ref.get("chunk_id"), str)
    }
    available = state.get("evidence") or {}
    if not isinstance(available, dict):
        raise ValueError("证据目录格式无效。")
    frozen = {
        key: _freeze(key, references.get(key, available.get(key)), scope)
        for key in dict.fromkeys(identifiers)
    }
    if kind == "finding":
        for citation in claim.citations:
            evidence = frozen[citation.chunk_id]
            if evidence.get("locator_only"):
                continue
            quote = compact_text(citation.quote)
            if len(quote) < 8 or quote not in compact_text(evidence["text"]):
                raise ValueError("原文与交付引文不匹配，无法保存。")
            text += f"\n引文 [{citation.chunk_id}]：{citation.quote}"
    if any(record.get("locator_only") for record in frozen.values()):
        text += "\n图像依据仅保存页面定位，未保存像素。"
    source = {
        "scope_id": _required(state, "scope_id"),
        "turn_id": _required(state, "turn_id"),
        "tool_call_id": _required(verification, "tool_call_id"),
        "index": index,
        "evidence": list(frozen.values()),
        "payload": payload,
    }
    if kind == "finding":
        opinions = []
        for task in state.get("plan", {}).values():
            for key, review in task.get("reviews", {}).items():
                if key not in frozen or frozen[key].get("locator_only"):
                    continue
                digest = passage_digest(frozen[key])
                if any(
                    receipt["call_id"] == review["call_id"]
                    and receipt.get("digests", {}).get(key) == digest
                    for receipt in task.get("receipts", [])
                ):
                    opinions.append({"claim": task["claim"], **review})
        if opinions:
            source["model_reviews"] = opinions
    return store.save_snapshot(
        project["id"],
        thread_id,
        kind,
        text,
        source,
        expected_versions=versions,
        profile_grants=grants,
    )
