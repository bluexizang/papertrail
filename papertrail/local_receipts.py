"""在本地文献工具的结果写入轨迹、证据或模型上下文之前校验来源。"""

from __future__ import annotations

import hashlib
import json
from typing import Any

_FIELDS = {
    "read_passage": "passage",
    "read_neighbors": "matches",
    "read_paper": "matches",
    "read_full_papers": "matches",
    "search_passages": "matches",
    "find_in_paper": "matches",
    "get_paper": "paper",
    "list_papers": "papers",
    "list_figures": "figures",
    "view_pdf_page": "passage",
    "read_figure": "passage",
}
_ERROR = "本地文献回执与请求或资料范围不匹配，未采用该结果。请重新读取。"


def _check_image(args: dict[str, Any], item: dict[str, Any]) -> None:
    """按页面工具的实际参数重建缓存文件名，不能用其他页的图像替代。"""
    paper, page, region = args["paper_id"], args["page"], args.get("region")
    if region is not None:
        region = [float(value) for value in region]
    key = hashlib.sha256(json.dumps([paper, page, region]).encode()).hexdigest()
    if (
        item.get("evidence_level") != "page_image"
        or item.get("page") != page
        or item.get("region") != region
        or item.get("chunk_id") != f"{paper}:page-image:{page}:{key[:12]}"
        or item.get("image_file") != f"{key}.png"
    ):
        raise ValueError(_ERROR)


def _check_rows(
    name: str, args: dict[str, Any], payload: dict[str, Any], selected: list[str] | None
) -> None:
    """回执既受会话选择限制，也受本次实际请求的子集限制。"""
    field = _FIELDS[name]
    containers = {"passage", "matches", "paper", "papers", "figures"}
    allowed = {field, "papers"} if name == "read_full_papers" else {field}
    if (
        not isinstance(payload, dict)
        or "error" in payload
        or payload.get("isError")
        or payload.get("status") in ("error", "failed")
        or containers.intersection(payload) - allowed
    ):
        raise ValueError(_ERROR)
    expected = args.get("paper_id")
    chunk = args.get("chunk_id")
    if chunk and ":" in chunk:
        expected = chunk.partition(":")[0]
    requested = args.get("paper_ids")
    scope = set(selected) if selected is not None else None
    if requested is not None:
        scope = set(requested) if scope is None else scope.intersection(requested)
    if expected is not None:
        if scope is not None and expected not in scope:
            raise ValueError(_ERROR)
        scope = {expected}

    def check_paper(item: dict[str, Any]) -> str:
        """只接受本地论文的真实标识，不能冒充在线来源。"""
        paper = item.get("paper_id")
        if (
            not isinstance(paper, str)
            or not paper
            or (scope is not None and paper not in scope)
            or item.get("source_url")
            or item.get("source_id")
            or item.get("evidence_level")
            not in (None, "text", "fulltext", "page_image")
        ):
            raise ValueError(_ERROR)
        return paper

    rows = payload[field]
    if field in {"passage", "paper"}:
        rows = [rows]
    if not isinstance(rows, list):
        raise ValueError(_ERROR)
    if name == "list_figures":
        check_paper(payload)
    if name == "read_full_papers":
        papers = [check_paper(p) for p in payload["papers"]]
        if set(papers) != set(requested) or set(
            payload.get("pages_without_text", {})
        ) - set(papers):
            raise ValueError(_ERROR)
    if scope is not None and "diagnostics" in payload:
        diagnostics = payload["diagnostics"]
        if set(diagnostics.get("paper_ids") or []) - scope:
            raise ValueError(_ERROR)
        for group in ("keyword_candidates", "dense_candidates", "fused_candidates"):
            for candidate in diagnostics.get(group, []):
                if candidate["chunk_id"].partition(":")[0] not in scope:
                    raise ValueError(_ERROR)
    seen: set[str] = set()
    for item in rows:
        paper = check_paper(item)
        if field not in {"passage", "matches"}:
            continue
        key = item.get("chunk_id")
        if (
            not isinstance(key, str)
            or not key
            or key in seen
            or (":" in key and key.partition(":")[0] != paper)
            or not isinstance(item.get("text"), str)
        ):
            raise ValueError(_ERROR)
        seen.add(key)
        if name in {"view_pdf_page", "read_figure"}:
            _check_image(args, item)
        elif item.get("image_file") or item.get("evidence_level") == "page_image":
            raise ValueError(_ERROR)
    if name in {"read_passage", "read_neighbors"} and chunk not in seen:
        raise ValueError(_ERROR)


def check_local_receipt(
    name: str, args: dict[str, Any], payload: dict[str, Any], selected: list[str] | None
) -> None:
    """对本地文献读取执行整条回执校验，不截取混合结果中的部分内容。

    Parameters
    ----------
    name, args
        工具名与本次调用参数，恢复时还需要按会话范围收紧。
    payload
        工具原始对象。错误与正文同时出现时不能作为成功回执。
    selected
        本轮固定论文范围。None 表示未筛选，空列表表示无文献。

    Raises
    ------
    ValueError
        使用固定提示，避免畸形字段的原始内容通过异常消息回传。
    """
    if name not in _FIELDS:
        return
    try:
        _check_rows(name, args, payload, selected)
    except (KeyError, TypeError, AttributeError, OverflowError, ValueError):
        raise ValueError(_ERROR) from None


def local_replay(
    messages: list[dict[str, Any]], selected: list[str] | None
) -> list[dict[str, Any]]:
    """限制轮回放旧检查点时遮蔽错配回执，不改写原始记录或请求配对。"""
    result = []
    calls: dict[str, Any] = {}
    for message in messages:
        data = message["data"]
        if message["type"] == "ai":
            calls = {c["id"]: c for c in data.get("tool_calls", [])}
        elif message["type"] == "tool" and data.get("name") in _FIELDS:
            call = calls.pop(data.get("tool_call_id"), None)
            try:
                payload = json.loads(data.get("content"))
                if (
                    not call
                    or call["name"] != data["name"]
                    or not isinstance(payload, dict)
                ):
                    raise ValueError(_ERROR)
                # 图自己生成的拒绝、跳过与超时说明没有正文，保留其恢复语义。
                if not (
                    "error" in payload
                    and isinstance(payload["error"], str)
                    and set(payload)
                    <= {"error", "error_category", "replan_required", "executed"}
                ):
                    if data.get("status") != "success":
                        raise ValueError(_ERROR)
                    check_local_receipt(data["name"], call["args"], payload, selected)
            except (TypeError, ValueError, KeyError, RecursionError):
                message = {
                    **message,
                    "data": {
                        **data,
                        "content": json.dumps({"error": _ERROR}, ensure_ascii=False),
                    },
                }
        result.append(message)
    return result
