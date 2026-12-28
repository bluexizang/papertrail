"""在会话、队列和 HTTP 入口统一核对知识库选择，不访问文献数据库。"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from typing import Any

_IDENTIFIER = re.compile(r"default|[a-f0-9]{24}")
_KEYS = {"knowledge_base_id", "knowledge_base_ids"}


def knowledge_ids(record: Mapping[str, Any], *, multiple: bool) -> list[str]:
    """读取两种选库格式，要求接收方能完整表达原选择。

    Parameters
    ----------
    record : Mapping[str, Any]
        请求、会话范围或任务参数。缺省和空值表示未指定，显式空数组无效。
    multiple : bool
        当前读取方能否处理多个知识库。

    Returns
    -------
    list[str]
        按原顺序返回编号副本。空列表仅表示没有选库字段或字段均为空值。

    Raises
    ------
    ValueError
        格式非法、两个字段互相矛盾或范围无法完整保留。
    """
    if not isinstance(record, Mapping):
        raise ValueError("知识库范围格式无效，请核对会话或任务。")
    single = record.get("knowledge_base_id")
    selected = record.get("knowledge_base_ids")
    if selected is None:
        if single is None:
            return []
        selected = [single]
    if not isinstance(selected, list) or not 1 <= len(selected) <= 50:
        raise ValueError("请提供包含 1 至 50 个编号的知识库列表。")
    if any(not isinstance(k, str) or not _IDENTIFIER.fullmatch(k) for k in selected):
        raise ValueError("知识库编号无效，请重新选择。")
    if single is not None and selected != [single]:
        raise ValueError("两种格式指定的知识库不一致，请重新选择。")
    if not multiple and len(selected) != 1:
        raise ValueError("当前操作只支持一个知识库，无法保留原范围，请重新选择。")
    return selected.copy()


def single_knowledge_base(record: Mapping[str, Any]) -> str | None:
    """读取单库选择。仅在没有显式选择时返回空值。"""
    selected = knowledge_ids(record, multiple=False)
    return selected[0] if selected else None


def import_target(record: Mapping[str, Any]) -> str:
    """仅在未指定任何选库字段时使用默认写入目标，拒绝显式空值。"""
    target = single_knowledge_base(record)
    if target is None and _KEYS.intersection(record):
        raise ValueError("请指定唯一的导入目标知识库。")
    return target or "default"


def check_resume_scope(state: Mapping[str, Any], *, multiple: bool) -> None:
    """确认原轮的选库范围和展开后的论文快照可以原样续跑。

    Parameters
    ----------
    state : Mapping[str, Any]
        持久化的原轮状态。空论文列表仍代表有意选择的空范围。
    multiple : bool
        恢复方是否能保留多项选择。

    Raises
    ------
    ValueError
        选库范围不完整，或其论文快照缺失。拒绝回退到全库或按今天重算。
    """
    record = state.get("scope", {})
    selected = knowledge_ids(record, multiple=multiple)
    if not selected:
        return
    papers = record.get("paper_ids")
    if not isinstance(papers, list) or any(
        not isinstance(key, str) or not key.strip() for key in papers
    ):
        raise ValueError("所选知识库的原轮论文范围缺失，无法继续，请重新提问。")
    saved = state.get("scope_id")
    scope = normalized_scope(record, multiple=multiple)
    if saved != archive_key(scope, saved) and saved != archive_key(record, None):
        raise ValueError("原轮论文范围与归档编号不符，已阻止恢复，请先核对。")


def normalized_scope(record: Mapping[str, Any], *, multiple: bool) -> dict[str, Any]:
    """按接收方支持的格式投影选库字段，保留其他参数及原始存档。

    Parameters
    ----------
    record : Mapping[str, Any]
        带有选库字段的原始记录。历史快照和范围编号不在这里改写。
    multiple : bool
        为真时使用复数字段。单库接收方无法表示多选时拒绝转换。

    Returns
    -------
    dict[str, Any]
        仅包含一种选库格式的浅拷贝。未指定知识库时省略两个字段。
    """
    selected = knowledge_ids(record, multiple=multiple)
    result = {key: value for key, value in record.items() if key not in _KEYS}
    if selected:
        if multiple:
            result["knowledge_base_ids"] = selected
        else:
            result["knowledge_base_id"] = selected[0]
    return result


def archive_key(scope: dict[str, Any], previous_key: str | None) -> str:
    """仅当原归档键对应相同范围的一种合法写法时保留它。

    Parameters
    ----------
    scope : dict[str, Any]
        已展开文献、核对过选库字段的本轮范围。
    previous_key : str | None
        上一轮的归档键。切换版本时字段名可能变化。

    Returns
    -------
    str
        当前范围对应的归档键。只有单库的两种表示可以互相转换。
    """

    def digest(value: dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    current = digest(scope)
    if previous_key and previous_key != current:
        if len(knowledge_ids(scope, multiple=True)) == 1:
            alternate = normalized_scope(scope, multiple="knowledge_base_id" in scope)
            if digest(alternate) == previous_key:
                return previous_key
    return current
