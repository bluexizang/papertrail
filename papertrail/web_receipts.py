"""网页正文回执校验，执行入库和检查点恢复使用同一套约束。"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from papertrail.web_search import public_url


def checked_snapshot(args: dict[str, Any], payload: dict[str, Any]) -> str:
    """核对网页来源、固定版本和正文窗口。

    Parameters
    ----------
    args : dict
        本次打开网页的工具参数。
    payload : dict
        待写入或从执行记录恢复的网页正文回执。

    Returns
    -------
    str
        与请求对应的快照编号。

    Raises
    ------
    ValueError
        回执来源、版本或分页信息不一致，或混入额外证据。
    """
    error = "网页回执与请求不匹配，请重新打开原网址。"
    url = args.get("url")
    if not isinstance(url, str) or not isinstance(payload, dict):
        raise ValueError(error)
    public_url(url)
    start, length = args.get("start", 0), args.get("length", 6000)
    key = payload.get("snapshot_id")
    passage = payload.get("passage")
    total = payload.get("total_characters")
    if (
        not isinstance(start, int)
        or not isinstance(length, int)
        or not isinstance(total, int)
        or not 0 <= start < total
        or not 100 <= length <= 12000
        or not isinstance(key, str)
        or not re.fullmatch("[0-9a-f]{64}", key)
        or args.get("snapshot_id") not in (None, key)
        or {"error", "matches", "paper", "papers"}.intersection(payload)
        or payload.get("isError")
        or not isinstance(passage, dict)
        or passage.get("evidence_level") != "webpage"
        or passage.get("source_url") != url
        or passage.get("paper_id") != "web:" + hashlib.sha256(url.encode()).hexdigest()
    ):
        raise ValueError(error)
    end = min(total, start + length)
    text = passage.get("text")
    if (
        not isinstance(text, str)
        or len(text) != end - start
        or passage.get("chunk_id") != f"web:{key}:{start}-{end}"
        or payload.get("next_start") != (end if end < total else None)
    ):
        raise ValueError(error)
    if start == 0 and end == total:
        expected = hashlib.sha256((url + "\0" + text).encode()).hexdigest()
        if key != expected:
            raise ValueError(error)
    return key
