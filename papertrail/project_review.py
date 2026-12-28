"""只读核对首版证据与本机当前索引。"""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any


def review_source(path: Path, source: dict[str, Any]) -> list[str]:
    """比较存档片段与本地索引，不发起下载或重建索引。

    Parameters
    ----------
    path : Path
        文献数据库路径。缺失时不创建空库。
    source : dict
        首版快照，包含来源标识与原文摘要。

    Returns
    -------
    list[str]
        按来源顺序展示变化、缺失或无法判定的原因。
    """
    records = source["evidence"]
    if not records:
        return ["尚无文献依据，无法核对。"]
    current = current_digests(path, records)
    results = []
    for entry in records:
        key = (entry["paper_id"], entry["chunk_id"])
        if entry.get("locator_only"):
            status = "图片仅保留定位，需人工核对"
        elif entry.get("source_url"):
            status = "网络来源未在线复查"
        elif (
            hashlib.sha256(entry["text"].encode("utf-8")).hexdigest() != entry["sha256"]
        ):
            status = "快照与原摘要不符，待复核"
        elif key not in current:
            status = "当前索引未找到，待复核"
        elif current[key] != entry["sha256"]:
            status = "片段内容已变化，待复核"
        else:
            status = "索引文本一致"
        prefix = f"{entry['item_id']} · " if "item_id" in entry else ""
        results.append(f"{prefix}{entry['chunk_id']} · {status}")
    return results


def current_digests(
    path: Path, records: list[dict[str, Any]]
) -> dict[tuple[str, str], str]:
    """在同一只读事务中提取当前本地索引的原文摘要。"""
    local = [
        entry
        for entry in records
        if not entry.get("locator_only") and not entry.get("source_url")
    ]
    current: dict[tuple[str, str], str] = {}
    if local and path.is_file():
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            db.execute("BEGIN")
            for entry in local:
                key = (entry["paper_id"], entry["chunk_id"])
                if key in current:
                    continue
                row = db.execute(
                    "SELECT text FROM passages WHERE paper_id=? AND chunk_id=?", key
                ).fetchone()
                if row is not None:
                    current[key] = hashlib.sha256(row[0].encode("utf-8")).hexdigest()
    return current
