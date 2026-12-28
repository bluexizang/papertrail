"""按首版记录中的定位读取本机 PDF，避免把页图写入会话或磁盘缓存。"""

from __future__ import annotations

import hashlib
import io
import re
import sqlite3
import threading
from contextlib import closing
from pathlib import Path
from typing import Any

from starlette.exceptions import HTTPException
from starlette.responses import Response

from papertrail.pdf_visual import render_page

_PAGE_LOCK = threading.Lock()
_MAX_BYTES = 100 * 1024 * 1024


def page_locator(entry: dict[str, Any]) -> dict[str, Any] | None:
    """只接收本机论文物理页码和有效归一化矩形，丢弃文件路径。"""
    page = entry.get("page")
    paper = entry.get("paper_id")
    if (
        entry.get("source_url")
        or not isinstance(paper, str)
        or not re.fullmatch("[a-f0-9]{64}", paper)
        or type(page) is not int
        or not 1 <= page <= 500
    ):
        return None
    locator: dict[str, Any] = {"page": page}
    box = entry.get("region")
    if (
        isinstance(box, list)
        and len(box) == 4
        and all(type(v) in (int, float) and 0 <= v <= 1 for v in box)
        and box[0] < box[2]
        and box[1] < box[3]
    ):
        locator["region"] = box
    return locator


def project_page(path: Path, entry: dict[str, Any]) -> Response:
    """核对目录与文件摘要，在内存中渲染已绑定的 PDF 页。"""
    locator = page_locator(entry)
    missing = HTTPException(404, "没有可用的本机 PDF 原页。")
    library = path.with_name("library.sqlite3")
    if not locator or not library.is_file():
        raise missing
    paper = entry["paper_id"]
    filename = f"{paper}.pdf"
    with closing(
        sqlite3.connect(library.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        row = db.execute(
            "SELECT 1 FROM papers WHERE paper_id=? AND filename=? AND page_count>=?",
            (paper, filename, locator["page"]),
        ).fetchone()
    folder = path.parent / "papers"
    source = folder / filename
    if not row or source.resolve().parent != folder.resolve() or not source.is_file():
        raise missing
    with _PAGE_LOCK:
        with source.open("rb") as stream:
            pdf = stream.read(_MAX_BYTES + 1)
        if len(pdf) > _MAX_BYTES or hashlib.sha256(pdf).hexdigest() != paper:
            raise HTTPException(409, "本机 PDF 与入库文件不符，已停止预览。")
        with io.BytesIO() as output:
            try:
                with render_page(pdf, locator["page"], max_edge=2000) as image:
                    image.save(output, "PNG")
            except Exception:
                raise HTTPException(422, "无法渲染该 PDF 页。") from None
            return Response(
                output.getvalue(),
                media_type="image/png",
                headers={"Cache-Control": "no-store"},
            )
