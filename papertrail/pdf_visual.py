"""PDF 页面渲染、扫描页识别与轻量图注目录。"""

from __future__ import annotations

import re
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

_OCR_LOCK = threading.Lock()
_PDF_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def ocr_engine() -> Any:
    """延迟加载本地 RapidOCR，普通文字 PDF 无需初始化模型。"""
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def render_page(
    path: Path | bytes, page: int, scale: float = 2.0, *, max_edge: int | None = None
) -> Any:
    """渲染 PDF 物理页，返回 Pillow 图像。"""
    import pypdfium2 as pdfium

    with _PDF_LOCK:
        document = pdfium.PdfDocument(path)
        try:
            if page < 1 or page > len(document):
                raise ValueError("PDF 物理页码超出范围。")
            pdf_page = document[page - 1]
            try:
                if max_edge is not None:
                    width, height = pdf_page.get_size()
                    if min(width, height, max_edge) <= 0:
                        raise ValueError("无效的页面尺寸。")
                    scale = max_edge / max(width, height)
                bitmap = pdf_page.render(scale=scale)
                try:
                    return bitmap.to_pil().copy()
                finally:
                    bitmap.close()
            finally:
                pdf_page.close()
        finally:
            document.close()


def recognize_page(path: Path, page: int) -> str:
    """对扫描页运行本地 OCR，按识别顺序返回文本。"""
    import numpy as np

    image = render_page(path, page)
    with _OCR_LOCK:
        result, _ = ocr_engine()(np.asarray(image.convert("RGB")))
    return "\n".join(str(item[1]) for item in (result or []))


def find_figures(page_text: str, page: int) -> list[dict[str, Any]]:
    """从页面文字提取候选图号与图注，保留物理页码。"""
    pattern = re.compile(
        r"(?im)^\s*((?:fig(?:ure)?\.?|图)\s*\d+[a-z]?)\s*[:.：]?\s*([^\n]*)"
    )
    return [
        {"page": page, "figure": match.group(1), "caption": match.group(2).strip()}
        for match in pattern.finditer(page_text)
    ]
