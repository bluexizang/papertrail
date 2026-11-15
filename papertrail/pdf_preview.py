"""使用 Poppler 渲染真实 PDF 页，兼容没有内嵌 PDF 查看器的浏览器。"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import uuid
from pathlib import Path

RENDER_LOCK = threading.Lock()


def render_page(source: Path, destination: Path, page: int) -> Path:
    """将一个物理页渲染并缓存为 PNG。

    Parameters
    ----------
    source : Path
        已验证在论文库内的 PDF 文件。
    destination : Path
        基于论文哈希和物理页码确定的缓存路径。
    page : int
        从 1 开始的物理页码，调用方需验证不超过论文页数。

    Returns
    -------
    Path
        最长边 1600 像素的真实页预览。
    """
    if not 1 <= page <= 500:
        raise ValueError("页码超出支持范围。")
    with RENDER_LOCK:
        if destination.is_file():
            return destination
        renderer = shutil.which("pdftoppm")
        if renderer is None:
            raise ValueError("缺少 Poppler pdftoppm，请使用“打开 PDF 对应页”。")
        destination.parent.mkdir(parents=True, exist_ok=True)
        prefix = destination.parent / uuid.uuid4().hex
        temporary = prefix.with_suffix(".png")
        try:
            subprocess.run(
                [
                    renderer,
                    "-f",
                    str(page),
                    "-l",
                    str(page),
                    "-scale-to",
                    "1600",
                    "-singlefile",
                    "-png",
                    str(source),
                    str(prefix),
                ],
                check=True,
                timeout=30,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            temporary.replace(destination)
        except (OSError, subprocess.SubprocessError) as error:
            raise ValueError("原始页预览未能生成，可直接打开 PDF。") from error
        finally:
            temporary.unlink(missing_ok=True)
        return destination
