"""校验桌面原生文件选择器提交的导入批次。"""

from __future__ import annotations

from pathlib import Path

MAX_UPLOAD_FILES = 50
MAX_PDF_BYTES = 100 * 1024 * 1024
MAX_TEXT_BYTES = 5 * 1024 * 1024
SUPPORTED_SUFFIXES = {".pdf", ".md", ".txt"}


def clean_collection_name(name: str) -> str:
    """校验并返回 1 到 100 个可见字符的引用库名称。"""
    result = name.strip()
    if not result or len(result) > 100 or any(ord(char) < 32 for char in result):
        raise ValueError("引用库名称必须为 1 到 100 个可见字符。")
    return result


def validated_files(paths: list[str]) -> list[Path]:
    """检查单次最多 50 份原生文件选择，不改动用户原文件。

    Parameters
    ----------
    paths : list[str]
        Windows 原生选择器返回的文件路径。

    Returns
    -------
    list[pathlib.Path]
        已验证存在、扩展名与大小的绝对文件路径。
    """
    if not 1 <= len(paths) <= MAX_UPLOAD_FILES:
        raise ValueError("每次请选择 1 到 50 份文件。")
    result = [Path(value).expanduser().resolve() for value in paths]
    if len({path.name.casefold() for path in result}) != len(result):
        raise ValueError("同一批导入不能包含同名文件，请分批或调整文件名。")
    for path in result:
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError("请选择存在的 PDF、Markdown 或 TXT 文件。")
        limit = MAX_PDF_BYTES if path.suffix.lower() == ".pdf" else MAX_TEXT_BYTES
        if path.stat().st_size > limit:
            maximum = 100 if path.suffix.lower() == ".pdf" else 5
            raise ValueError(f"{path.name} 超过 {maximum} MiB。")
    return result
