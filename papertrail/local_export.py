"""本地 Markdown 正文保护和不覆盖写入。"""

import re
from pathlib import Path


def literal(text: str) -> str:
    """把输入包在独立的 Markdown 代码块，避免链接、图片和标题被执行或重排。"""
    text = re.sub(
        r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]",
        "�",
        text.replace("\r\n", "\n").replace("\r", "\n"),
    )
    return "\n".join("    " + line for line in text.split("\n"))


def write_markdown(folder: Path, name: str, data: bytes) -> str:
    """仅创建新文件。完全相同的重试复用已有文件，保留作者的任何编辑。"""
    if not re.fullmatch(r"[a-z0-9-]{1,96}\.md", name):
        raise ValueError("无效的导出文件名。")
    folder.mkdir(exist_ok=True)
    if folder.is_symlink() or folder.resolve().parent != folder.parent.resolve():
        raise ValueError("导出目录指向其他位置，请检查本地目录。")
    target = folder / name
    try:
        with target.open("xb") as file:
            file.write(data)
    except FileExistsError:
        if (
            target.is_symlink()
            or not target.is_file()
            or target.stat().st_size != len(data)
            or target.read_bytes() != data
        ):
            raise ValueError("目标文件已有修改，已保留原文件，未覆盖。") from None
        return f"已存在相同文件，未重复写入。\n{target}"
    return f"已保存本地 Markdown 文件。\n{target}"
