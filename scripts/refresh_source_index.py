"""按实际 Python 定义刷新学习索引和符号链接，不改写实验结果。"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "docs" / "实习学习报告"
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from scripts.check_architecture_docs import EXPECTED, REPORT, definitions  # noqa: E402


@lru_cache(maxsize=None)
def symbol_lines(name: str) -> dict[str, int]:
    """读取类、方法与嵌套函数的完整限定名及定义行。"""
    return {
        key: getattr(node, "lineno") for key, node in definitions(ROOT / name).items()
    }


def render_index(current: str) -> str:
    """重建 Python 索引，保留桌面端定位和历史实验说明。"""
    start = current.index("| 文件 |")
    history = current[current.index("| papertrail/static/app.js |") :].split(
        "## 0.8.0工程评测源码"
    )[0]
    history = history.replace("## 评测与复现实验入口", "").rstrip()
    table = "| 文件 | 符号 | 定位 |\n| --- | --- | --- |\n"

    def rows(folder: str) -> str:
        result = []
        for file in sorted((ROOT / folder).glob("*.py")):
            name = file.relative_to(ROOT).as_posix()
            for key, line in symbol_lines(name).items():
                result.append(f"| {name} | `{key}` | [L{line}](../../{name}#L{line}) |")
        return "\n".join(result) + "\n"

    return (
        current[:start]
        + table
        + rows("papertrail")
        + history
        + "\n\n## 0.8.0工程评测源码\n\n"
        "实际测量与边界见[运行验收](../工程质量/运行验收_20261221.md)。"
        "早期基准见[工程结果](../工程质量/实验结果与工程决策.md)。\n\n"
        + table
        + rows("evaluation")
    )


def refresh_link(match: re.Match[str]) -> str:
    """跟随已拆分的模块修正链接和行号。"""
    label, name = match[1], match[2]
    symbol = label.split(" · ")[-1]
    if symbol in {"reciprocal_rank_fusion", "lexical_tokens"}:
        name = "papertrail/indexing.py"
    if symbol == "verified_response_index":
        name = "papertrail/session_archive.py"
    if " · " in label:
        label = f"{name} · {symbol}"
    return f"[{label}](../../{name}#L{symbol_lines(name)[symbol]})"


def main() -> None:
    """仅更新当前源码记录，既有评测报告与执行状态由实测维护。"""
    if Path(sys.executable).resolve() != EXPECTED.resolve():
        raise RuntimeError(f"必须使用指定解释器：{EXPECTED}")
    index = next(REPORTS.glob("09_*.md"))
    index.write_text(
        render_index(index.read_text("utf8")), encoding="utf8", newline="\n"
    )
    for path in [*REPORTS.glob("*.md"), REPORT]:
        if path == index:
            continue
        text = path.read_text("utf8")
        updated = re.sub(r"\[([^\]]+)\]\(../../([^()]+\.py)#L\d+\)", refresh_link, text)
        if updated != text:
            path.write_text(updated, encoding="utf8", newline="\n")
    path = REPORTS / "证据清单.json"
    manifest = json.loads(path.read_text("utf8"))
    names = set(manifest["source_sha256"])
    for folder in ("papertrail", "tests", "scripts", "evaluation"):
        names.update(
            p.relative_to(ROOT).as_posix() for p in (ROOT / folder).glob("*.py")
        )
    names.update(
        {"run.py", "requirements.txt", "requirements.lock.txt", "pyproject.toml"}
    )
    manifest["source_sha256"] = {
        n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in sorted(names)
    }
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
