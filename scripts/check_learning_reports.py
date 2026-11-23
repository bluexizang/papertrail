"""核对当前学习报告的文件链接、源码行号、命令和代码语法。"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import shlex
import site
import sys
from datetime import date
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "docs" / "实习学习报告"
EXPECTED = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")


def main() -> int:
    """检查当前文档并输出机器可读结果，不执行文档中的业务命令。

    Returns
    -------
    int
        全部检查通过时返回 0；错误以异常明确报告。
    """
    if Path(sys.executable).resolve() != EXPECTED.resolve():
        raise RuntimeError(f"必须使用指定解释器：{EXPECTED}")
    sys.stdout.reconfigure(encoding="utf-8")
    packages = ROOT / ".runtime" / "site-packages"
    site.addsitedir(str(packages))
    sys.path[:0] = [str(ROOT), str(packages)]
    from papertrail import __version__
    from papertrail.cli import build_parser

    parser = build_parser()
    files = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
    checks = {"local_links": 0, "source_lines": 0, "commands": 0, "python_blocks": 0}
    for path in files:
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"\[[^\]]*\]\(([^)]+)\)", text):
            link = unquote(match[1].strip("<>"))
            if link.startswith(("https://", "http://", "#")):
                continue
            name, _, fragment = link.partition("#")
            target = (path.parent / name).resolve()
            if not target.is_relative_to(ROOT) or not target.is_file():
                raise ValueError(f"失效文件链接：{path.name}: {link}")
            checks["local_links"] += 1
            if fragment.startswith("L") and fragment[1:].isdigit():
                line = int(fragment[1:])
                if (
                    not 1
                    <= line
                    <= len(target.read_text(encoding="utf-8").splitlines())
                ):
                    raise ValueError(f"失效源码行号：{link}")
                checks["source_lines"] += 1
        for language, body in re.findall(r"```(\w+)\n(.*?)```", text, re.S):
            if language == "python":
                ast.parse(body)
                checks["python_blocks"] += 1
            elif language == "powershell":
                for line in body.splitlines():
                    if not line.startswith("& "):
                        continue
                    arguments = shlex.split(line)
                    if Path(arguments[1]).resolve() != EXPECTED.resolve():
                        raise ValueError(f"解释器不符：{path.name}: {line}")
                    if len(arguments) > 2 and Path(arguments[2]).name == "run.py":
                        parser.parse_args(arguments[3:])
                    elif arguments[2] != "-m" and not Path(arguments[2]).is_file():
                        raise ValueError(f"脚本不存在：{arguments[2]}")
                    checks["commands"] += 1
    manifest = json.loads((REPORTS / "证据清单.json").read_text(encoding="utf-8"))
    for name, digest in manifest["source_sha256"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"报告源码哈希已过期：{name}")
    result = {
        "version": __version__,
        "snapshot_date": date.today().isoformat(),
        "status": "OK",
        "markdown_files": len(files),
        "checks": checks,
        "source_hashes": len(manifest["source_sha256"]),
        "scope": "文件链接、源码行号、CLI 参数解析与代码语法；不调用云服务。",
    }
    (REPORTS / "文档检查结果.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
