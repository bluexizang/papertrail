"""核对当前学习报告的文件链接、源码行号、命令和代码语法。"""

from __future__ import annotations

import argparse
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


def _arguments(command: str) -> list[str]:
    """拆分文档中的静态命令，保留 Windows 反斜杠和引号内的空格。"""
    lexer = shlex.shlex(command, posix=True)
    lexer.whitespace_split = True
    lexer.escape = ""
    return list(lexer)


def _check_target(
    args: list[str],
    parser: argparse.ArgumentParser,
    stdin: str | None,
    literals: dict[str, str],
) -> None:
    """跳过解释器选项，检查入口及其参数，不导入目标模块或执行示例。"""
    while args:
        option, *args = args
        if option in {"-B", "-S", "-I"}:
            continue
        if option == "-W":
            if not args or not re.fullmatch(
                r"(?:always|default|error|ignore|module|once)(?:::ResourceWarning)?",
                args[0],
            ):
                raise ValueError("缺少或不支持的 -W 参数")
            args = args[1:]
            continue
        if option == "-X":
            if not args or args[0] not in {"utf8", "utf8=0", "utf8=1"}:
                raise ValueError("缺少或不支持的 -X 参数")
            args = args[1:]
            continue
        if option == "-":
            if stdin is not None:
                ast.parse(stdin)
            return
        if option == "-c":
            if not args:
                raise ValueError("-c 缺少代码")
            code = args[0]
            if re.fullmatch(r"\$\w+", code):
                if code.lower() not in literals:
                    raise ValueError("-c 需要在同一块中定义静态代码")
                code = literals[code.lower()]
            ast.parse(code)
            return
        if option == "-m":
            if not args or not all(part.isidentifier() for part in args[0].split(".")):
                raise ValueError("-m 缺少有效模块名")
            module = args[0].split(".")
            if module[0] not in {"scripts", "tests", "papertrail", "run"}:
                return
            target = ROOT.joinpath(*module).with_suffix(".py")
            if not target.is_file():
                target = ROOT.joinpath(*module, "__main__.py")
        else:
            target = ROOT / option
        if not target.is_file():
            raise ValueError(f"脚本不存在：{target}")
        if target.resolve() == (ROOT / "run.py").resolve():
            try:
                parser.parse_args(args[1:] if option == "-m" else args)
            except SystemExit as exc:
                if exc.code:
                    raise ValueError("run.py 参数无效") from exc
        return
    raise ValueError("缺少 Python 入口")


def check_powershell(body: str, parser: argparse.ArgumentParser) -> int:
    """静态检查一个 PowerShell 示例块，返回已检查的 Python 命令数。

    Notes
    -----
    仅识别文档中的直接调用、同块变量赋值和 here-string 管道。
    不执行 PowerShell、不展开表达式，也不要求安装第三方示例模块。
    """
    variables: dict[str, str] = {}
    count = 0
    lines = iter(body.splitlines())
    for raw in lines:
        line = raw.strip()
        stdin = None
        if line in {"@'", '@"'}:
            delimiter = line[1] + "@"
            content = []
            for part in lines:
                if part.startswith(delimiter):
                    line = part[len(delimiter) :].strip()
                    break
                content.append(part)
            else:
                raise ValueError("未闭合的 PowerShell here-string")
            stdin = "\n".join(content)
            line = line.removeprefix("|").strip()
        assignment = re.fullmatch(r"(\$\w+)\s*=\s*(.+)", line)
        if assignment:
            name, value = assignment.groups()
            variables.pop(name.lower(), None)
            quoted = re.fullmatch(r"'([^']*)'|\"([^\"$`]*)\"", value)
            if quoted:
                variables[name.lower()] = next(
                    part for part in quoted.groups() if part is not None
                )
            continue
        if line.startswith("&"):
            line = line[1:].strip()
        elif not re.match(
            r"(?i)(?:\S*[\\/])?python(?:\d+(?:\.\d+)?)?(?:\.exe)?(?:\s|$)", line
        ):
            continue
        try:
            args = _arguments(line)
            executable = args[0] if args else ""
            if Path(variables.get(executable.lower(), executable)) != EXPECTED:
                raise ValueError("解释器不符")
            _check_target(args[1:], parser, stdin, variables)
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f"{exc}：{raw.strip()}") from exc
        count += 1
    return count


def code_examples(text: str) -> list[tuple[str, str]]:
    """提取以相同反引号或波浪线围住的 Markdown 代码示例。

    Parameters
    ----------
    text : str
        换行已统一为 LF 的文档。

    Returns
    -------
    list of tuple
        语言名与原始正文，保留代码缩进，供后续静态检查。
    """
    pattern = r"^(`{3,}|~{3,})(\w+)[ \t]*\n(.*?)^\1[ \t]*$"
    return [
        (language.lower(), body)
        for _, language, body in re.findall(pattern, text, re.M | re.S)
    ]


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
    from scripts.check_architecture_docs import definitions

    parser = build_parser()
    files = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
    checks = {"local_links": 0, "source_lines": 0, "commands": 0, "python_blocks": 0}
    symbols: dict[Path, dict[str, ast.AST]] = {}
    checks["symbol_lines"] = 0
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
        if path.parent == REPORTS:
            for label, name, line in re.findall(
                r"\[([^\]]+)\]\(../../([^()]+\.py)#L(\d+)\)", text
            ):
                if label.startswith("L") and label[1:].isdigit():
                    continue
                target = (ROOT / name).resolve()
                if target not in symbols:
                    symbols[target] = definitions(target)
                node = symbols[target].get(label.split(" · ")[-1])
                if node is None or getattr(node, "lineno", None) != int(line):
                    raise ValueError(f"源码位置已过期：{path.name} / {label}")
                checks["symbol_lines"] += 1
        for language, body in code_examples(text):
            if language == "python":
                ast.parse(body)
                checks["python_blocks"] += 1
            elif language == "powershell":
                try:
                    checks["commands"] += check_powershell(body, parser)
                except ValueError as exc:
                    raise ValueError(f"{path.name}：{exc}") from exc
    manifest = json.loads((REPORTS / "证据清单.json").read_text(encoding="utf-8"))
    from scripts.refresh_source_index import render_index

    index = next(REPORTS.glob("09_*.md"))
    if render_index(index.read_text("utf-8")) != index.read_text("utf-8"):
        raise ValueError("源码索引与定义不一致，请运行 scripts/refresh_source_index.py")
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
