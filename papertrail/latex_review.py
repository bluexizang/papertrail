"""只读检查一个 LaTeX 文件的显式标签、引用和环境配对。"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from io import StringIO
from pathlib import Path

from papertrail.experiment_log import read_local_bytes

_TOKEN = re.compile(r"\\(?:[A-Za-z@]+|.)|%")
_ARG = re.compile(r"\*?[ \t]*\{([^{}\r\n]{1,512})\}")
_KEY = re.compile(r"[\w.:/+*-]{1,180}")
_ENV = {"verbatim", "verbatim*", "lstlisting", "minted", "comment", "Verbatim"}
_REF = {"ref", "eqref", "autoref", "pageref", "cref", "Cref", "nameref"}


def _commands(text: str, notices: list[str]) -> list[tuple[int, str, str]]:
    """屏蔽注释和常见代码区，只提取同一行内带字面量参数的命令。"""
    commands = []
    literal = ""
    for number, line in enumerate(StringIO(text, newline=None), 1):
        position = 0
        while position < len(line):
            if len(commands) + len(notices) > 50_000:
                raise ValueError("可检查命令过多，请按文件分别核查。")
            if literal:
                end = "\\end{" + literal + "}"
                at = line.find(end, position)
                if at < 0:
                    break
                commands.append((number, "end", literal))
                literal = ""
                position = at + len(end)
                continue
            token = _TOKEN.search(line, position)
            if token is None or token[0] == "%":
                break
            name = token[0][1:]
            position = token.end()
            if name == "verb":
                if line.startswith("*", position):
                    position += 1
                if position >= len(line) or line[position].isspace():
                    notices.append(f"行 {number} · 无法识别行内代码")
                    break
                closing = line.find(line[position], position + 1)
                if closing < 0:
                    notices.append(f"行 {number} · 行内代码未闭合")
                    break
                position = closing + 1
                continue
            if name in {"include", "input", "subfile", "import"}:
                notices.append(f"行 {number} · 检测到外部文件命令，未读取目标")
                continue
            if name not in _REF and name not in {"label", "begin", "end"}:
                continue
            arg = _ARG.match(line, position)
            if arg is None:
                notices.append(f"行 {number} · {name} 参数复杂或跨行，需人工核对")
                continue
            keys = arg[1].split(",") if name in {"cref", "Cref"} else [arg[1]]
            if not all(_KEY.fullmatch(k.strip()) for k in keys):
                notices.append(f"行 {number} · {name} 参数非简单标识，需人工核对")
                continue
            position = arg.end()
            for key in keys:
                commands.append((number, name, key.strip()))
            if name == "begin" and arg[1] in _ENV:
                literal = arg[1]
    return commands


def latex_report(path: Path) -> str:
    """输出含物理行号的静态检查结果，不运行编译器或访问引用文件。"""
    if path.suffix.lower() != ".tex":
        raise ValueError("请明确指定单个 .tex 文件。")
    raw = read_local_bytes(path)
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("请使用 UTF-8 编码的 LaTeX 文件。") from None
    labels: dict[str, list[int]] = defaultdict(list)
    refs = []
    stack = []
    issues = []
    notices = []
    for line, name, key in _commands(text, notices):
        if name == "label":
            if labels[key]:
                issues.append(f"行 {line} · 重复标签 {key}，首次在行 {labels[key][0]}")
            labels[key].append(line)
        elif name in _REF:
            refs.append((line, key))
        elif name == "begin":
            stack.append((line, key))
        elif not stack:
            issues.append(f"行 {line} · 环境 {key} 缺少开始标记")
        elif stack[-1][1] != key:
            start, opened = stack[-1]
            issues.append(f"行 {line} · 结束 {key} 前需核对行 {start} 的 {opened}")
        else:
            stack.pop()
    for line, key in stack:
        issues.append(f"行 {line} · 环境 {key} 未闭合")
    for line, key in refs:
        if key not in labels:
            issues.append(f"行 {line} · 本文件未找到标签 {key}")
    rows = [
        "LaTeX 单文件静态检查 · 未编译、未展开宏、未读取外部文件",
        f"原稿 SHA256 {hashlib.sha256(raw).hexdigest()}",
        f"标签 {len(labels)} 个 · 引用 {len(refs)} 处 · 疑点 {len(issues)} "
        f"· 范围提示 {len(notices)}",
        "跨文件引用、条件分支和自定义命令仍需人工核对。",
    ]
    for findings in (issues, notices):
        rows.extend(findings[:80])
        if len(findings) > 80:
            rows.append(f"另有 {len(findings) - 80} 项未展示。")
    return "\n".join(rows)
