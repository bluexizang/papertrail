"""在独立终端进程中验证临时论文库的矩阵修订、增量与访问范围。"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import re
import site
import subprocess
import sys
import tempfile
from argparse import Namespace
from contextlib import closing, redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".runtime"
sys.path.insert(0, str(ROOT))
site.addsitedir(str(RUNTIME / "site-packages"))

from papertrail.config import PYTHON, Settings  # noqa: E402
from papertrail.knowledge_bases import KnowledgeBaseRegistry  # noqa: E402
from papertrail.library import PaperLibrary  # noqa: E402
from papertrail.terminal import chat_loop  # noqa: E402
from tests.helpers import write_fixture_pdf  # noqa: E402

_HEADER = "Method | OA (%) | AA (%)"
_DATA = "Ours | 84.1 | 76.3"
_QUOTE = "The final run lasted forty epochs."
_TEXTS = [
    ["Split: A. We trained for 20 epochs.", _QUOTE + " Test OA: 91.7%."],
    [f"对照乙\n数据划分：B。\n{_HEADER}\nBaseline | 99.9 | 98.8\n{_DATA}"],
    ["缺项丙\n数据划分：A。这里没有定量结果。"],
    ["新增丁\n数据划分：B。训练轮数为 60 轮。测试 OA 为 82.5%。"],
]
_COLUMNS = "数据划分 训练轮数 OA AA"
_AUTO = "/project matrix-auto " + _COLUMNS


def _ingest(settings: Settings, n: int) -> str:
    """用真实文件解析和关键词索引入库，不写测试用数据库行。"""
    path = settings.data_dir.parent / (f"paper{n}.txt" if n else "first.pdf")
    if n:
        path.write_text(_TEXTS[n][0], encoding="utf-8")
    else:
        write_fixture_pdf(path, _TEXTS[n], "Synthetic Alpha")
    with closing(PaperLibrary(settings)) as library:
        return library.ingest(path, keyword_only=True)["paper_id"]


def _quotes(output: str, pages: list[str]) -> list[str]:
    """按显示页码和字符区间回到生成文件的原始文字核对，不使用产品提取器。

    Returns
    -------
    list[str]
        全部区间都与原文相同时返回逐字摘录，否则返回空列表。
    """
    results = []
    for line in output.splitlines():
        if "片段 " not in line or "[" not in line:
            continue
        hit = re.fullmatch(
            r"\s*(?:第 (\d+) 页 · )?片段 (\d+) \[(\d+),(\d+)\) · .*? · (.+)",
            line,
        )
        if not hit:
            return []
        page, chunk, start, end = map(int, (hit[1] or 1, hit[2], hit[3], hit[4]))
        quote = hit[5].replace(r"\|", "|")
        if not 1 <= page == chunk <= len(pages):
            return []
        text = pages[page - 1]
        if not 0 <= start < end <= len(text) or text[start:end] != quote:
            return []
        results.append(quote)
    return results


def _confirm(output: str) -> str:
    """只复制终端实际打印的完整保存命令，不能自行推算确认码。"""
    matches = re.findall(r"^/project matrix-edit-save [0-9a-f]{16} .+$", output, re.M)
    if len(matches) != 1:
        raise RuntimeError(f"预览未生成唯一可复制命令 {output[:450]}")
    return matches[0]


async def _stage(root: Path, phase: int, state: dict[str, Any]) -> dict[str, Any]:
    """单次 chat_loop 执行一组命令，按每次重新提示输入切分屏幕输出。"""
    settings = Settings(data_dir=root / "data")
    if phase == 1:
        state["ids"] = [_ingest(settings, i) for i in range(3)]
    if phase == 2:
        state["ids"].append(_ingest(settings, 3))
    a, b, c = state["ids"][:3]
    detail = f"/project matrix-cell {a} 训练轮数"
    preview = f'/project matrix-edit {a} 训练轮数 2 "{_QUOTE}" "40 轮" "核对终稿"'
    steps = []
    if phase == 1:
        steps = [
            ("绑定", "/project create 交叉核对"),
            ("初建", _AUTO),
            ("表格", f"/project matrix-cell {b} OA"),
            ("伪造摘录", preview.replace("forty", "fifty")),
            ("预览", preview),
            ("未保存", detail),
            ("写入", "@save"),
            ("重复提交", "@save"),
            ("修订详情", detail),
        ]
    elif phase == 2:
        registry = KnowledgeBaseRegistry(settings.data_dir)
        key = registry.create("仅乙")["id"]
        registry.add_papers(key, [b])
        steps = [
            ("增量", _AUTO),
            ("按划分", _AUTO + " --split A"),
            ("选篇", _AUTO + f" --papers {a},{c}"),
            ("原文", f"/project read {a} 2"),
            ("预览", preview.replace("40 轮", "PT_DENIED")),
            ("缩小范围", f"/kb use {key}"),
            ("受限矩阵", _AUTO),
            ("受限点选", _AUTO + f" --papers {a},{b}"),
            ("受限回读", detail),
            ("受限写入", "@save"),
            ("保留权限", f"/project matrix-cell {b} OA"),
            ("在线", "/scope online"),
            ("禁止本地", f"/project matrix-cell {b} OA"),
        ]
    else:
        steps = [("重开", _AUTO), ("最终详情", detail)]
    screen = io.StringIO()
    outputs: dict[str, str] = {}
    last = ""
    start = 0
    commands = iter([*steps, ("退出", "/exit")])

    def keyboard(_: str) -> str:
        nonlocal last, start
        if last:
            outputs[last] = screen.getvalue()[start:].strip()
        start = screen.tell()
        last, cmd = next(commands)
        return _confirm(outputs["预览"]) if cmd == "@save" else cmd

    args = Namespace(
        thread="matrix-check", online=False, online_only=False, folder=None
    )
    with (
        patch("builtins.input", side_effect=keyboard),
        patch(
            "papertrail.runtime.run_question", side_effect=AssertionError("禁止提问")
        ) as run,
        redirect_stdout(screen),
    ):
        code = await chat_loop(settings, args)
    run.assert_not_called()
    if code or len(outputs) != len(steps):
        raise RuntimeError("终端命令未完整执行")
    return {"state": state, "pid": os.getpid(), "output": outputs}


def run_workflow() -> list[dict[str, Any]]:
    """在临时目录中顺序启动三个独立解释器，保留每条命令的输出。"""
    with tempfile.TemporaryDirectory() as temp:
        stages = []
        state = {}
        for phase in (1, 2, 3):
            proc = subprocess.run(
                [
                    str(PYTHON),
                    "-B",
                    "-c",
                    "from scripts.check_matrix_workflow import _child; _child()",
                ],
                input=json.dumps([temp, phase, state]),
                capture_output=True,
                timeout=120,
                cwd=ROOT,
                text=True,
                encoding="utf-8",
                env={
                    **os.environ,
                    "PYTHONUTF8": "1",
                    "PYTHONIOENCODING": "utf-8",
                    "COLUMNS": "100",
                    "NO_COLOR": "1",
                },
            )
            if proc.returncode:
                raise RuntimeError(proc.stderr[-1600:])
            stage = json.loads(proc.stdout)
            stages.append(stage)
            state = stage["state"]
    return stages


async def _isolated() -> None:
    """待 Windows 事件循环创建本机管道后，阻断入库与交互阶段的连接。"""
    root, phase, state = json.load(sys.stdin)
    with patch(
        "socket.socket.connect", side_effect=AssertionError("禁止外连")
    ) as network:
        result = await _stage(Path(root), phase, state)
    network.assert_not_called()
    print(json.dumps(result))


def _child() -> None:
    """在子进程中重建事件循环。"""
    asyncio.run(_isolated())


def _rows(output: str) -> list[str]:
    """提取实际数据行，保留重复编号，防止只按子串命中。"""
    return sorted(re.findall(r"^([a-f0-9]{64}) \| ", output, re.M))


def evaluate(stages: list[dict[str, Any]]) -> dict[str, bool]:
    """逐项验证终端输出，所有期望均取自合成输入和命令契约。

    Parameters
    ----------
    stages : list[dict[str, Any]]
        三次独立终端的实际回执。

    Returns
    -------
    dict[str, bool]
        每个判定独立记分，同一进程里的判定共享操作历史。
    """
    first, second, last = [stage["output"] for stage in stages]
    a, b, c, d = stages[-1]["state"]["ids"]
    initial = first["初建"]
    more = second["增量"]
    final = last["重开"]
    manual = "40 轮〔人工 v1〕"
    citations = [_QUOTE, "We trained for 20 epochs"]
    denied = ("受限点选", "受限回读", "受限写入")
    results = {
        "独立进程": len({s["pid"] for s in stages}) == 3,
        "初建": _rows(initial) == sorted([a, b, c])
        and "重算 3 篇 12 格 · 复用 0 格" in initial,
        "缺失不猜测": any(
            line.startswith(c + " | ") and line.count("未提取") == 3
            for line in initial.splitlines()
        ),
        "排除基线": "84.1% | 76.3%" in initial
        and "99.9" not in initial
        and "98.8" not in initial,
        "表头和数据逐字": _quotes(first["表格"], _TEXTS[1]) == [_HEADER, _DATA],
        "伪造摘录": "逐字且唯一" in first["伪造摘录"]
        and "-save" not in first["伪造摘录"],
        "预览未生效": "候选 · 20 epochs" in first["未保存"]
        and "人工" not in first["未保存"],
        "确认后生效": "已保存单元格修订 v1" in first["写入"]
        and "人工 v1 · 40 轮" in first["修订详情"],
        "重复提交拒绝": "预览已变化" in first["重复提交"],
        "两页证据逐字": _quotes(first["修订详情"], _TEXTS[0]) == citations,
        "只新增一篇": _rows(more) == sorted([a, b, c, d])
        and "重算 1 篇 4 格 · 复用 12 格" in more
        and "60 轮 | 82.5%" in more,
        "保留修订": manual in more and "20 epochs" not in more,
        "按划分": _rows(second["按划分"]) == sorted([a, c])
        and "划分组 · B" not in second["按划分"],
        "按编号": _rows(second["选篇"]) == sorted([a, c])
        and "范围 2 篇" in second["选篇"],
        "连续原文": _TEXTS[0][1] in second["原文"] and "页 2" in second["原文"],
        "范围收窄": _rows(second["受限矩阵"]) == [b]
        and manual not in second["受限矩阵"],
        "已预览下一版": "人工 v2" in second["预览"]
        and "PT_DENIED" in _confirm(second["预览"]),
        "保留权限": _quotes(second["保留权限"], _TEXTS[1]) == [_HEADER, _DATA],
        "仅在线阻断": "仅限在线" in second["禁止本地"]
        and "84.1" not in second["禁止本地"],
        "重启全复用": _rows(final) == sorted([a, b, c, d])
        and "重算 0 篇 0 格 · 复用 16 格" in final
        and manual in final,
        "未越权落盘": last["最终详情"] == first["修订详情"]
        and "PT_DENIED" not in final,
    }
    for key in denied:
        results[key] = "不在当前资料范围" in second[key] and not any(
            x in second[key]
            for x in (a, _QUOTE, "40 轮", "PT_DENIED", "20 epochs", "已保存")
        )
    return results


def _digest() -> str:
    """记录终端、命令分派、矩阵实现和本次验收脚本的联合摘要。"""
    digest = hashlib.sha256()
    for name in (
        "papertrail/terminal.py",
        "papertrail/project_lookup.py",
        "papertrail/project_matrix_workspace.py",
        "papertrail/project_matrix_auto.py",
        "scripts/check_matrix_workflow.py",
    ):
        digest.update(name.encode())
        digest.update(
            hashlib.sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).digest()
        )
    return digest.hexdigest()


def main() -> int:
    """保存合成回执，任一核对失败或运行期间相关源码变化时返回非零。"""
    before = _digest()
    stages = run_workflow()
    checks = evaluate(stages)
    summary = {
        "进程": [s["pid"] for s in stages],
        "源码摘要": before,
        "源码稳定": before == _digest(),
        "命令": sum(len(s["output"]) for s in stages),
        "通过": sum(checks.values()),
        "核对": len(checks),
        "失败": [key for key, ok in checks.items() if not ok],
    }
    RUNTIME.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        dir=RUNTIME,
        prefix="matrix_workflow_",
        suffix=".json",
        delete=False,
        encoding="utf8",
    ) as report:
        json.dump(
            {**summary, "检查": checks, "阶段": stages},
            report,
            ensure_ascii=False,
            indent=2,
        )
    print(json.dumps(summary, ensure_ascii=False))
    print(Path(report.name).relative_to(ROOT))
    return int(not all(checks.values()) or not summary["源码稳定"])


if __name__ == "__main__":
    raise SystemExit(main())
