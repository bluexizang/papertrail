"""用已见的三个合成问题回放挑选操作，只打印首个请求中的手记批次。"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import os
import site
import sys
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
site.addsitedir(str(ROOT / ".runtime/site-packages"))

from langchain_core.messages import AIMessage  # noqa: E402

from papertrail.config import PYTHON, Settings  # noqa: E402
from papertrail.project_commands import project_command  # noqa: E402
from papertrail.project_semantic import semantic_scores  # noqa: E402
from papertrail.projects import ProjectStore  # noqa: E402
from papertrail.terminal import chat_loop  # noqa: E402
from tests.test_harness import InProcessClient, ScriptedModel  # noqa: E402

_FILE = ROOT / "scripts/fixtures/memory_transfer_v6.json"
_DIGEST = "c7cea38812495771aa0bd371e91eeef58052ff22b3982c8df3509b9ee98ae23f"
# 已见题的固定演示操作。目标标注不会进入排序、模型或执行图。
_CASES = ((1, 4, "1"), (2, 6, "2,1"), (3, 6, "3,1"))
_SEND = "/project send"


def _visible(text: str, notes: dict[str, list[str]]) -> str:
    """从屏幕或首包正文恢复出现的条目顺序，忽略终端换行和边框。"""
    compact = "".join(text.split()).replace("│", "")
    hits = [
        (compact.index(body), k) for k, (_, body) in notes.items() if body in compact
    ]
    return "".join(k for _, k in sorted(hits)) or "-"


async def _trial(
    root: Path, group: dict[str, Any], query: str, action: str, positions: str
) -> dict[str, Any]:
    """在单独项目与空会话执行一条命令链，计数只取真实模型适配器入口。"""
    settings = Settings(data_dir=root / "data")
    path = settings.data_dir / "projects.sqlite3"
    store = ProjectStore(path)
    project = store.create("合成项目", thread_id="author")["id"]
    notes = group["notes"]
    keys = {
        k: store.add(project, kind, text, "author")["id"]
        for k, (kind, text) in notes.items()
    }
    store.bind("reader", project)
    if action == "普通":
        commands = [query]
    elif action == "召回":
        commands = ["/project recall " + query, _SEND]
    else:
        pick = "1" if action == "首项" else positions
        commands = ["/project choose " + query, "/project pick " + pick, _SEND]
        if action == "展开":
            commands.insert(1, "/project more")

    model = ScriptedModel(AIMessage(content="合成答复"))
    client = InProcessClient(settings)
    out = io.StringIO()
    screens: list[str] = []
    counts: list[int] = []
    bge: list[bool] = []

    def scoring(question: str, texts: list[str]) -> list[float] | None:
        """保留产品默认超时，记录是否真正取得分值。"""
        result = semantic_scores(question, texts)
        bge.append(result is not None)
        return result

    def read(_: str) -> str:
        """启动概览不参与计数。在实际确认动作前另开项目连接。"""
        if counts:
            screens.append(out.getvalue())
        out.seek(0)
        out.truncate()
        if action == "普通" and len(counts) == 1 and not model.requests:
            commands.append(_SEND)
        command = commands[len(counts)] if len(counts) < len(commands) else "/exit"
        counts.append(len(model.requests))
        if command == _SEND and action in {"更正", "停用"}:
            key = keys["h"]
            edit = (
                f"revise {key} 1 室外距离改为十五米。"
                if action == "更正"
                else f"retire {key} 1 规则撤回"
            )
            project_command(ProjectStore(path), "author", edit)
        return command

    @asynccontextmanager
    async def connect(*args: Any, **kwargs: Any) -> AsyncIterator[InProcessClient]:
        """使用临时库的进程内工具定义。"""
        yield client

    args = argparse.Namespace(
        thread="reader", online=False, online_only=False, folder=None
    )
    with (
        patch("builtins.input", read),
        patch("papertrail.project_recall.semantic_scores", side_effect=scoring),
        patch("papertrail.runtime.ROOT", root),
        patch("papertrail.runtime.create_chat_model", return_value=model),
        patch("papertrail.runtime.connect_research_tools", connect),
        redirect_stdout(out),
    ):
        code = await chat_loop(settings, args)
    assert code == 0 and len(screens) == len(commands) and not client.calls
    assert not any(counts[:-1]), "尚未确认便进入模型"
    listing = _visible(screens[0], notes) if len(commands) > 1 else "-"
    preview = _visible(screens[-2], notes) if len(commands) > 1 else "-"
    expanded = _visible(screens[1], notes) if action == "展开" else "-"
    if action == "展开":
        assert expanded.startswith(listing) and len(expanded) == 6
    if len(commands) >= 3:
        assert bge == [True], "本次未取得 BGE 分值，不与记录结果混用"
        shown = expanded if action == "展开" else listing
        assert preview == "".join(shown[int(i) - 1] for i in pick.split(","))
    sent = "-"
    if action in {"更正", "停用"}:
        assert "h" in preview and "重新预览" in screens[-1] and not model.requests
    else:
        assert len(model.requests) == 1
        messages = model.requests[0]
        human = [
            m.content
            for m in messages
            if m.type == "human" and m.content.endswith(query)
        ]
        assert len(human) == 1
        sent = _visible(human[0], notes)
        assert sent == preview
        if sent != "-":
            rows = [json.loads(line) for line in human[0].splitlines()[1:-1]]
            assert [(r["条目"], r["版本"]) for r in rows] == [
                (keys[k], 1) for k in sent
            ]
        for k, key in keys.items():
            assert (key in str(messages)) == (k in sent)
            assert (notes[k][1] in str(messages)) == (k in sent)
    return {
        "操作": action,
        "首次展示": listing,
        "展开": expanded,
        "确认预览": preview,
        "首请求": sent,
        "逐步累计请求": counts[1:],
        "本机语义计分": sum(bge),
    }


async def main() -> None:
    """校验合成题源，禁用外联，每次动作均以独立空库起步。"""
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise RuntimeError(f"请使用 {PYTHON}")
    body = _FILE.read_text(encoding="utf8")
    if hashlib.sha256(body.encode()).hexdigest() != _DIGEST:
        raise ValueError("已见合成样例发生变化，请先核实题源。")
    groups = json.loads(body)
    with (
        patch.dict(
            os.environ, {"LANGSMITH_TRACING": "false", "LANGCHAIN_TRACING_V2": "false"}
        ),
        patch("socket.socket.connect", side_effect=AssertionError("禁止联网")),
        tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as folder,
    ):
        if semantic_scores("预热", ["预热"], timeout_s=15) is None:
            raise RuntimeError("本机 BGE 不可用，停止诊断，不下载模型。")
        for group_no, case_no, positions in _CASES:
            group = groups[group_no - 1]
            query = group["cases"][case_no - 1][0]
            actions = ["普通", "召回", "首项", "展开" if group_no == 1 else "指定"]
            if group_no == 3:
                actions.extend(("更正", "停用"))
            for index, action in enumerate(actions):
                root = Path(folder) / f"{group_no}-{index}"
                row = await _trial(root, group, query, action, positions)
                print(f"{group_no}.{case_no}", json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
