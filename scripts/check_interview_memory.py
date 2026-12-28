"""用合成手记驱动本地终端和执行图，记录模型入参与工具回执。"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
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
site.addsitedir(str(ROOT / ".runtime" / "site-packages"))

from langchain_core.messages import AIMessage, messages_to_dict  # noqa: E402

from papertrail.config import Settings  # noqa: E402
from papertrail.library import PaperLibrary  # noqa: E402
from papertrail.project_commands import project_command  # noqa: E402
from papertrail.projects import ProjectStore  # noqa: E402
from papertrail.terminal import chat_loop  # noqa: E402
from tests.test_harness import InProcessClient, ScriptedModel, action  # noqa: E402

REPORT = ROOT / "docs" / "求职学习" / "记忆授权实录.json"
QUESTION = "我们之前对防潮封装有什么约束？"
SEND = "/project send"
OLD = "防潮封装静置三小时 MEM_V1"
NEW = "防潮封装静置六小时 MEM_V2"
OTHER = "防潮封装静置一天 MEM_OTHER"
MARKERS = ("MEM_V1", "MEM_V2", "MEM_OTHER", "MEM_PREF", "MEM_PAST", "MEM_PAPER")
PROBE = "复查当前论文并检查旧对话。"
Row = dict[str, Any]


def _marks(text: str) -> list[str]:
    """只提取固定的合成标记，不记录本机路径和随机标识。"""
    return [word for word in MARKERS if word in text]


def _paper(root: Path, settings: Settings) -> str:
    """仅按关键词入库，正文标记与标题分开。"""
    path = root / "demo.txt"
    path.write_text("Synthetic control\n" * 20 + "MEM_PAPER\n", encoding="utf8")
    library = PaperLibrary(settings)
    try:
        return library.ingest(path, keyword_only=True)["paper_id"]
    finally:
        library.close()


async def _drive(root: Path) -> list[Row]:
    """按固定顺序重开终端，并在输入第二条命令前插入另一个作者的修订。

    Returns
    -------
    list[dict]
        每次终端启动的命令顺序、请求计数、可见标记和工具回执。
    """
    settings = Settings(data_dir=root / "data")
    paper = _paper(root, settings)
    db = settings.data_dir / "projects.sqlite3"
    client = InProcessClient(settings)
    rows: list[Row] = []
    aliases: dict[str, str] = {}

    @asynccontextmanager
    async def connect(*args: Any, **kwargs: Any) -> AsyncIterator[InProcessClient]:
        """只连接临时库的进程内 FastMCP 工具。"""
        yield client

    async def terminal(
        stage: str,
        thread: str,
        commands: list[str],
        *,
        revise: str = "",
        probe: bool = False,
    ) -> None:
        """逐个读取输入，记录每条命令结束后的累计模型请求数。"""
        steps = []
        if probe:
            steps.append(
                AIMessage(
                    content="",
                    tool_calls=[
                        action("read_paper", paper_id=paper).tool_calls[0],
                        action("recall_conversation", query="常规对话").tool_calls[0],
                    ],
                )
            )
        steps.append(AIMessage(content="收到。"))
        model = ScriptedModel(*steps)
        inputs = iter([*commands, "/exit"])
        output = io.StringIO()
        counts: list[int] = []
        offsets: list[int] = []
        before = len(client.calls)

        def keyboard(_: str) -> str:
            """在预览后、确认前，以另一连接提交修订。"""
            counts.append(len(model.requests))
            offsets.append(output.tell())
            cmd = next(inputs)
            if revise and cmd == SEND:
                project_command(ProjectStore(db), "author", revise)
                counts.append(len(model.requests))
            return cmd

        args = argparse.Namespace(
            thread=thread, online=False, online_only=False, folder=None
        )
        with (
            patch("builtins.input", side_effect=keyboard),
            patch("papertrail.runtime.ROOT", root),
            patch("papertrail.runtime.create_chat_model", return_value=model),
            patch("papertrail.runtime.connect_research_tools", connect),
            redirect_stdout(output),
        ):
            code = await chat_loop(settings, args)
        if code != 0 or len(offsets) != len(commands) + 1:
            raise RuntimeError(f"终端流程中断 {stage}")
        text = output.getvalue()[offsets[0] : offsets[-1]]
        requests = []
        receipts = {}
        for messages in model.requests:
            raw = json.dumps(messages_to_dict(messages), ensure_ascii=False)
            requests.append(
                {
                    "标记": _marks(raw),
                    "包含原问题": QUESTION in raw,
                    "包含探针问题": PROBE in raw,
                    "论文编号所在角色": sorted(
                        {msg.type for msg in messages if paper in str(msg)}
                    ),
                }
            )
            if probe:
                for msg in messages:
                    if msg.type == "tool" and msg.tool_call_id in {
                        call["id"] for call in steps[0].tool_calls
                    }:
                        receipt = json.loads(str(msg.content))
                        receipts[msg.name] = {
                            "错误": receipt.get("error"),
                            "标记": _marks(str(msg.content)),
                        }
        shown = commands.copy()
        if revise:
            shown.insert(1, "[author] /project " + revise)
        for key, alias in aliases.items():
            shown = [s.replace(key, alias) for s in shown]
        rows.append(
            {
                "阶段": stage,
                "会话": thread,
                "命令": shown,
                "各步累计请求": counts[1:],
                "自动提醒": "尚未发送" in text,
                "预览失效": "手记已更新" in text,
                "本地输出标记": _marks("".join(text.split())),
                "请求": requests,
                "工具回执": receipts,
                "文献读取次数": sum(
                    name == "read_paper" for name, _ in client.calls[before:]
                ),
            }
        )

    for thread, name, note in (("author", "甲", OLD), ("other", "乙", OTHER)):
        await terminal(
            "建立" + name,
            thread,
            [
                "/project create " + name,
                "/project add 约束 " + note,
            ],
        )
        project = ProjectStore(db).current(thread)
        if project is None:
            raise RuntimeError("创建项目失败")
        aliases[project["id"]] = f"<{name}>"
    a, b = aliases
    key = ProjectStore(db).items(a)[0]["id"]
    aliases[key] = "<手记>"
    await terminal("未绑定", "outside", [QUESTION])
    await terminal("项目乙", "reader_b", ["/project use " + b, QUESTION, SEND])
    await terminal("先跳过", "reader", ["/project use " + a, QUESTION, "/project skip"])
    await terminal("确认旧版", "reader", [QUESTION, SEND])
    await terminal("确认后跳过", "reader", [QUESTION, "/project skip"])
    await terminal(
        "更正冲突", "reader", [QUESTION, SEND], revise=f"revise {key} 1 {NEW}"
    )
    await terminal("重开确认", "reader", [QUESTION, SEND])
    await terminal(
        "授权偏好",
        "reader",
        [
            "/memory set 偏好 简短 MEM_PREF",
            "/memory use 偏好",
            "/memory confirm",
            "记录常规对话 MEM_PAST",
        ],
    )
    await terminal("禁用历史", "reader", ["/no-memory " + PROBE], probe=True)
    await terminal("只用本条", "reader", ["/only " + PROBE], probe=True)
    await terminal("下一轮", "reader", ["继续普通对话"])
    await terminal(
        "撤回冲突", "reader", [QUESTION, SEND], revise=f"retire {key} 2 实验结束"
    )
    await terminal("撤回重开", "reader", [QUESTION])
    return rows


async def evaluate() -> list[Row]:
    """在独立临时库运行，不连接网络、不启用向量模型。

    Returns
    -------
    list[dict]
        只包含合成标记的终端交互记录。
    """
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch("socket.socket.connect", side_effect=AssertionError("严禁外连")),
        patch("papertrail.project_recall.semantic_scores", return_value=None),
    ):
        return await _drive(Path(tmp))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="保存实录")
    args = parser.parse_args()
    output = json.dumps(asyncio.run(evaluate()), ensure_ascii=False, indent=2)
    if args.write:
        REPORT.write_text(output + "\n", encoding="utf8", newline="\n")
    print(output)
