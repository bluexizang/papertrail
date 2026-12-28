"""真实本机 MCP、LangGraph 和 SQLite 的单轮执行观察，模型由脚本替代。"""

from __future__ import annotations

import asyncio
import json
import os
import re
import site
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from papertrail.config import PYTHON, Settings
from papertrail.session_archive import verified_response_index
from papertrail.tracing import RunTrace

Row = dict[str, Any]
QUESTION = "合成实验 Cobalt 训练了多少轮？请引用原文。"
TEXT = "Cobalt was trained for 12 epochs."
WRONG = "Cobalt was trained for 21 epochs."
THREAD = "interview_demo"


def _require(condition: bool, message: str) -> None:
    """拒绝将未确认的执行过程写入教学材料。"""
    if not condition:
        raise ValueError(message)


class ScriptedModel:
    """根据真实可见回执依次提出检索、回读、错误及修正草稿。"""

    def __init__(self) -> None:
        self.calls: list[Row] = []
        self.key = ""
        self.quote = ""
        self.feedback = ""

    def bind_tools(self, tools: list[Any]) -> ScriptedModel:
        names = {tool.name for tool in tools}
        _require(
            {"search_passages", "read_passage", "respond"} <= names, "工具未绑定。"
        )
        return self

    async def ainvoke(self, messages: list[BaseMessage]) -> AIMessage:
        """只读取模型可见的工具消息，不向检索器或数据库索要答案。"""
        n = len(self.calls)
        _require(n < 4, "出现计划外模型调用。")
        if n:
            last = next(m for m in reversed(messages) if isinstance(m, ToolMessage))
            _require(last.tool_call_id == self.calls[-1]["id"], "工具回执错配。")
            receipt = json.loads(str(last.content))
        if n == 0:
            name, args = (
                "search_passages",
                {"query": "Cobalt", "mode": "keyword", "top_k": 1},
            )
        elif n == 1:
            self.key = receipt["matches"][0]["chunk_id"]
            name, args = "read_passage", {"chunk_id": self.key}
        else:
            if n == 2:
                passage = receipt["passage"]
                _require(passage["chunk_id"] == self.key, "回读片段编号不一致。")
                self.quote = passage["text"].strip()
                _require(self.quote == TEXT, "回读原文变化。")
            else:
                self.feedback = receipt["validation_errors"][0]["reason"]
                _require(
                    receipt["status"] == "needs_revision"
                    and self.feedback == "quote_mismatch",
                    "没有收到错误摘录的修订反馈。",
                )
            quote = self.quote.replace("12", "21") if n == 2 else self.quote
            epochs = re.search(r"(\d+) epochs", quote)
            if not epochs:
                raise ValueError("缺少轮数。")
            name = "respond"
            args = {
                "facts": [
                    {
                        "text": f"Cobalt 训练了 {epochs[1]} 轮。",
                        "citations": [{"chunk_id": self.key, "quote": quote}],
                    }
                ]
            }
        call = {"id": f"request_{n + 1}", "name": name, "args": args}
        self.calls.append(call)
        return AIMessage(content="", tool_calls=[call])


def snapshot(folder: Path) -> Row:
    """以单独只读连接查看已提交业务状态，不使用图的内存工作副本。"""
    uri = (folder / "sessions.sqlite3").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        raw, owner = db.execute(
            "SELECT state,owner FROM sessions WHERE id=?", (THREAD,)
        ).fetchone()
        state = json.loads(raw)
        status, answer, messages = db.execute(
            "SELECT status,answer,messages FROM turns WHERE id=?", (state["turn_id"],)
        ).fetchone()
        evidence = db.execute("SELECT count(*) FROM evidence").fetchone()[0]
        requests = db.execute("SELECT count(*) FROM model_requests").fetchone()[0]
        unknown = db.execute(
            "SELECT count(*) FROM model_requests WHERE status='unknown'"
        ).fetchone()[0]
    return {
        "model_rounds": state["model_rounds"],
        "search_calls": state["search_calls"],
        "tool_calls": state["tool_calls"],
        "messages": len(state["messages"]),
        "evidence": len(state["evidence"]),
        "draft": bool(state.get("answer_draft")),
        "status": state["status"],
        "verification": (state.get("verification") or {}).get("status"),
        "lease": bool(owner),
        "turn_status": status,
        "answer_saved": bool(answer),
        "archived_evidence": evidence,
        "requests": requests,
        "usage_unknown": unknown,
        "verified_facts": len(verified_response_index(messages, status)),
    }


def _steps(trace: Row, observations: list[Row], model: ScriptedModel) -> list[Row]:
    """关联实际节点完成记录、SQLite 快照与脚本收到的请求。"""
    nodes = [e["node"] for e in trace["timeline"] if e["kind"] == "node.finished"]
    steps = []
    for index, (node, state) in enumerate(zip(nodes, observations, strict=True), 1):
        call = model.calls[state["model_rounds"] - 1]
        action = call["name"]
        if node == "verify":
            action = state["verification"]
            if action == "needs_revision":
                detail = (
                    "引文中的 21 与原文不符。写回 quote_mismatch，清空草稿，返回模型。"
                )
            else:
                detail = "引文匹配。写回 delivered，结果变为 cited，会话进入 ready。"
            source = "verify_node、answer.verified 和会话快照"
        elif node == "tools":
            detail = {
                "search_passages": "本地关键词检索限制在 P1，命中 C1 并归档一段证据。",
                "read_passage": "按 C1 回读整段。同一编号更新证据，没有多出第二段。",
                "respond": "暂存完整草稿，等待校验。此时不发 respond 工具回执。",
            }[action]
            source = (
                "本机 MCP 返回的结构化数据"
                if action != "respond"
                else "ToolExecutor 内部动作"
            )
        else:
            detail = {
                "search_passages": "提议检索 Cobalt，mode=keyword，top_k=1。",
                "read_passage": "读取上次命中的 chunk_id，提议回读 C1。",
                "respond": "提交事实与摘录，引用 C1。",
            }[action]
            if action == "respond":
                detail += " " + call["args"]["facts"][0]["citations"][0]["quote"]
            source = "脚本模型的 AIMessage"
        steps.append(
            dict(
                step=index,
                node=node,
                action=action,
                detail=detail,
                source=source,
                state=state,
            )
        )
    return steps


async def _execute(root: Path) -> Row:
    """所有资料、轨迹、会话与图检查点只落在本次临时目录。"""
    # 与 run.py 一样处理 Windows 的 pywin32.pth。
    site.addsitedir(str(Path(__file__).resolve().parents[1] / ".runtime/site-packages"))
    from papertrail import mcp_client, runtime
    from papertrail.graph import build_research_graph
    from papertrail.library import PaperLibrary

    settings = Settings(data_dir=root / "db")
    path = root / "cobalt.txt"
    path.write_bytes(TEXT.encode())
    library = PaperLibrary(settings)
    try:
        entry = library.ingest(path, keyword_only=True, title="Cobalt 合成实验")
    finally:
        library.close()
    pid = entry["paper_id"]
    model = ScriptedModel()
    observations = []
    transports = []
    real_stdio = mcp_client.stdio_client
    real_call = mcp_client.LibraryClient.call
    mcp_calls = []
    initial = []

    async def observed_call(client: Any, name: str, arguments: Row) -> Row:
        """读取实际发给本机客户端的授权参数，再调用原始实现。"""
        if name == "search_passages":
            _require(
                arguments
                == {
                    "paper_ids": [pid],
                    "query": "Cobalt",
                    "mode": "keyword",
                    "top_k": 1,
                },
                "检索参数或范围变化。",
            )
        else:
            _require(
                name == "read_passage" and arguments == {"chunk_id": model.key},
                "未按真实检索返回的编号回读。",
            )
        response = await real_call(client, name, arguments)
        mcp_calls.append(name)
        return response

    def local_stdio(parameters: Any) -> Any:
        """沿用生产 stdio 子进程，仅关闭从工作区加载环境配置。"""
        _require(
            parameters.command == str(PYTHON)
            and parameters.args[-1] == "mcp-server"
            and parameters.env["PAPERTRAIL_DATA_DIR"] == str(settings.data_dir),
            "拒绝连接非临时本机论文库。",
        )
        parameters.env.update(PYTHON_DOTENV_DISABLED="1", PYTHONDONTWRITEBYTECODE="1")
        transports.append("stdio")
        return real_stdio(parameters)

    class ObservedTrace(RunTrace):
        def record(self, kind: str, **payload: Any) -> str:
            event = super().record(kind, **payload)
            if kind == "node.finished":
                observations.append(snapshot(settings.data_dir))
            elif kind == "graph.dispatch" and not initial:
                initial.append(snapshot(settings.data_dir))
            return event

    with (
        patch.object(runtime, "ROOT", root),
        patch.object(runtime, "RunTrace", ObservedTrace),
        patch.object(runtime, "create_chat_model", return_value=model),
        patch.object(mcp_client, "stdio_client", local_stdio),
        patch.object(mcp_client.LibraryClient, "call", observed_call),
        patch.dict(os.environ, LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false"),
    ):
        output = await runtime.run_question(
            settings,
            QUESTION,
            thread_id=THREAD,
            paper_ids=[pid],
            source_mode="local",
        )
    trace = json.loads(Path(output["trace"]).read_text(encoding="utf8"))
    timeline = trace["timeline"]
    nodes = [
        "dispatch" if e["kind"] == "graph.dispatch" else e["node"]
        for e in timeline
        if e["kind"] in {"graph.dispatch", "node.finished"}
    ]
    config = {"configurable": {"thread_id": trace["graph"]["checkpoint_thread_id"]}}
    async with AsyncSqliteSaver.from_conn_string(
        str(settings.data_dir / "graph_checkpoints.sqlite3")
    ) as saver:
        graph = build_research_graph(settings, saver)
        history = [s async for s in graph.aget_state_history(config)]
    next_nodes = [n for s in reversed(history) for n in s.next if n != "__start__"]
    _require(nodes == next_nodes, "图检查点和事件顺序不符。")
    _require(
        history[0].next == () and history[0].values["status"] == "ready", "图未完成。"
    )
    _require(transports == ["stdio"] and len(model.calls) == 4, "未走完整本机工具链。")
    _require(mcp_calls == ["search_passages", "read_passage"], "实际 MCP 调用不符。")
    _require(
        model.calls[2]["args"]["facts"][0]["citations"][0]["quote"] == WRONG,
        "未提交预定的错误摘录。",
    )
    verification = [e["status"] for e in timeline if e["kind"] == "answer.verified"]
    _require(verification == ["needs_revision", "delivered"], "引用修正顺序不符。")
    result = output["result"]
    claim = result["claims"][0]
    quote = claim["citations"][0]["quote"]
    _require(
        quote == TEXT
        and claim["citations"][0]["chunk_id"] == model.key
        and "21" not in claim["text"]
        and "12" in claim["text"],
        "最终声明与正确片段不符。",
    )
    final = snapshot(settings.data_dir)
    return {
        "question": QUESTION,
        "source": TEXT,
        "script": "脚本模型，合成 TXT，本机 MCP stdio",
        "nodes": nodes,
        "steps": _steps(trace, observations, model),
        "result": {
            "text": claim["text"],
            "quote": quote,
            "status": result["status"],
            "feedback": model.feedback,
            "verification": verification,
        },
        "database": {
            "initial": initial[0],
            "paper_count": trace["corpus"]["paper_count"],
            "chunks": entry["chunk_count"],
            "checkpoints": len(history),
            "durability": trace["graph"]["durability"],
            "final": final,
        },
        "transport": transports[0],
        "mcp_calls": mcp_calls,
        "model_api_calls": 0,
    }


async def run_flow() -> Row:
    """跑通一次独立样本，按允许字段生成无路径和时间戳的小型记录。"""
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise RuntimeError(f"请使用 {PYTHON}")
    with TemporaryDirectory(prefix="papertrail-example-") as directory:
        return await _execute(Path(directory).resolve())


def main() -> None:
    """默认输出 JSON，指定文件时禁止覆盖旧记录。"""
    if len(sys.argv) > 2:
        raise SystemExit("只支持一个可选的新 JSON 文件名。")
    data = json.dumps(asyncio.run(run_flow()), ensure_ascii=False, indent=2) + "\n"
    _require(len(data.encode()) <= 15000, "执行摘要超过 15 KB。")
    if len(sys.argv) == 2:
        with Path(sys.argv[1]).open("x", encoding="utf8", newline="\n") as stream:
            stream.write(data)
    else:
        print(data)


if __name__ == "__main__":
    main()
