"""绑定 MCP 生命周期、SQLite 检查点与任务输出文件。"""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from papertrail.agent import build_research_graph, create_chat_model
from papertrail.config import ROOT, Settings
from papertrail.mcp_client import connect_research_tools


async def run_question(
    settings: Settings,
    question: str | None,
    thread_id: str | None = None,
    paper_ids: list[str] | None = None,
    source_mode: str = "local",
    task_type: str = "answer",
    folder_id: str | None = None,
    on_event: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
) -> dict[str, Any]:
    """执行新问题或从现有检查点恢复未完成的任务。

    Parameters
    ----------
    settings : Settings
        本地存储与云端接口配置。
    question : str | None
        新问题；None 表示恢复现有任务。
    thread_id : str | None
        会话标识；新任务可自动生成。
    paper_ids : list[str] | None
        新问题的论文范围。

    Returns
    -------
    dict
        最终答案、节点事件、会话标识和报告文件路径。
    """
    thread_id = thread_id or uuid.uuid4().hex
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", thread_id):
        raise ValueError(
            "thread_id 只能包含 1 到 64 个英文字符、数字、下划线或连字符。"
        )
    if question is not None and not 1 <= len(question.strip()) <= 2000:
        raise ValueError("问题必须为 1 到 2000 个字符。")
    if paper_ids is not None and len(paper_ids) > 5:
        raise ValueError("第一版单个研究任务最多选择 5 篇论文。")
    collection_scope = False
    if question is not None and folder_id and source_mode != "online":
        from papertrail.folders import FolderLibrary

        available = FolderLibrary(settings).current_ids(folder_id)
        if not available:
            raise ValueError("该知识库尚无成功入库的资料。")
        if paper_ids is not None:
            if not set(paper_ids).issubset(available):
                raise ValueError("所选资料不属于当前知识库。")
        else:
            paper_ids = available
            collection_scope = True
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    if source_mode not in {"local", "combined", "online"}:
        raise ValueError("不支持的资料来源。")
    if task_type not in {"answer", "compare", "review"}:
        raise ValueError("不支持的研究任务。")
    if question is None:
        async with AsyncSqliteSaver.from_conn_string(
            str(settings.data_dir / "checkpoints.sqlite3")
        ) as previous:
            saved = await previous.aget_tuple(
                {"configurable": {"thread_id": thread_id}}
            )
            if saved is None:
                raise ValueError("没有该 thread_id 的检查点。")
            values = saved.checkpoint.get("channel_values", {})
            source_mode = values.get("source_mode", "local")
            task_type = values.get("task_type", "answer")
    model = create_chat_model(settings)
    async with connect_research_tools(
        settings, online=source_mode != "local"
    ) as client:
        tools = await client.tools()
        if source_mode == "online":
            tools = [
                tool for tool in tools if tool.name in {"search_papers", "get_metadata"}
            ]
        inventory = await client.call("list_papers", {})
        if not inventory.get("total") and source_mode == "local":
            raise ValueError("论文库为空，请先使用 ingest 导入 PDF。")
        async with AsyncSqliteSaver.from_conn_string(
            str(settings.data_dir / "checkpoints.sqlite3")
        ) as checkpointer:
            graph = build_research_graph(
                settings, client, tools, model, event_sink=on_event
            ).compile(
                checkpointer=checkpointer,
            )
            configuration = {
                "configurable": {"thread_id": thread_id},
                "recursion_limit": 24,
            }
            if question is None:
                snapshot = await graph.aget_state(configuration)
                if not snapshot.values:
                    raise ValueError("没有该 thread_id 的检查点。")
                initial = None
            else:
                initial = {
                    "question": question,
                    "paper_ids": paper_ids,
                    "messages": [],
                    "evidence": {},
                    "model_rounds": 0,
                    "retrieval_rounds": 0,
                    "events": [],
                    "draft": {},
                    "result": {},
                    "token_usage": {},
                    "source_mode": source_mode,
                    "task_type": task_type,
                    "collection_scope": collection_scope,
                }
            try:
                state = await graph.ainvoke(initial, config=configuration)
            except Exception as error:
                raise RuntimeError(
                    f"任务 {thread_id} 中断：{type(error).__name__}: {error}。"
                    f"可使用 resume --thread {thread_id} 从检查点重试。"
                ) from error
    output = {
        "thread_id": thread_id,
        "question": state["question"],
        "model": settings.deepseek_model,
        "result": state["result"],
        "events": state["events"],
        "model_rounds": state["model_rounds"],
        "retrieval_rounds": state["retrieval_rounds"],
        "token_usage": state.get("token_usage", {}),
        "brief": state.get("brief", {}),
        "source_mode": source_mode,
        "task_type": task_type,
        "folder_id": folder_id,
        "paper_ids": state.get("paper_ids"),
    }
    directory = ROOT / "outputs" / thread_id
    directory.mkdir(parents=True, exist_ok=True)
    report_path: Path = directory / "answer.md"
    report_path.write_text(state["result"]["markdown"], encoding="utf-8")
    (directory / "trace.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    output["report"] = str(report_path)
    return output
