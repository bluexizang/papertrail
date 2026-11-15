"""PaperTrail 命令行、工作台与独立 MCP 服务入口。"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import unittest
from dataclasses import replace
from importlib import metadata
from pathlib import Path

from papertrail.config import ROOT, Settings
from papertrail.errors import error_summary
from papertrail.library import PaperLibrary
from papertrail.mcp_client import connect_library


async def query_tool(settings: Settings, name: str, arguments: dict) -> dict:
    """经独立 MCP 服务执行命令行的检索和原文读取。"""
    async with connect_library(settings) as client:
        return await client.call(name, arguments)


def build_parser() -> argparse.ArgumentParser:
    """定义可以直接复现的命令行参数。"""
    parser = argparse.ArgumentParser(description="PaperTrail 论文研究助手")
    parser.add_argument("--data-dir", type=Path, help="独立论文库目录")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("status", help="查看配置与论文数量，不发起云端请求")
    subparsers.add_parser("test", help="运行离线回归测试，不调用真实模型")
    subparsers.add_parser("mcp-server", help="启动 MCP stdio 服务")
    subparsers.add_parser("scholarly-server", help="启动在线文献 MCP stdio 服务")
    desktop = subparsers.add_parser("desktop", help="启动 Windows 本地程序")
    desktop.add_argument("--port", type=int, default=8765)
    desktop.add_argument("--quiet-console", action="store_true", help=argparse.SUPPRESS)
    folder = subparsers.add_parser("sync-folder", help="递归同步本地知识库文件夹")
    folder.add_argument("path")
    folder.add_argument("--keyword-only", action="store_true")
    serve = subparsers.add_parser("serve", help="启动本地研究工作台")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--open-browser", action="store_true")
    evaluate = subparsers.add_parser("evaluate", help="运行固定检索评测")
    evaluate.add_argument(
        "--mode", choices=["keyword", "dense", "hybrid", "all"], default="all"
    )
    subparsers.add_parser("papers", help="通过 MCP 列出论文")
    importer = subparsers.add_parser("ingest", help="导入一篇 PDF")
    importer.add_argument("path", type=Path)
    importer.add_argument("--keyword-only", action="store_true")
    importer.add_argument("--title", default=None, help="覆盖 PDF 元数据中的论文标题")
    backfill = subparsers.add_parser("embed", help="用云端接口为已有论文补建向量")
    backfill.add_argument("--paper", default=None)
    search = subparsers.add_parser("search", help="通过 MCP 检索论文")
    search.add_argument("query")
    search.add_argument(
        "--mode", choices=["auto", "keyword", "dense", "hybrid"], default="auto"
    )
    search.add_argument("--paper", action="append", default=None)
    reader = subparsers.add_parser("read", help="通过 MCP 查看一个片段")
    reader.add_argument("chunk_id")
    ask = subparsers.add_parser("ask", help="运行 DeepSeek + LangGraph 论文问答")
    ask.add_argument("question")
    ask.add_argument("--paper", action="append", default=None)
    ask.add_argument("--thread", default=None)
    ask.add_argument("--online", action="store_true", help="允许通过 MCP 补充在线文献")
    ask.add_argument(
        "--online-only", action="store_true", help="仅使用在线摘要或元数据"
    )
    ask.add_argument(
        "--task", choices=["answer", "compare", "review"], default="answer"
    )
    resume = subparsers.add_parser("resume", help="从检查点恢复失败任务")
    resume.add_argument("--thread", required=True)
    return parser


def main() -> int:
    """执行命令并只在用户界面展示不含密钥的错误摘要。"""
    arguments = build_parser().parse_args()
    settings = Settings.from_env()
    if arguments.data_dir:
        settings = replace(settings, data_dir=arguments.data_dir.resolve())
    if arguments.command == "test":
        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if result.wasSuccessful() else 1
    try:
        if arguments.command == "desktop":
            from papertrail.desktop import launch_desktop

            launch_desktop(settings, arguments.port)
            return 0
        if arguments.command == "sync-folder":
            from papertrail.folders import FolderLibrary

            print(
                json.dumps(
                    FolderLibrary(settings).sync(
                        arguments.path, arguments.keyword_only
                    ),
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        if arguments.command == "mcp-server":
            from papertrail.mcp_server import create_server

            create_server(settings).run(transport="stdio")
            return 0
        if arguments.command == "scholarly-server":
            from papertrail.scholarly_server import create_scholarly_server

            create_scholarly_server(settings).run(transport="stdio")
            return 0
        if arguments.command == "serve":
            from papertrail.web import serve

            serve(settings, arguments.port, arguments.open_browser)
            return 0
        if arguments.command == "evaluate":
            from papertrail.evaluation import evaluate_retrieval

            output = asyncio.run(evaluate_retrieval(settings, arguments.mode))
            print(json.dumps(output, ensure_ascii=False, indent=2))
            return 0
        if arguments.command == "status":
            library = PaperLibrary(settings)
            try:
                output = {
                    "python": sys.executable,
                    "data_dir": str(settings.data_dir),
                    "deepseek_key_configured": bool(settings.deepseek_api_key),
                    "deepseek_model": settings.deepseek_model,
                    "embedding_configured": settings.embedding_enabled,
                    "retrieval_default": "hybrid"
                    if settings.embedding_enabled
                    else "keyword",
                    "paper_count": len(library.list_papers()),
                    "versions": {
                        name: metadata.version(name)
                        for name in (
                            "langchain",
                            "langgraph",
                            "mcp",
                            "qdrant-client",
                        )
                    },
                }
            finally:
                library.close()
        elif arguments.command in {"ingest", "embed"}:
            library = PaperLibrary(settings)
            try:
                output = (
                    library.ingest(
                        arguments.path, arguments.keyword_only, arguments.title
                    )
                    if arguments.command == "ingest"
                    else {
                        "processed_chunks": library.embed_pending(arguments.paper),
                    }
                )
            finally:
                library.close()
        elif arguments.command == "papers":
            output = asyncio.run(query_tool(settings, "list_papers", {}))
        elif arguments.command == "search":
            output = asyncio.run(
                query_tool(
                    settings,
                    "search_passages",
                    {
                        "query": arguments.query,
                        "mode": arguments.mode,
                        "paper_ids": arguments.paper,
                    },
                )
            )
        elif arguments.command == "read":
            output = asyncio.run(
                query_tool(settings, "read_passage", {"chunk_id": arguments.chunk_id})
            )
        else:
            from papertrail.runtime import run_question

            output = asyncio.run(
                run_question(
                    settings,
                    arguments.question if arguments.command == "ask" else None,
                    thread_id=arguments.thread,
                    paper_ids=arguments.paper if arguments.command == "ask" else None,
                    source_mode=(
                        "online"
                        if arguments.command == "ask" and arguments.online_only
                        else "combined"
                        if arguments.command == "ask" and arguments.online
                        else "local"
                    ),
                    task_type=arguments.task
                    if arguments.command == "ask"
                    else "answer",
                )
            )
            print(output["result"]["markdown"])
            print(f"\n会话：{output['thread_id']}\n报告：{output['report']}")
            return 0
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0
    except Exception as error:
        message = error_summary(
            error,
            (settings.deepseek_api_key, settings.embedding_api_key),
        )
        print(message[:1200], file=sys.stderr)
        return 1
