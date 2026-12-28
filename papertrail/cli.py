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

from papertrail.config import FLASH_MODEL, ROOT, Settings
from papertrail.errors import error_summary
from papertrail.library import PaperLibrary
from papertrail.mcp_client import connect_library, connect_scholarly
from papertrail.terminal import ResearchTerminal, chat_loop


async def query_tool(settings: Settings, name: str, arguments: dict) -> dict:
    """经独立 MCP 服务执行命令行的检索和原文读取。"""
    async with connect_library(settings) as client:
        return await client.call(name, arguments)


async def query_web_tool(settings: Settings, name: str, arguments: dict) -> dict:
    """单独使用网页工具，不启动聊天模型。"""
    async with connect_scholarly(settings) as client:
        return await client.call(name, arguments)


def build_parser() -> argparse.ArgumentParser:
    """定义可以直接复现的命令行参数。"""
    parser = argparse.ArgumentParser(
        description="PaperTrail 证据驱动的科研文献研究助手"
    )
    parser.add_argument("--data-dir", type=Path, help="独立论文库目录")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("status", help="查看配置与论文数量，不发起云端请求")
    test = subparsers.add_parser("test", help="运行离线回归测试，不调用真实模型")
    test.add_argument(
        "--suite",
        choices=["all", "failures", "runtime", "workflow", "interview"],
        default="all",
    )
    subparsers.add_parser("graph", help="输出实际 LangGraph 状态图，不调用云服务")
    chat = subparsers.add_parser("chat", help="进入持续科研对话")
    chat.add_argument("--thread", default=None)
    chat.add_argument("--new", action="store_true", help="新建会话，不恢复最近会话")
    chat.add_argument("--folder", default=None)
    chat.add_argument("--online", action="store_true")
    chat.add_argument("--online-only", action="store_true")
    session = subparsers.add_parser("session", help="查看持久会话与研究笔记")
    session.add_argument("thread")
    subparsers.add_parser("mcp-server", help="启动 MCP stdio 服务")
    subparsers.add_parser("scholarly-server", help="启动在线文献 MCP stdio 服务")
    web_search = subparsers.add_parser("web-search", help="联网搜索网页，无需聊天模型")
    web_search.add_argument("query")
    web_search.add_argument("--limit", type=int, default=5)
    web_search.add_argument("--domain", action="append", default=None)
    web_open = subparsers.add_parser("web-open", help="读取网页正文窗口")
    web_open.add_argument("url")
    web_open.add_argument("--start", type=int, default=0)
    web_open.add_argument("--length", type=int, default=6000)
    web_open.add_argument("--snapshot", default=None)
    web_find = subparsers.add_parser("web-find", help="在正文快照中查找")
    web_find.add_argument("snapshot_id")
    web_find.add_argument("query")
    desktop = subparsers.add_parser("desktop", help="启动 Windows 本地程序")
    desktop.add_argument("--port", type=int, default=8765)
    desktop.add_argument("--quiet-console", action="store_true", help=argparse.SUPPRESS)
    folder = subparsers.add_parser("sync-folder", help="递归同步本地知识库文件夹")
    folder.add_argument("path")
    folder.add_argument("--keyword-only", action="store_true")
    folder.add_argument("--knowledge-base", default="default")
    serve = subparsers.add_parser("serve", help="启动本地研究工作台")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--open-browser", action="store_true")
    evaluate = subparsers.add_parser("evaluate", help="运行固定检索评测")
    evaluate.add_argument(
        "--mode", choices=["keyword", "dense", "hybrid", "all"], default="all"
    )
    evaluate.add_argument(
        "--suite", default=None, help="统一工程评测套件；省略时兼容原检索评测"
    )
    evaluate.add_argument("--prepare", action="store_true", help="构建冻结文本基准")
    evaluate.add_argument("--dataset", default=None)
    evaluate.add_argument("--output", default="outputs/evaluations/engineering/current")
    evaluate.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    evaluate.add_argument("--groups", default=None, help="逗号分隔实验组")
    evaluate.add_argument("--count", type=int, default=120)
    evaluate.add_argument("--limit", type=int, default=0)
    evaluate.add_argument("--repeats", type=int, default=1)
    evaluate.add_argument("--seed", type=int, default=42)
    evaluate.add_argument("--top-k", type=int, default=5)
    evaluate.add_argument("--timeout", type=float, default=None)
    evaluate.add_argument(
        "--trace", default=None, help="仅分析已有 trace，不重新执行任务"
    )
    evaluate.add_argument("--allow-api", action="store_true")
    evaluate.add_argument(
        "--stage", choices=["all", "audit", "retrieval", "generation", "score"],
        default="all", help="RAG技术选型实验阶段；复用同一冻结协议",
    )
    evaluate.add_argument("--token-budget", type=int, default=None)
    evaluate.add_argument("--cost-budget", type=float, default=None)
    evaluate.add_argument(
        "--source-mode", choices=["local", "combined"], default="combined"
    )
    evaluate.add_argument("--corpus", default=None, help="ScholarQA 独立候选正文目录")
    evaluate.add_argument(
        "--allow-web-search",
        action="store_true",
        help="ScholarQA 开放通用网页工具，需要已配置的 Tavily Key",
    )
    evaluate.add_argument("--case-id", action="append", default=None)
    evaluate.add_argument(
        "--judge-model", choices=[FLASH_MODEL], default=None,
        help="ScholarQA 裁判模型；仅支持 deepseek-flash"
    )
    evaluate.add_argument(
        "--score-from", default=None, help="复用既有生成记录，在新输出目录重新评分"
    )
    evaluate.add_argument(
        "--workers", type=int, default=1, help="ScholarQA 独立进程并行数，最多4"
    )
    evaluate.add_argument(
        "--reuse-from", action="append", default=[], help="复用已完成且协议一致的题目"
    )
    subparsers.add_parser("papers", help="通过 MCP 列出论文")
    importer = subparsers.add_parser("ingest", help="导入一篇 PDF")
    importer.add_argument("path", type=Path)
    importer.add_argument("--keyword-only", action="store_true")
    importer.add_argument("--title", default=None, help="覆盖 PDF 元数据中的论文标题")
    importer.add_argument("--knowledge-base", default="default")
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
    ask = subparsers.add_parser("ask", help="向持续研究会话发送一条消息")
    ask.add_argument("question")
    ask.add_argument("--paper", action="append", default=None)
    ask.add_argument("--thread", default=None)
    ask.add_argument("--folder", default=None)
    ask.add_argument("--online", action="store_true", help="允许通过 MCP 补充在线文献")
    ask.add_argument(
        "--online-only", action="store_true", help="仅使用在线文献和网页来源"
    )
    ask.add_argument(
        "--task", choices=["answer", "compare", "review"], default="answer"
    )
    resume = subparsers.add_parser("resume", help="从持久状态恢复中断步骤")
    resume.add_argument("--thread", required=True)
    return parser


def main() -> int:
    """执行命令并只在用户界面展示不含密钥的错误摘要。"""
    arguments = build_parser().parse_args()
    if arguments.command == "test":
        if arguments.suite == "interview":
            from scripts.interview_demo import main as interview_main

            return interview_main()
        (ROOT / ".runtime").mkdir(exist_ok=True)
        if arguments.suite == "workflow":
            from scripts.verify_research_workflow import main as workflow_main

            return workflow_main()
        # 临时评测目录的父目录不会随 Git 检出，离线回归无需读取个人配置。
        (ROOT / "outputs").mkdir(exist_ok=True)
        if arguments.suite == "runtime":
            from evaluation.runtime_benchmark import run_benchmark

            return run_benchmark()
        if arguments.suite == "failures":
            from tests.failure_suite import run_failure_suite

            return run_failure_suite()
        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if result.wasSuccessful() else 1
    settings = Settings.from_env()
    if arguments.data_dir:
        settings = replace(settings, data_dir=arguments.data_dir.resolve())
    try:
        if arguments.command == "graph":
            from papertrail.graph import build_research_graph

            print(build_research_graph(settings).get_graph().draw_mermaid())
            return 0
        if arguments.command == "chat":
            return asyncio.run(chat_loop(settings, arguments))
        if arguments.command == "session":
            from papertrail.sessions import SessionStore

            state = SessionStore(settings.data_dir).get(arguments.thread)
            if not state:
                raise ValueError("未找到会话。")
            print(
                json.dumps(
                    {key: state[key] for key in ("status", "scope", "notes", "result")},
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        if arguments.command == "desktop":
            from papertrail.desktop import launch_desktop

            launch_desktop(settings, arguments.port)
            return 0
        if arguments.command == "sync-folder":
            from papertrail.folders import FolderLibrary
            from papertrail.knowledge_bases import KnowledgeBaseRegistry

            registry = KnowledgeBaseRegistry(settings.data_dir)
            registry.paper_ids(arguments.knowledge_base)
            result = FolderLibrary(settings).sync(
                arguments.path, arguments.keyword_only
            )
            registry.add_papers(
                arguments.knowledge_base,
                [item["paper_id"] for item in result["files"] if item["paper_id"]],
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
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
            if arguments.suite or arguments.prepare:
                from evaluation.runner import cli_run

                result = cli_run(arguments)
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return int(
                    arguments.suite == "scholarqa"
                    and not arguments.prepare
                    and result.get("run_status") != "completed"
                )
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
                    "model_adapter": "langchain-deepseek",
                    "thinking_enabled": settings.deepseek_thinking,
                    "max_output_tokens": settings.max_output_tokens,
                    "max_context_tokens": settings.max_context_tokens,
                    "turn_token_budget": settings.turn_token_budget,
                    "session_token_budget": settings.session_token_budget,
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
                            "langgraph-checkpoint-sqlite",
                            "langchain-core",
                            "langchain-openai",
                            "langchain-deepseek",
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
            if arguments.command == "ingest" and output.get("paper_id"):
                from papertrail.knowledge_bases import KnowledgeBaseRegistry

                registry = KnowledgeBaseRegistry(settings.data_dir)
                registry.paper_ids(arguments.knowledge_base)
                registry.add_papers(arguments.knowledge_base, [output["paper_id"]])
        elif arguments.command in {"web-search", "web-open", "web-find"}:
            if arguments.command == "web-search":
                name, parameters = (
                    "search_web",
                    {
                        "query": arguments.query,
                        "limit": arguments.limit,
                        "domains": arguments.domain,
                    },
                )
            elif arguments.command == "web-open":
                name, parameters = (
                    "open_webpage",
                    {
                        "url": arguments.url,
                        "start": arguments.start,
                        "length": arguments.length,
                        "snapshot_id": arguments.snapshot,
                    },
                )
            else:
                name, parameters = (
                    "find_in_webpage",
                    {"snapshot_id": arguments.snapshot_id, "query": arguments.query},
                )
            output = asyncio.run(query_web_tool(settings, name, parameters))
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

            ui = ResearchTerminal()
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
                    folder_id=arguments.folder if arguments.command == "ask" else None,
                    on_event=ui.event,
                )
            )
            ui.answer(output["result"])
            print(f"\n会话：{output['thread_id']}\n报告：{output['report']}")
            return 0
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0
    except Exception as error:
        message = error_summary(
            error,
            (
                settings.deepseek_api_key,
                settings.embedding_api_key,
                settings.tavily_api_key,
            ),
        )
        print(message[:1200], file=sys.stderr)
        return 1
