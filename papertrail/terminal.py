"""持续研究终端：完整历史、可追加额度、思考流和 Markdown 排版。"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import signal
import uuid
from dataclasses import replace
from typing import Any

from rich.console import Console
from rich.json import JSON
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from papertrail.budgets import default_limits
from papertrail.config import ROOT, Settings
from papertrail.errors import failure_feedback
from papertrail.folders import FolderLibrary
from papertrail.jobs import JobStore
from papertrail.knowledge_bases import KnowledgeBaseRegistry
from papertrail.library import PaperLibrary
from papertrail.sessions import SessionStore

HELP = """# 研究终端

| 命令 | 用途 |
| --- | --- |
| `/sessions`、`/use ID或序号`、`/new` | 列出、恢复、新建会话 |
| `/history [条数或all]`、`/notes`、`/context` | 历史、笔记与上下文规划 |
| `/scope [local/combined/online]`、`/folder 库ID` | 来源范围 |
| `/kb list/create/use/delete` | 与桌面共用知识库 |
| `/budget` | 查看单次、整轮、会话额度与使用量 |
| `/budget add tokens 1000000` | 给本轮追加100万Token，预算暂停时自动继续 |
| `/budget add session 5000000` | 给会话追加500万Token |
| `/budget add models 20` | 追加模型次数；也支持searches、tools |
| `/budget set output 65536` | 设置输出；也支持context、tokens、session等 |
| `/resume` | 恢复原轮次，不重做已提交的工具 |
| `/thinking on/off` | 开关模型思考 |
| `/thinking full/brief/hide` | 完整、摘录或隐藏推理显示 |
| `/tools on/off` | 显示或隐藏工具观察 |
| `/cancel` | 取消当前执行并保存状态，之后可/resume |
| `/trace [tools/reasoning/all]` | 阅读本地运行记录 |
| `/paste` | 多行输入，以/send提交、/cancel取消 |
| `/exit` | 退出；下次自动恢复最近会话 |
"""


class ResearchTerminal:
    """只展示真实事件；实时片段结束后留下完整可滚动的推理。"""

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console(highlight=False, markup=False)
        self.thinking_display = "full"
        self.show_tools = True
        self.reasoning = ""
        self.text = ""
        self.live: Live | None = None

    def message(self, text: str, title: str = "状态", style: str = "cyan") -> None:
        """输出不会将用户文本解释为 Rich 标记的状态块。"""
        self.console.print(Panel(Text(text), title=title, border_style=style))

    def finish_stream(self) -> None:
        """关闭实时视图，按显示设置保存终端中的推理正文。"""
        if self.live:
            self.live.stop()
            self.live = None
        if self.reasoning and self.thinking_display != "hide":
            text = self.reasoning
            if self.thinking_display == "brief" and len(text) > 600:
                text = text[:600] + "\n\n……完整内容可用 /trace reasoning 查看。"
            self.console.print(
                Panel(
                    Markdown(text), title="模型推理 · 服务实际返回", border_style="dim"
                )
            )
        self.reasoning = ""

    def refresh_stream(self) -> None:
        """立即应用显示设置，不必等下一段模型数据到达。"""
        if not self.console.is_terminal or not (self.reasoning or self.text):
            return
        text = self.text[-1600:]
        if self.thinking_display != "hide":
            text = self.reasoning[-1600:] + ("\n\n" + text if text else "")
        placeholder = (
            "推理显示已隐藏。" if self.thinking_display == "hide" else "正在思考……"
        )
        panel = Panel(Text(text or placeholder), title="实时片段", border_style="dim")
        if self.live is None:
            self.live = Live(
                panel, console=self.console, transient=True, auto_refresh=False
            )
            self.live.start()
        self.live.update(panel, refresh=True)

    async def event(self, value: dict[str, Any]) -> None:
        """接收模型、工具与上下文规划事件。"""
        activity = value.get("activity")
        if activity == "context_built":
            self.console.print(
                Text(
                    f"上下文约 {value['estimated_input_tokens']:,}"
                    f"/{value['input_token_limit']:,} Token"
                    f" · 移出 {value['omitted_turns']} 轮"
                    f" · 收缩 {value['compacted_observations']} 条观察",
                    style="dim",
                )
            )
        elif activity == "model_started":
            self.reasoning, self.text = "", ""
            self.console.rule("模型处理中", style="cyan")
        elif activity in {"model_reasoning_delta", "model_text_delta"}:
            if activity == "model_reasoning_delta":
                self.reasoning += value["text"]
            else:
                self.text += value["text"]
            self.refresh_stream()
        elif activity == "model_finished":
            self.finish_stream()
            if value.get("tool_calls") and self.text.strip():
                self.console.print(Panel(Markdown(self.text), title="模型说明"))
            self.text = ""
        elif activity == "model_truncated":
            self.finish_stream()
            self.message("输出被截断，原始片段与用量已保存。", "未完成", "yellow")
        elif activity == "tool_started" and self.show_tools:
            text = (
                "整理回答并核对引用"
                if value["tool"] == "respond"
                else json.dumps(
                    value.get("arguments", {}), ensure_ascii=False, indent=2
                )[:1200]
            )
            self.console.print(
                Panel(Text(text), title="工具 · " + value["tool"], border_style="blue")
            )
        elif activity == "tool_finished" and self.show_tools:
            self.console.print(
                Text(
                    f"{value['tool']} 完成 · "
                    f"工作证据 {value.get('evidence_count', 0)} 条",
                    style="dim",
                )
            )
            if value.get("observation") and value["tool"] != "respond":
                self.console.print(
                    Panel(
                        Text(value["observation"][:700]),
                        title="工具观察摘录",
                        border_style="dim",
                    )
                )
        elif activity == "tool_rejected":
            self.message(value["tool"] + "：" + value["reason"], "工具反馈", "yellow")
        elif activity in {"answer_verification_failed", "answer_verification_passed"}:
            self.message(
                value["message"],
                "引用校验",
                "yellow" if activity.endswith("failed") else "green",
            )

    def answer(self, result: dict[str, Any], title: str = "助手") -> None:
        """按 Markdown 渲染回答、引用表格或明确的暂停状态。"""
        title = {
            "paused": "预算暂停",
            "incomplete": "未完成",
            "question": "等待你补充",
        }.get(result.get("kind"), title)
        self.console.print(
            Panel(
                Markdown(
                    result.get("markdown") or result.get("message") or "尚无回复。"
                ),
                title=title,
                border_style="green",
            )
        )

    def history(self, rows: list[dict[str, Any]]) -> None:
        """显示用户问答，不把中间工具消息混进聊天正文。"""
        if not rows:
            self.message("当前会话还没有历史消息。")
        for index, row in enumerate(rows, 1):
            self.console.rule(
                f"历史 {index} · {row.get('status', 'ready')}", style="dim"
            )
            self.console.print(
                Panel(Text(row["question"]), title="你", border_style="cyan")
            )
            if row["answer"]:
                self.answer({"markdown": row["answer"]}, "助手 · 历史")

    def budget(self, store: SessionStore, identifier: str, settings: Settings) -> None:
        """区分实际使用量、未确认请求预留与各层额度。"""
        state = store.get(identifier) or {}
        budget = store.budget(identifier, state)
        limits = state.get("limits", default_limits(settings))
        preferences = budget["preferences"]
        table = Table(title="研究额度 · 达到后暂停，可追加继续")
        for label in ("资源", "已使用", "上限"):
            table.add_column(label)
        for label, used, maximum in (
            ("本轮Token", budget["turn_used"], limits["tokens"]),
            ("会话Token", budget["session_used"], budget["session_limit"]),
            ("模型调用", state.get("model_rounds", 0), limits["models"]),
            ("搜索", state.get("search_calls", 0), limits["searches"]),
            ("工具", state.get("tool_calls", 0), limits["tools"]),
        ):
            table.add_row(label, f"{used:,}", f"{maximum:,}")
        table.add_row(
            "单次输出",
            "—",
            f"{preferences.get('max_output_tokens', settings.max_output_tokens):,}",
        )
        table.add_row(
            "上下文窗口",
            "—",
            f"{preferences.get('max_context_tokens', settings.max_context_tokens):,}",
        )
        self.console.print(table)
        if budget["held_tokens"]:
            self.console.print(
                Text(
                    f"其中 {budget['held_tokens']:,} Token "
                    "是未报告用量请求的估算预留，不是服务账单。",
                    style="yellow",
                )
            )


async def chat_loop(settings: Settings, arguments: argparse.Namespace) -> int:
    """恢复最近会话，执行本地命令或向同一研究会话发送消息。"""
    from papertrail.runtime import run_question

    store = SessionStore(
        settings.data_dir,
        settings.max_context_characters,
        settings.session_token_budget,
    )
    ui = ResearchTerminal()
    recent = store.list_sessions(1)
    identifier = arguments.thread or (
        recent[0]["id"]
        if recent and not getattr(arguments, "new", False)
        else uuid.uuid4().hex
    )
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", identifier):
        raise ValueError("会话ID只能包含字母、数字、下划线和连字符。")
    base_settings = settings
    mode, folder, papers, knowledge_base = "local", None, None, None
    active: asyncio.Task | None = None
    running: asyncio.Task[None] | None = None

    def load_scope() -> None:
        nonlocal mode, folder, papers, knowledge_base, settings
        settings = base_settings
        scope = (store.get(identifier) or {}).get("scope", {})
        mode, folder, papers = (
            scope.get("source_mode", "local"),
            scope.get("folder_id"),
            scope.get("paper_ids"),
        )
        knowledge_base = scope.get("knowledge_base_id")
        preferences = store.preferences(identifier)
        if "deepseek_thinking" in preferences:
            settings = replace(
                settings, deepseek_thinking=preferences["deepseek_thinking"]
            )

    def show_session() -> None:
        state = store.get(identifier) or {}
        ui.message(
            f"会话：{identifier}\n状态：{state.get('status', '新会话')} · 来源：{mode}"
            f" · 知识库：{knowledge_base or '全部资料'} · RAG库：{folder or '全部'}\n"
            f"思考模式：{'开启' if settings.deepseek_thinking else '关闭'}\n"
            "/help 查看命令，/exit 退出；预算追加后继续原轮次。",
            "PaperTrail｜证据驱动的科研文献研究助手",
        )
        ui.history(store.history(identifier, 2))

    load_scope()
    if arguments.online_only:
        mode, folder, papers = "online", None, None
    elif arguments.online:
        mode = "combined"
    if arguments.folder:
        folder, papers = arguments.folder, None
    show_session()

    async def run(question: str | None) -> None:
        nonlocal active
        try:
            active = asyncio.create_task(
                run_question(
                    settings,
                    question,
                    thread_id=identifier,
                    source_mode=mode,
                    paper_ids=papers,
                    folder_id=folder,
                    on_event=ui.event,
                    knowledge_base_id=knowledge_base,
                )
            )
            output = await active
            ui.finish_stream()
            ui.answer(output["result"])
            ui.budget(store, identifier, settings)
            ui.console.print(Text("运行记录：" + output.get("trace", ""), style="dim"))
        except asyncio.CancelledError:
            ui.finish_stream()
            ui.message("已暂停；输入 /resume 可恢复。", "暂停", "yellow")
        except Exception as error:
            ui.finish_stream()
            ui.message(
                failure_feedback(
                    error,
                    (
                        settings.deepseek_api_key,
                        settings.embedding_api_key,
                        settings.tavily_api_key,
                    ),
                ),
                "执行反馈",
                "red",
            )
        finally:
            active = None

    async def submit(question: str | None) -> None:
        """交互终端运行时保留输入能力，管道调用保持顺序执行。"""
        nonlocal running
        if ui.console.is_terminal:
            running = asyncio.create_task(run(question))
            await asyncio.sleep(0)
        else:
            await run(question)

    previous_handler: Any = None
    if ui.console.is_terminal:
        previous_handler = signal.getsignal(signal.SIGINT)

        def interrupt(signum: int, frame: Any) -> None:
            if active is not None:
                active.cancel()
            else:
                raise KeyboardInterrupt

        signal.signal(signal.SIGINT, interrupt)
    try:
        while True:
            try:
                question = (await asyncio.to_thread(input, "你> ")).strip()
            except (EOFError, KeyboardInterrupt):
                return 0
            if not question:
                continue
            if running is not None and running.done():
                running = None
            if question == "/exit":
                return 0
            try:
                parts = question.split()
                command = parts[0]
                if running is not None and command not in {
                    "/help",
                    "/thinking",
                    "/tools",
                    "/cancel",
                    "/budget",
                }:
                    ui.message(
                        "模型正在执行，可切换推理/工具显示、查看预算，"
                        "或用 /cancel 暂停后继续。"
                    )
                    continue
                if running is not None and command == "/budget" and len(parts) > 1:
                    ui.message("请先 /cancel 暂停，再修改额度并 /resume。")
                    continue
                if command == "/help":
                    ui.console.print(Markdown(HELP))
                elif command == "/sessions":
                    table = Table(title="本地会话")
                    for label in ("序号", "ID", "轮次", "状态", "标题"):
                        table.add_column(label)
                    for index, item in enumerate(store.list_sessions(), 1):
                        table.add_row(
                            str(index),
                            item["id"],
                            str(item["turns"]),
                            str(item["status"]),
                            item["title"][:70],
                        )
                    ui.console.print(table)
                elif command == "/use":
                    if len(parts) != 2:
                        raise ValueError("用法：/use 会话ID或列表序号")
                    sessions = store.list_sessions()
                    key = parts[1]
                    choices = [
                        item
                        for item in sessions
                        if item["id"] == key or item["id"].startswith(key)
                    ]
                    if key.isdigit() and 1 <= int(key) <= len(sessions):
                        choices = [sessions[int(key) - 1]]
                    if len(choices) != 1:
                        raise ValueError("会话不存在或前缀不唯一，请查看 /sessions。")
                    identifier = choices[0]["id"]
                    load_scope()
                    show_session()
                elif command == "/new":
                    identifier = uuid.uuid4().hex
                    load_scope()
                    show_session()
                elif command == "/history":
                    count = (
                        10000
                        if len(parts) > 1 and parts[1] == "all"
                        else int(parts[1])
                        if len(parts) > 1
                        else 6
                    )
                    if not 1 <= count <= 10000:
                        raise ValueError("历史条数应为1–10000或all。")
                    ui.history(store.history(identifier, count))
                elif command == "/notes":
                    ui.console.print(
                        JSON.from_data((store.get(identifier) or {}).get("notes", {}))
                    )
                elif command == "/context":
                    state = store.get(identifier) or {}
                    ui.console.print(
                        JSON.from_data(
                            {
                                "scope": state.get("scope"),
                                "working_messages": len(state.get("messages", [])),
                                "metrics": state.get("context_metrics", {}),
                                "history_turns": len(store.history(identifier, 10000)),
                                "notice": "视图之外的完整内容仍在历史与证据档案中。",
                            }
                        )
                    )
                elif command == "/scope":
                    if len(parts) == 2 and parts[1] in {"local", "combined", "online"}:
                        mode = parts[1]
                        if mode == "online":
                            folder, papers = None, None
                    elif len(parts) != 1:
                        raise ValueError("用法：/scope local|combined|online")
                    ui.message(f"资料来源：{mode} · 引用库：{folder or '全部资料'}")
                elif command == "/folder":
                    if len(parts) != 2:
                        raise ValueError("用法：/folder 引用库ID")
                    FolderLibrary(settings).current_ids(parts[1])
                    folder, papers, mode = parts[1], None, "local"
                    ui.message("下一条消息使用引用库：" + folder + "；已有历史保留。")
                elif command == "/kb":
                    registry = KnowledgeBaseRegistry(settings.data_dir)
                    if len(parts) == 1 or parts[1] == "list":
                        library = PaperLibrary(settings)
                        try:
                            existing = [
                                item["paper_id"] for item in library.list_papers()
                            ]
                        finally:
                            library.close()
                        table = Table(title="共享知识库")
                        table.add_column("ID")
                        table.add_column("名称")
                        table.add_column("资料")
                        for item in registry.list(existing):
                            table.add_row(
                                item["id"], item["name"], str(item["paper_count"])
                            )
                        ui.console.print(table)
                    elif parts[1] == "create" and len(parts) >= 3:
                        item = registry.create(" ".join(parts[2:]))
                        ui.message(
                            f"已创建知识库：{item['name']} · {item['id']}。"
                            f"用 /kb use {item['id']} 切换。"
                        )
                    elif parts[1] == "use" and len(parts) == 3:
                        registry.paper_ids(parts[2])
                        knowledge_base, folder, papers = parts[2], None, None
                        ui.message("下一条消息使用知识库：" + knowledge_base)
                    elif parts[1] == "delete" and len(parts) == 3:
                        active_jobs = [
                            job
                            for job in JobStore(settings.data_dir).list()
                            if job["status"] in {"queued", "running"}
                            and job["payload"].get("knowledge_base_id") == parts[2]
                        ]
                        if active_jobs:
                            raise ValueError(
                                "该知识库正在被桌面研究或导入任务使用，请任务结束后再删除。"
                            )
                        result = registry.delete(parts[2])
                        if knowledge_base == parts[2]:
                            knowledge_base = "default"
                        ui.message(
                            f"已删除知识库分组；{result['preserved_papers']} 份资料"
                            "转入默认库，索引和原件保留。"
                        )
                    else:
                        raise ValueError(
                            "用法：/kb list | create 名称 | use ID | delete ID"
                        )
                elif command == "/thinking":
                    if len(parts) == 2 and parts[1] in {"on", "off"}:
                        settings = replace(settings, deepseek_thinking=parts[1] == "on")
                        if store.get(identifier):
                            store.set_preference(
                                identifier,
                                "deepseek_thinking",
                                settings.deepseek_thinking,
                            )
                    elif len(parts) == 2 and parts[1] in {"full", "brief", "hide"}:
                        ui.thinking_display = parts[1]
                    elif len(parts) != 1:
                        raise ValueError("用法：/thinking on|off|full|brief|hide")
                    ui.refresh_stream()
                    ui.message(
                        f"思考模式：{'开启' if settings.deepseek_thinking else '关闭'}"
                        f" · 显示：{ui.thinking_display}\n"
                        "显示立即生效，生成开关影响下次执行。"
                    )
                elif command == "/tools":
                    if len(parts) != 2 or parts[1] not in {"on", "off"}:
                        raise ValueError("用法：/tools on|off")
                    ui.show_tools = parts[1] == "on"
                elif command == "/cancel":
                    if active is not None:
                        active.cancel()
                        if running is not None:
                            await running
                            running = None
                    else:
                        ui.message("当前没有正在执行的模型任务。")
                elif command == "/budget":
                    if len(parts) == 4 and parts[1] in {"add", "set"}:
                        state = store.adjust_budget(
                            identifier,
                            parts[2],
                            int(parts[3]),
                            replace_value=parts[1] == "set",
                            defaults=default_limits(settings),
                        )
                        ui.budget(store, identifier, settings)
                        if (
                            state.get("status") == "paused"
                            and state.get("result", {}).get("kind") == "paused"
                        ):
                            await submit(None)
                    elif len(parts) == 1:
                        ui.budget(store, identifier, settings)
                    else:
                        raise ValueError("用法：/budget 或 /budget add|set 资源 数量")
                elif command == "/trace":
                    path = ROOT / "outputs" / identifier / "trace.json"
                    if not path.is_file():
                        raise ValueError("尚无该会话的运行记录。")
                    trace = json.loads(path.read_text(encoding="utf-8"))
                    view = parts[1] if len(parts) > 1 else "tools"
                    ui.console.print(Text(str(path), style="dim"))
                    if view == "all":
                        ui.console.print(JSON.from_data(trace))
                    else:
                        for event in trace.get("timeline", []):
                            if (
                                view == "reasoning"
                                and event["kind"] == "model.finished"
                            ):
                                text = (
                                    event.get("response", {})
                                    .get("additional_kwargs", {})
                                    .get("reasoning_content")
                                )
                                if text:
                                    ui.console.print(
                                        Panel(Markdown(text), title="模型推理")
                                    )
                            elif view == "tools" and event["kind"] in {
                                "tool.started",
                                "tool.finished",
                                "tool.decision",
                            }:
                                ui.console.print(
                                    JSON.from_data(
                                        {
                                            key: value
                                            for key, value in event.items()
                                            if key != "response"
                                        }
                                    )
                                )
                                if event.get("response"):
                                    ui.console.print(
                                        Text(
                                            json.dumps(
                                                event["response"], ensure_ascii=False
                                            )[:1500]
                                        )
                                    )
                elif command == "/resume":
                    await submit(None)
                elif command == "/paste":
                    ui.message("逐行输入，/send 提交、/cancel 取消。")
                    lines = []
                    while True:
                        try:
                            line = await asyncio.to_thread(input, "… ")
                        except (EOFError, KeyboardInterrupt):
                            return 0
                        if line in {"/send", "/cancel"}:
                            break
                        lines.append(line)
                    if line == "/send" and "\n".join(lines).strip():
                        await submit("\n".join(lines))
                elif question.startswith("/"):
                    ui.message("未识别的命令，请使用 /help。")
                else:
                    await submit(question)
            except (ValueError, OSError) as error:
                ui.message(str(error), "命令反馈", "yellow")
    finally:
        if running is not None and not running.done():
            if active is not None:
                active.cancel()
            await running
        ui.finish_stream()
        if previous_handler is not None:
            signal.signal(signal.SIGINT, previous_handler)
