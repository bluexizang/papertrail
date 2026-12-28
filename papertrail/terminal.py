"""持续研究终端：完整历史、可追加额度、思考流和 Markdown 排版。"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import signal
import sqlite3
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

from papertrail.answer_audit import render_audit
from papertrail.budgets import default_limits
from papertrail.config import ROOT, Settings
from papertrail.discussion_attribution import unbound_split_note
from papertrail.errors import failure_feedback
from papertrail.experiment_report import experiment_command
from papertrail.folders import FolderLibrary
from papertrail.jobs import JobStore
from papertrail.knowledge_bases import KnowledgeBaseRegistry
from papertrail.knowledge_scope import single_knowledge_base
from papertrail.library import PaperLibrary
from papertrail.project_commands import prepare_question, project_command
from papertrail.project_lookup import SCOPED_ACTIONS, lookup
from papertrail.project_memory import local_retry_hint, note_prompt, project_overview
from papertrail.project_note_choice import NoteChoice
from papertrail.projects import ProjectStore
from papertrail.research_plan import render_plan
from papertrail.sessions import SessionStore
from papertrail.turn_commands import TURN_COMMANDS, split_turn_command
from papertrail.turn_preview import access_preview
from papertrail.user_memory import ProfilePreview, authorized_profile, memory_command

_SESSION_PAGE = 30

HELP = """# 研究终端

| 命令 | 用途 |
| --- | --- |
| `/sessions [页码]`、`/use 序号` | 每页 30 条，序号对应最近展示的一页 |
| `/use ID`、`/use id:完整ID`、`/new` | 恢复或新建。纯数字 ID 用 id: 前缀 |
| `/access 问题` | 本机预判当轮范围，可带 /fresh 或 /only，不提交问题 |
| `/only 问题` | 只向模型提交本条问题，不提供历史、资料目录或工具取证 |
| `/fresh 问题`、`/no-memory 问题` | 本轮排除个人资料、手记和旧对话，可重读所选论文 |
| `/experiment` | 查看本地实验日志对比用法与合成示例 |
| `/audit [编号]` | 审查本轮事实引文、推断和假设 |
| `/plan` | 查看当前轮次研究计划和就绪步骤 |
| `/project`、`/project create 名称`、`/project list` | 查看、创建、列出本地研究项目 |
| `/project use ID`、`/project add 类型 正文` | 绑定项目、添加研究记录 |
| `/project overview`、`/project constraints` | 项目概览、完整有效约束 |
| `/project history 条目ID`、`/project export` | 版本历史、终端输出 Markdown |
| `/project candidates`、`/project save 假设 1` | 查看候选，保存假设或发现 |
| `/project source 条目ID` | 回查首版依据 |
| `/project check 条目ID` | 复核当前本地索引是否发生变化 |
| `/project matrix-auto`、`/project matrix-cell 论文ID 栏目` | 建表并核对原文 |
| `/project study 论文ID 片段序号 目的` | 按七种目的查看原文与选区 |
| `/project evidence 论文ID 问题` | 从单篇中找候选证据，复制定位码回读 |
| `/project review-agents team 论文ID 问题` | 本机复核，换 single 可串行 |
| `/project challenge 主张` | 从本机资料中找反例、近似方法与混杂条件 |
| `/project asof 日期 [--diff]` | 回到指定日期，另列后续差异 |
| `/project weekly [日期]` | 生成当周组会提纲和配对实验图 |
| `/project audit-source all` | 核查判断来源，预览停用影响，确认后生效 |
| `/memory`、`/memory use 偏好`、`/memory off` | 本机用户资料、预览授权、停止附加 |
| `/project recall 问题` | 根据问题检索项目手记，预览后用 /project send 确认 |
| `/project choose 问题`、`/project more` | 本机检索手记、展开其余候选 |
| `/project peek 1,3` | 本机对照候选全文，保留原编号，不选中或发送 |
| `/project pick 1,3` | 只预览所选手记，核对后用 /project send 确认 |
| `/project retire 条目ID 版本 原因`、`/project retired` | 停用旧版本或列出停用原因 |
| `/project ask 条目ID 问题` | 预览手记提问，确认后发送 |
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
        message = result.get("message", "")
        if (
            result.get("kind") == "answer"
            and result.get("status") == "discussion"
            and message == result.get("markdown")
            and (note := unbound_split_note(message))
        ):
            self.message(f"{note}\n查看详情 · /audit M1", "出处待核", "yellow")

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
    projects: ProjectStore | None = None
    preview: tuple[str | None, str, str | None] | None = None
    note_choices: NoteChoice | None = None
    listed_ids: tuple[str, ...] | None = None
    profile_preview: ProfilePreview | None = None

    def project_store() -> ProjectStore:
        """仅在使用项目功能时打开数据库，项目故障不影响普通问答。"""
        nonlocal projects
        if projects is None:
            projects = ProjectStore(settings.data_dir / "projects.sqlite3")
        return projects

    def project_action(argument: str) -> str:
        """按命令核对来源后执行本地项目操作。"""
        try:
            projects = project_store()
            fields = argument.split(maxsplit=1)
            if fields and fields[0] in SCOPED_ACTIONS:
                if mode == "online":
                    raise ValueError("当前仅限在线来源，不能补查本地论文。")
                permitted = set(papers) if papers is not None else None
                if knowledge_base:
                    registry = KnowledgeBaseRegistry(settings.data_dir)
                    selected = set(registry.paper_ids(knowledge_base))
                    permitted = selected if permitted is None else permitted & selected
                if folder:
                    ids = set(FolderLibrary(settings).current_ids(folder))
                    permitted = ids if permitted is None else permitted & ids
                allowed = None if permitted is None else sorted(permitted)
                return lookup(projects, identifier, argument, allowed)
            if fields and fields[0].lower() == "ask":
                return prepare_question(
                    projects, identifier, fields[1] if len(fields) > 1 else ""
                )
            return project_command(projects, identifier, argument, store)
        except sqlite3.Error as error:
            raise ValueError(
                "研究项目数据库暂不可用，请检查文件权限或占用情况后重试。"
            ) from error

    recent = store.list_sessions(1)
    identifier = arguments.thread or (
        recent[0]["id"]
        if recent and not getattr(arguments, "new", False)
        else uuid.uuid4().hex
    )
    base_settings = settings
    mode, folder, papers, knowledge_base = "local", None, None, None
    active: asyncio.Task | None = None
    running: asyncio.Task[None] | None = None

    def resolve_session(value: str) -> str:
        """序号绑定最后一次展示的顺序，完整编号和前缀不限于该页。"""
        explicit = value.startswith("id:")
        key = value.removeprefix("id:")
        if not explicit and re.fullmatch(r"[0-9]{1,2}", key):
            number = int(key)
            ids = listed_ids
            if ids is None:
                ids = tuple(row["id"] for row in store.list_sessions(_SESSION_PAGE))
            if not 1 <= number <= len(ids):
                raise ValueError("本页没有该序号。纯数字会话 ID 请用 /use id:完整ID。")
            key, explicit = ids[number - 1], True

        matches = store.matching_session_ids(key)
        if key in matches:
            return key
        # 只在本机绑定过项目的会话尚无问答，必须按完整 ID 恢复。
        project_path = settings.data_dir / "projects.sqlite3"
        if project_path.is_file() and project_store().current(key):
            return key
        if not explicit and len(matches) == 1:
            return matches[0]
        raise ValueError("会话不存在或前缀不唯一，请查看 /sessions。")

    def open_session(target: str, *, initial: bool = False) -> None:
        """读取目标会话的完整配置后再切换，任一读取失败都保留原范围。"""
        nonlocal identifier, mode, folder, papers, knowledge_base, settings
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", target):
            raise ValueError("会话ID只能包含字母、数字、下划线和连字符。")
        state = store.get(target) or {}
        scope = state.get("scope", {})
        selected = single_knowledge_base(scope)
        source = scope.get("source_mode", "local")
        folder_id = scope.get("folder_id")
        paper_ids = None if state.get("auto_papers") is True else scope.get("paper_ids")
        preferences = store.preferences(target)
        configured = base_settings
        if "deepseek_thinking" in preferences:
            configured = replace(
                base_settings, deepseek_thinking=preferences["deepseek_thinking"]
            )
        if initial:
            if arguments.online_only:
                source, folder_id, paper_ids = "online", None, None
            elif arguments.online:
                source = "combined"
            if arguments.folder:
                folder_id, paper_ids = arguments.folder, None
        profile = authorized_profile(configured.data_dir, target)
        history = store.history(target, 2)

        identifier, settings = target, configured
        mode, folder, papers, knowledge_base = source, folder_id, paper_ids, selected
        ui.message(
            f"会话：{identifier}\n状态：{state.get('status', '新会话')} · 来源：{mode}"
            f" · 知识库：{knowledge_base or '全部资料'} · RAG库：{folder or '全部'}\n"
            f"思考模式：{'开启' if settings.deepseek_thinking else '关闭'}\n"
            "/project 查看研究项目，/help 查看命令，/exit 退出；预算追加后继续原轮次。",
            "PaperTrail｜证据驱动的科研文献研究助手",
        )
        if profile:
            ui.message(
                "本会话向模型附加用户资料 " + "、".join(profile)
                + "。用 /memory 查看，/memory off 停止。",
                "资料授权",
            )
        ui.history(history)
        path = settings.data_dir / "projects.sqlite3"
        if path.is_file():
            try:
                overview = project_overview(ProjectStore(path), identifier)
                if overview:
                    ui.message(overview, "当前研究项目")
            except (OSError, sqlite3.Error):
                ui.message("项目概览不可用，请稍后用 /project overview 重试。")

    open_session(identifier, initial=True)

    async def run(question: str | None, resume_turn: str | None) -> None:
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
                    job_turn_id=resume_turn,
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

    async def submit(
        question: str | None, *, resume_turn: str | None = None
    ) -> None:
        """交互终端运行时保留输入能力，管道调用保持顺序执行。"""
        nonlocal running
        if ui.console.is_terminal:
            running = asyncio.create_task(run(question, resume_turn))
            await asyncio.sleep(0)
        else:
            await run(question, resume_turn)

    def auto_preview(question: str) -> str:
        """只检查已存在的项目库，不能验证旧手记时不附带任何记录。"""
        nonlocal projects
        try:
            if projects is None:
                path = settings.data_dir / "projects.sqlite3"
                if not path.is_file():
                    return ""
                projects = ProjectStore(path)
            return note_prompt(projects, identifier, question, automatic=True)
        except (OSError, sqlite3.Error):
            ui.message("本地手记不可用，未附加项目记忆。", "项目提醒", "yellow")
            return ""

    def show_retry_hint(prompt: str) -> None:
        """本地条件核对单独显示，确认发送时仍只提交原预览。"""
        hint = local_retry_hint(prompt)
        if hint:
            ui.message(hint, "本机条件核对 · 不随问题发送", "cyan")

    def show_preview(prompt: str, *, automatic: bool = False) -> None:
        """单独显示操作说明，保留用户将要确认的完整原文。"""
        show_retry_hint(prompt)
        hint = ""
        if len(NoteChoice.from_prompt(prompt).entries) > 1:
            hint = "\n手记按上方顺序从 1 编号。用 /project pick 2 只预览第 2 条。"
        if automatic:
            ui.message(
                prompt + "\n\n/project send 连同上方手记发给模型，"
                "/project skip 只发送原问题。" + hint + "\n其他输入取消本次预览。"
                "\n发送内容会保留在会话和追踪中，后续对话可能复用。",
                "跨会话项目提醒 · 尚未发送",
                "yellow",
            )
            return
        ui.message(
            prompt + "\n\n将发给云模型并保留在会话历史和追踪中，"
            "后续对话可能再次使用。\n下一行输入 /project send 确认。"
            + hint + "\n其他输入取消预览。",
            "本地预览 · 尚未发送",
            "yellow",
        )

    async def ask_or_preview(question: str) -> None:
        """相关旧手记仅在本机预览，等待明确选择后才发出问题。"""
        nonlocal preview
        prompt = auto_preview(question)
        if not prompt:
            await submit(question)
            return
        preview = ("", prompt, question)
        show_preview(prompt, automatic=True)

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
            pending_preview, preview = preview, None
            pending_choices, note_choices = note_choices, None
            pending_profile, profile_preview = profile_preview, None
            if running is not None and running.done():
                running = None
            if question == "/exit":
                return 0
            try:
                parts = question.split()
                command = parts[0]
                if running is not None and command not in {
                    "/help",
                    "/plan",
                    "/audit",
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
                elif command == "/access":
                    result = access_preview(question[len(command):])
                    if pending_preview or pending_profile or pending_choices:
                        result += "\n上一条待确认的预览已取消，需要时请重新预览。"
                    ui.message(result, "当轮范围预判 · 仅本机")
                elif command in TURN_COMMANDS:
                    _, content = split_turn_command(question)
                    if not content:
                        raise ValueError(f"请在 {command} 后输入本轮问题。")
                    await submit(question)
                elif command == "/experiment":
                    report = experiment_command(
                        question[len(command):].strip(),
                        settings.data_dir / "exports",
                        identifier,
                    )
                    ui.console.print(Text(report), soft_wrap=True)
                elif command == "/audit":
                    selection = question[len(command):].strip()
                    report = render_audit(store.get(identifier) or {}, selection)
                    ui.console.print(Text(report), soft_wrap=True)
                elif command == "/plan":
                    ui.message(render_plan(store.get(identifier) or {}), "本轮研究计划")
                elif command == "/memory":
                    output, profile_preview = memory_command(
                        settings.data_dir, identifier, question[len(command):].strip(),
                        pending_profile,
                    )
                    ui.message(output, "用户资料 · 本机管理")
                elif command == "/project":
                    argument = question[len(command):].strip()
                    action, *tail = argument.split(maxsplit=1) or [""]
                    action = action.lower()
                    value = tail[0] if tail else ""
                    if action in {"choose", "more"}:
                        if action == "choose":
                            menu = NoteChoice.search(project_store(), identifier, value)
                        elif pending_choices and not value:
                            menu = pending_choices.more()
                        else:
                            raise ValueError("请先用 /project choose 问题 检索手记。")
                        ui.message(
                            menu.display(project_store(), identifier),
                            "项目手记候选 · 仅本机 · 尚未发送",
                        )
                        note_choices = menu
                        continue
                    if action == "peek":
                        if not pending_choices:
                            raise ValueError("请先用 /project choose 问题 检索手记。")
                        ui.message(
                            pending_choices.peek(project_store(), identifier, value),
                            "手记全文对照 · 仅本机",
                        )
                        note_choices = pending_choices
                        continue
                    if action == "pick":
                        menu = pending_choices
                        if pending_preview:
                            menu = NoteChoice.from_prompt(pending_preview[1])
                        if not menu:
                            raise ValueError("请先用 /project choose 问题 检索手记。")
                        output = menu.pick(value).preview(project_store(), identifier)
                        show_preview(output)
                        preview = (None, output, None)
                        continue
                    if argument.lower() in {"send", "skip"}:
                        if not pending_preview:
                            raise ValueError(
                                "预览无效，请重新使用 /project ask 或 recall。"
                                "候选列表须先用 /project pick 选择。"
                            )
                        request, prompt, original = pending_preview
                        if argument.lower() == "skip":
                            if original is None:
                                raise ValueError("仅跨会话自动提醒支持跳过。")
                            await submit(original)
                            continue
                        if original is not None:
                            refreshed = auto_preview(original)
                        elif request is not None:
                            refreshed = project_action(request)
                        else:
                            refreshed = NoteChoice.from_prompt(prompt).preview(
                                project_store(), identifier
                            )
                        if refreshed != prompt:
                            raise ValueError("手记已更新，请重新预览。")
                        await submit(prompt)
                        continue
                    if argument.split(maxsplit=1)[:1] == ["review-agents"]:
                        output = await asyncio.to_thread(project_action, argument)
                    else:
                        output = project_action(argument)
                    if len(parts) > 1 and parts[1].lower() in {"ask", "recall"}:
                        preview = (argument, output, None)
                        show_preview(output)
                    elif len(parts) > 1 and parts[1].lower() in {
                        *SCOPED_ACTIONS,
                        "export", "matrix", "review", "reviews", "brief", "brief-save",
                        "feed", "feed-save", "feed-stop", "feed-status",
                        "record-run", "record-run-save", "show-run",
                        "audit-run", "audit-run-save", "weekly", "weekly-save",
                        "defense", "defense-answer", "merge", "materials",
                    }:
                        ui.console.print(Text(output), soft_wrap=True)
                    else:
                        ui.message(output, "本地研究项目")
                elif command == "/sessions":
                    page = parts[1] if len(parts) == 2 else "1"
                    if len(parts) > 2 or not re.fullmatch(r"[1-9][0-9]{0,8}", page):
                        raise ValueError("用法：/sessions [页码]，从第 1 页开始。")
                    sessions = store.list_sessions(
                        _SESSION_PAGE, offset=(int(page) - 1) * _SESSION_PAGE
                    )
                    if not sessions and page != "1":
                        raise ValueError("该页没有会话，原列表序号保持不变。")
                    table = Table(title=f"本地会话 · 第 {page} 页")
                    for label in ("序号", "ID", "轮次", "状态", "标题"):
                        table.add_column(label)
                    for index, item in enumerate(sessions, 1):
                        table.add_row(
                            str(index),
                            item["id"],
                            str(item["turns"]),
                            str(item["status"]),
                            item["title"][:70],
                        )
                    ui.console.print(table)
                    listed_ids = tuple(item["id"] for item in sessions)
                elif command == "/use":
                    if len(parts) != 2:
                        raise ValueError("用法：/use 会话ID或列表序号")
                    open_session(resolve_session(parts[1]))
                elif command == "/new":
                    open_session(uuid.uuid4().hex)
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
                        jobs = JobStore(settings.data_dir)
                        if jobs.uses_library(knowledge_base_id=parts[2]):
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
                            turn = state.get("turn_id")
                            if not isinstance(turn, str) or not turn.strip():
                                raise ValueError(
                                    "额度已更新，缺少原轮次编号，未自动恢复。请核对会话历史。"
                                )
                            await submit(None, resume_turn=turn)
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
                        await ask_or_preview("\n".join(lines))
                elif question.startswith("/"):
                    ui.message("未识别的命令，请使用 /help。")
                else:
                    await ask_or_preview(question)
            except sqlite3.Error:
                message = (
                    f"读取会话失败，当前会话仍为 {identifier}，请重试。"
                    if command in {"/use", "/new"}
                    else "本机数据库暂不可用，请重新预览后再确认。"
                )
                ui.message(message, "命令反馈", "yellow")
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
