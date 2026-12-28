"""验证历史保留、预算账本与真实终端呈现，不调用外部服务。"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import sqlite3
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
    messages_to_dict,
)
from rich.console import Console

from papertrail.config import ROOT, Settings
from papertrail.context import ContextCapacityError, build_context
from papertrail.sessions import SessionStore
from papertrail.terminal import ResearchTerminal, chat_loop


def state_for(question: str = "之前的用户问题", turn: str = "turn-1") -> dict:
    """构造只含合成问答的持久状态。"""
    return {
        "scope": {"paper_ids": None, "folder_id": None, "source_mode": "local"},
        "scope_id": "synthetic-scope",
        "messages": messages_to_dict(
            [
                HumanMessage(content=question),
                AIMessage(content="之前的回答。"),
            ]
        ),
        "evidence": {},
        "notes": {},
        "question": question,
        "turn_id": turn,
        "model_rounds": 1,
        "tool_calls": 0,
        "search_calls": 0,
        "token_usage": {},
        "status": "ready",
        "response_preference": "answer",
        "limits": {"tokens": 2000000, "models": 60, "searches": 60, "tools": 200},
        "budget_baseline": 0,
        "result": {"markdown": "## 之前的结论\n\n**高优先级**\n\n- 需要核对数据划分。"},
    }


class SessionArchiveTests(unittest.TestCase):
    """直接验证真实 SQLite 表和事务边界。"""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.addCleanup(self.temporary.cleanup)
        self.data = Path(self.temporary.name) / "data"

    def test_existing_database_is_upgraded_without_losing_history(self) -> None:
        self.data.mkdir()
        connection = sqlite3.connect(self.data / "sessions.sqlite3")
        connection.executescript(
            "CREATE TABLE sessions(id TEXT PRIMARY KEY,state TEXT,"
            "owner TEXT,lease_until REAL);"
            "CREATE TABLE turns(id TEXT PRIMARY KEY,session_id TEXT,scope TEXT,"
            "question TEXT,"
            "answer TEXT,messages TEXT,created REAL);"
        )
        state = state_for()
        state["messages"][1]["data"]["id"] = "saved-completion"
        state["messages"][1]["data"]["usage_metadata"] = {
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
        }
        state["token_usage"] = {
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
        }
        original = json.dumps(state, ensure_ascii=False)
        connection.execute(
            "INSERT INTO sessions VALUES(?,?,NULL,0)", ("existing", original)
        )
        connection.execute(
            "INSERT INTO turns VALUES(?,?,?,?,?,?,?)",
            (
                state["turn_id"],
                "existing",
                state["scope_id"],
                state["question"],
                state["result"]["markdown"],
                json.dumps(state["messages"]),
                1,
            ),
        )
        connection.commit()
        connection.close()
        store = SessionStore(self.data)
        self.assertEqual(store.get("existing"), state)
        self.assertEqual(store.history("existing")[0]["question"], state["question"])
        self.assertEqual(store.list_sessions()[0]["id"], "existing")
        budget = store.budget("existing", store.get("existing"))
        self.assertEqual(budget["session_used"], 15)
        self.assertEqual(budget["turn_used"], 15)

    def test_paused_turn_is_archived_and_scope_change_keeps_public_history(
        self,
    ) -> None:
        store = SessionStore(self.data)
        store.acquire("session", "owner")
        state = state_for()
        state["status"] = "paused"
        store.save("session", "owner", state, release=True)
        store.acquire("session", "owner-2")
        next_state = state_for("切换资料范围后的问题", "turn-2")
        next_state["scope_id"] = "different-scope"
        store.save("session", "owner-2", next_state, release=True)
        self.assertEqual(len(store.history("session")), 2)
        self.assertEqual(store.history("session")[0]["status"], "paused")
        self.assertEqual(len(store.history("session", scope_id="synthetic-scope")), 1)
        self.assertEqual(len(store.recall("session", "synthetic-scope", "之前")), 1)

    def test_ledger_counts_actual_usage_and_retains_unknown_reservation(self) -> None:
        store = SessionStore(self.data, session_token_limit=1000)
        store.acquire("session", "owner")
        state = state_for()
        state["limits"]["tokens"] = 100
        store.save("session", "owner", state)
        self.assertIsNone(store.reserve_request("session", "owner", state, "first", 60))
        usage = {"input_tokens": 15, "output_tokens": 5, "total_tokens": 20}
        store.settle_request("first", usage)
        store.settle_request("first", usage)
        state["token_usage"] = usage
        self.assertIsNotNone(
            store.reserve_request("session", "owner", state, "blocked", 90)
        )
        self.assertIsNone(
            store.reserve_request("session", "owner", state, "unknown", 50)
        )
        store.settle_request("unknown", None)
        budget = store.budget("session", state)
        self.assertEqual(budget["turn_used"], 70)
        self.assertEqual(budget["session_used"], 70)
        self.assertEqual(budget["held_tokens"], 50)
        with self.assertRaises(ValueError):
            store.adjust_budget("session", "tokens", 100)
        store.save("session", "owner", state, release=True)


class ContextEngineeringTests(unittest.TestCase):
    """工作视图可收缩，原始消息和推理协议不得被改写。"""

    def test_previous_answer_is_not_arbitrarily_cut_at_3000_characters(self) -> None:
        state = state_for()
        answer = "完整结论。" * 1000 + "关键条件保留在结尾。"
        state["messages"] = messages_to_dict(
            [
                HumanMessage(content="上一轮"),
                AIMessage(content=answer),
                HumanMessage(content="继续"),
            ]
        )
        packed, _ = build_context(state, Settings(), [])
        self.assertIn(answer, [message.content for message in packed])

    def test_compaction_keeps_tool_pairs_reasoning_and_history_digest(self) -> None:
        state = state_for()
        messages = []
        for index in range(8):
            messages += [
                HumanMessage(content=f"第{index}轮关注监督条件" * 200),
                AIMessage(content="历史答复" * 900),
            ]
        current = AIMessage(
            content="",
            additional_kwargs={"reasoning_content": "完整工具推理。" * 20},
            tool_calls=[{"name": "read_paper", "id": "current-call", "args": {}}],
        )
        messages += [
            HumanMessage(content="当前比较问题"),
            current,
            ToolMessage(content="长原文" * 7000, tool_call_id="current-call"),
        ]
        state["messages"] = messages_to_dict(messages)
        original = json.dumps(state["messages"], ensure_ascii=False)
        settings = Settings(max_context_characters=20000, max_context_tokens=12000)
        packed, metrics = build_context(state, settings, [])
        self.assertGreater(metrics["omitted_turns"], 0)
        self.assertGreater(metrics["compacted_observations"], 0)
        self.assertTrue(metrics["history_digest"])
        self.assertTrue(packed[-1].content.startswith("本轮动态状态：\n"))
        self.assertTrue(
            any(
                isinstance(message, ToolMessage)
                and message.tool_call_id == "current-call"
                for message in packed
            )
        )
        self.assertTrue(
            any(
                isinstance(message, AIMessage)
                and message.additional_kwargs == current.additional_kwargs
                for message in packed
            )
        )
        self.assertEqual(json.dumps(state["messages"], ensure_ascii=False), original)
        self.assertLessEqual(metrics["estimated_input_tokens"], 12000)

    def test_current_reasoning_is_not_silently_dropped_to_fit_window(self) -> None:
        state = state_for()
        state["messages"] = messages_to_dict(
            [
                HumanMessage(content="当前轮"),
                AIMessage(
                    content="",
                    additional_kwargs={"reasoning_content": "必须保留的推理" * 10000},
                ),
            ]
        )
        with self.assertRaises(ContextCapacityError):
            build_context(state, Settings(max_context_tokens=4096), [])


class TerminalExperienceTests(unittest.IsolatedAsyncioTestCase):
    """实际运行交互命令，只替换云端请求。"""

    async def asyncSetUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.settings = Settings(data_dir=Path(self.temporary.name) / "data")
        self.store = SessionStore(self.settings.data_dir)
        self.store.acquire("known-session", "seed")
        self.store.save("known-session", "seed", state_for(), release=True)

    async def asyncTearDown(self) -> None:
        self.temporary.cleanup()

    async def test_restored_filter_keeps_explicit_and_legacy_snapshots(self) -> None:
        """仅自动选择可在下一轮重算，显式空集和旧会话不放宽范围。"""
        args = argparse.Namespace(
            thread="known-session", online_only=False, online=False, folder=None
        )
        for flag, papers, expected in (
            (True, ["old"], None),
            (False, ["old"], ["old"]),
            (False, [], []),
            (None, ["old"], ["old"]),
        ):
            state = self.store.acquire("known-session", "test")
            state["scope"]["paper_ids"] = papers
            state["scope"]["folder_id"] = "current-folder"
            state.pop("auto_papers", None)
            if flag is not None:
                state["auto_papers"] = flag
            self.store.save("known-session", "test", state, release=True)
            run = AsyncMock(return_value={"result": {"markdown": "合成回答"}})
            with (
                patch("builtins.input", side_effect=["下一轮", "/exit"]),
                patch("papertrail.runtime.run_question", run),
                redirect_stdout(io.StringIO()),
            ):
                await chat_loop(self.settings, args)
            self.assertEqual(run.call_args.kwargs["paper_ids"], expected)
            self.assertEqual(run.call_args.kwargs["folder_id"], "current-folder")

    async def test_project_commands_stay_local_across_new_sessions(self) -> None:
        """验证项目命令不调用模型，新会话不会静默继承项目。"""
        from papertrail.projects import ProjectStore

        output = io.StringIO()
        arguments = argparse.Namespace(
            thread="known-session", online_only=False, online=False, folder=None
        )
        commands = [
            "/project create 水稻研究",
            "/project add 问题 训练轮数是否一致",
            "/project export",
            "/new",
            "/project",
            "/exit",
        ]
        with (
            patch("builtins.input", side_effect=commands),
            patch("papertrail.runtime.run_question", new_callable=AsyncMock) as run,
            redirect_stdout(output),
        ):
            await chat_loop(self.settings, arguments)
        run.assert_not_awaited()
        self.assertIn("尚未绑定", output.getvalue())
        self.assertGreaterEqual(output.getvalue().count("训练轮数是否一致"), 2)
        projects = ProjectStore(self.settings.data_dir / "projects.sqlite3")
        project = projects.current("known-session")
        self.assertIsNotNone(project)
        self.assertEqual(project["name"], "水稻研究")
        self.assertEqual(len(projects.items(project["id"])), 1)

    async def test_project_preview_requires_fresh_explicit_selection(self) -> None:
        """预览失效、修订竞争和重复确认都不能导致额外外发。"""
        from papertrail.projects import ProjectStore

        store = ProjectStore(self.settings.data_dir / "projects.sqlite3")
        thread = "known-session"
        project = store.create("本地课题", thread_id=thread)["id"]
        item = store.add(project, "decision", "旧手记", thread)["id"]
        other = store.add(project, "finding", "其他内容", thread)["id"]
        ask = f"/project ask {item} 如何验证？"
        send = "/project send"
        steps = iter([
            ask, "/project list", send,
            ask, "change",
            f"/project ask {other} 如何验证？", send,
            ask, send, send, "/exit",
        ])

        def next_line(_: str) -> str:
            """模拟其他会话在用户确认前更新记录。"""
            line = next(steps)
            if line == "change":
                store.revise(project, item, 1, "新手记", thread)
                return send
            return line

        run = AsyncMock(return_value={"result": {"markdown": "已收到。"}})
        arguments = argparse.Namespace(
            thread=thread, online_only=False, online=False, folder=None
        )
        output = io.StringIO()
        with (
            patch("builtins.input", side_effect=next_line),
            patch("papertrail.runtime.run_question", run),
            redirect_stdout(output),
        ):
            await chat_loop(self.settings, arguments)
        run.assert_awaited_once()
        prompt = run.call_args.args[1]
        self.assertIn("新手记", prompt)
        self.assertIn("如何验证", prompt)
        self.assertNotIn("其他内容", prompt)
        self.assertNotIn("旧手记", prompt)
        self.assertIn("手记已更新", output.getvalue())

    async def test_project_database_unavailable_does_not_end_chat(self) -> None:
        """项目库不可用时终端仍可继续处理原会话。"""
        arguments = argparse.Namespace(
            thread="known-session", online_only=False, online=False, folder=None
        )
        output = io.StringIO()
        with (
            patch("builtins.input", side_effect=["/project", "/history", "/exit"]),
            patch(
                "papertrail.terminal.ProjectStore", side_effect=sqlite3.DatabaseError
            ),
            redirect_stdout(output),
        ):
            await chat_loop(self.settings, arguments)
        self.assertIn("研究项目数据库暂不可用", output.getvalue())
        self.assertIn("之前的用户问题", output.getvalue())

    async def test_failure_feedback_explains_timeout_and_recovery_without_secrets(
        self,
    ) -> None:
        """终端失败后仍能接收 /resume，提示包含原因且不回显密钥。"""
        output = io.StringIO()
        self.settings = replace(self.settings, deepseek_api_key="synthetic-private-key")
        run = AsyncMock(
            side_effect=[
                TimeoutError("synthetic-private-key"),
                {"result": {"markdown": "恢复后的完整回答。"}},
            ]
        )
        arguments = argparse.Namespace(
            thread="known-session", online_only=False, online=False, folder=None
        )
        with (
            patch("builtins.input", side_effect=["继续", "/resume", "/exit"]),
            patch("papertrail.runtime.run_question", run),
            redirect_stdout(output),
        ):
            await chat_loop(self.settings, arguments)
        self.assertEqual(run.await_count, 2)
        self.assertIsNone(run.call_args.args[1])
        self.assertIn("超时", output.getvalue())
        self.assertIn("/resume", output.getvalue())
        self.assertIn("恢复后的完整回答", output.getvalue())
        self.assertNotIn("synthetic-private-key", output.getvalue())

    async def test_latest_session_history_and_markdown_are_visible(self) -> None:
        output = io.StringIO()
        run = AsyncMock(
            return_value={
                "result": {
                    "markdown": "## 新结论\n\n- **条件A**\n\n"
                    "|方法|条件|\n|---|---|\n|A|源监督|"
                }
            }
        )
        arguments = argparse.Namespace(
            thread=None, new=False, online_only=False, online=False, folder=None
        )
        with (
            patch("builtins.input", side_effect=["/history all", "继续问题", "/exit"]),
            patch("papertrail.runtime.run_question", run),
            redirect_stdout(output),
        ):
            await chat_loop(self.settings, arguments)
        self.assertEqual(run.call_args.kwargs["thread_id"], "known-session")
        rendered = output.getvalue()
        self.assertIn("之前的用户问题", rendered)
        self.assertIn("高优先级", rendered)
        self.assertNotIn("**高优先级**", rendered)
        self.assertIn("新结论", rendered)
        self.assertNotIn("## 新结论", rendered)

    async def test_budget_grant_automatically_resumes_original_turn(self) -> None:
        state = self.store.acquire("known-session", "seed-2")
        state["status"] = "paused"
        state["result"]["kind"] = "paused"
        self.store.save("known-session", "seed-2", state, release=True)
        run = AsyncMock(return_value={"result": {"markdown": "追加后继续完成。"}})
        arguments = argparse.Namespace(
            thread="known-session", online_only=False, online=False, folder=None
        )
        with (
            patch(
                "builtins.input", side_effect=["/budget add tokens 1000000", "/exit"]
            ),
            patch("papertrail.runtime.run_question", run),
            redirect_stdout(io.StringIO()),
        ):
            await chat_loop(self.settings, arguments)
        run.assert_awaited_once()
        self.assertIsNone(run.call_args.args[1])
        self.assertEqual(self.store.get("known-session")["turn_id"], "turn-1")
        self.assertEqual(self.store.get("known-session")["limits"]["tokens"], 3000000)

    async def test_thinking_modes_change_display_without_fabricating_content(
        self,
    ) -> None:
        output = io.StringIO()
        ui = ResearchTerminal(Console(file=output, width=100, force_terminal=False))
        await ui.event({"activity": "model_started"})
        await ui.event(
            {"activity": "model_reasoning_delta", "text": "模型真实返回的完整推理。"}
        )
        await ui.event({"activity": "model_finished"})
        self.assertIn("完整推理", output.getvalue())
        ui.thinking_display = "hide"
        await ui.event({"activity": "model_started"})
        await ui.event({"activity": "model_reasoning_delta", "text": "隐藏的服务内容"})
        await ui.event({"activity": "model_finished"})
        self.assertNotIn("隐藏的服务内容", output.getvalue())

    async def test_display_command_works_during_active_model(self) -> None:
        """模型尚未结束时即可隐藏推理，并继续接受最终回答。"""
        output = io.StringIO()
        ui = ResearchTerminal(Console(file=output, width=100, force_terminal=True))
        proceed = asyncio.Event()
        completed = threading.Event()
        loop = asyncio.get_running_loop()
        commands = iter(["继续问题", "/thinking hide", "/exit"])

        def read_input(prompt: str) -> str:
            command = next(commands)
            if command == "/exit":
                loop.call_soon_threadsafe(proceed.set)
                if not completed.wait(5):
                    raise RuntimeError("模型未收到执行期间的显示切换。")
            return command

        async def fake_run(*args, **kwargs) -> dict:
            await kwargs["on_event"]({"activity": "model_started"})
            await proceed.wait()
            self.assertEqual(ui.thinking_display, "hide")
            await kwargs["on_event"](
                {"activity": "model_reasoning_delta", "text": "不应显示的服务推理"}
            )
            await kwargs["on_event"]({"activity": "model_finished"})
            completed.set()
            return {"result": {"markdown": "最终回答仍显示。"}}

        arguments = argparse.Namespace(
            thread="known-session", online_only=False, online=False, folder=None
        )
        with (
            patch("papertrail.terminal.ResearchTerminal", return_value=ui),
            patch("builtins.input", side_effect=read_input),
            patch("papertrail.runtime.run_question", side_effect=fake_run),
        ):
            await chat_loop(self.settings, arguments)
        self.assertNotIn("不应显示的服务推理", output.getvalue())
        self.assertIn("最终回答仍显示", output.getvalue())

    async def test_cancel_command_reaches_active_model(self) -> None:
        """命令取消当前协程后仍能返回终端，不发新用户轮次。"""
        ui = ResearchTerminal(
            Console(file=io.StringIO(), width=100, force_terminal=True)
        )
        cancelled = asyncio.Event()

        async def fake_run(*args, **kwargs) -> dict:
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        arguments = argparse.Namespace(
            thread="known-session", online_only=False, online=False, folder=None
        )
        with (
            patch("papertrail.terminal.ResearchTerminal", return_value=ui),
            patch("builtins.input", side_effect=["继续问题", "/cancel", "/exit"]),
            patch("papertrail.runtime.run_question", side_effect=fake_run),
        ):
            await chat_loop(self.settings, arguments)
        self.assertTrue(cancelled.is_set())
