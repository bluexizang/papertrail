"""用临时项目、终端与脚本模型检查跨会话手记真实交付边界。"""

from __future__ import annotations

import argparse
import io
import tempfile
import unittest
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, redirect_stdout
from pathlib import Path
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage, HumanMessage, messages_to_dict

from papertrail.config import ROOT, Settings
from papertrail.context_control import ContextAction, apply_context_action
from papertrail.project_commands import prepare_question, project_command
from papertrail.project_memory import NOTE_PREFIX, note_prompt
from papertrail.project_visibility import visible_messages
from papertrail.projects import ProjectStore
from papertrail.runtime import run_question
from papertrail.sessions import SessionStore
from papertrail.terminal import chat_loop
from tests import test_harness as harness

_QUERY = "我们之前为什么放弃类别对齐？"
_FIRST = "类别对齐使少数类召回下降 13 个百分点，PT_FAIL_81"
_FIXED = "纠正：类别对齐使少数类召回下降 3 个百分点，PT_FIX_82"


class ProjectMemoryTests(unittest.IsolatedAsyncioTestCase):
    """会话 A 写入后重开存储，在会话 B 触发，并以其他项目为负对照。"""

    def setUp(self) -> None:
        """创建相同术语、不同归属的手记和不可随手记发送的文献发现。"""
        temp = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.settings = Settings(data_dir=self.root / "data")
        path = self.settings.data_dir / "projects.sqlite3"
        store = ProjectStore(path)
        self.pid = store.create("高光谱", thread_id="old")["id"]
        self.key = store.add(self.pid, "failure", _FIRST, "old")["id"]
        store.add(self.pid, "finding", "类别对齐 PT_SOURCE_92", "old")
        second = store.create("其他课题", thread_id="other")["id"]
        store.add(second, "failure", "类别对齐 PT_OTHER_81", "other")
        self.store = ProjectStore(path)
        project_command(self.store, "new", "use " + self.pid)

    def test_previous_failure_correction_and_retirement(self) -> None:
        """自动提醒取最新版本；停用只改变本项目召回，修订历史仍在。"""

        def recall() -> str:
            """模拟会话 B 未指定 ID 的本地提问。"""
            return note_prompt(self.store, "new", _QUERY, automatic=True)

        self.assertIn(_FIRST, recall())
        self.store.revise(self.pid, self.key, 1, _FIXED, "old")
        self.assertIn(_FIXED, recall())
        self.assertNotIn(_FIRST, recall())
        for thread, version in [("new", 1), ("other", 2)]:
            with self.assertRaises(ValueError):
                project_command(
                    self.store, thread, f"retire {self.key} {version} 旧划分"
                )
        project_command(self.store, "old", f"retire {self.key} 2 旧划分")
        self.assertEqual(recall(), "")
        with self.assertRaises(ValueError):
            prepare_question(self.store, "new", self.key + " " + _QUERY)
        self.assertIn("旧划分", project_command(self.store, "new", "retired"))
        self.assertIn(_FIRST, project_command(self.store, "new", "history " + self.key))
        self.store.revise(self.pid, self.key, 2, "类别对齐的新划分已重跑", "old")
        self.assertIn("新划分", recall())

    def test_intents_and_scope(self) -> None:
        """分开核对目标、约束、进度、实验和决定的召回，排除不相关输入。"""
        cases = [
            ("目标", "我们的项目目标是什么？", "减少类别混淆"),
            ("约束", "之前有哪些约束？", "不允许目标域标签"),
            ("进度", "上次做到哪了？", "准备消融对照"),
            ("实验", "我们做过哪些实验？", "等轮数三组验证"),
            ("决策", "之前为何选择这个方向？", "优先保障尾部准确率"),
        ]
        for kind, _, note in cases:
            project_command(self.store, "old", f"add {kind} {note}")
        for kind, q, note in cases:
            with self.subTest(kind=kind):
                text = note_prompt(self.store, "new", q, automatic=True)
                self.assertIn(note, text)
                self.assertNotIn("PT_OTHER_81", text)
        self.assertFalse(
            note_prompt(self.store, "new", "怎样排版参考文献？", automatic=True)
        )
        self.assertFalse(note_prompt(self.store, "unbound", _QUERY, automatic=True))
        self.assertNotIn(
            "PT_OTHER_81", project_command(self.store, "new", "recall " + _QUERY)
        )
        self.assertIn("等轮数三组验证", project_command(self.store, "new", "export"))

    async def test_overview_shows_current_constraints_locally_on_reopen(self) -> None:
        """不依赖提问词面，项目入口恢复有效约束，旧版和其他项目不得混入。"""
        key = self.store.add(self.pid, "constraint", "PT_OLD_RULE", "old")["id"]
        self.store.revise(self.pid, key, 1, "录音不得上传 PT_OFFLINE", "old")
        self.store.add(self.pid, "progress", "待核对方言标注 PT_NEXT", "old")
        self.store.add(self.pid, "goal", "验证识别质量 PT_GOAL", "old")
        output = project_command(self.store, "third", "use " + self.pid)
        self.assertIn("录音不得上传", output)
        run = AsyncMock()
        with patch("papertrail.runtime.run_question", run):
            reopened = await self._chat([])
        run.assert_not_awaited()
        for text in (output, reopened):
            for value in ("PT_OFFLINE", "PT_NEXT", "PT_GOAL", "PT_FAIL_81"):
                self.assertIn(value, text)
            for value in ("PT_OLD_RULE", "PT_OTHER_81", "PT_SOURCE_92"):
                self.assertNotIn(value, text)
        project_command(self.store, "old", f"retire {key} 2 协议变化")
        self.assertNotIn("PT_OFFLINE", await self._chat([]))
        self.assertNotIn(
            "PT_OFFLINE", project_command(self.store, "new", "constraints")
        )
        status = project_command(self.store, "new", "status")
        self.assertIn(f"[已停用] [约束] {key} v2", status)

    def test_overview_bounds_and_full_constraint_list(self) -> None:
        """长限制条件不截断为片面片段，详细列表保留完整文本。"""
        for index in range(4):
            self.store.add(self.pid, "constraint", f"约束编号 {index}", "old")
        long_note = "PT_START" + "条件" * 85 + "不允许上传"
        key = self.store.add(self.pid, "constraint", long_note, "old")["id"]
        overview = project_command(self.store, "new", "overview")
        self.assertIn("5 条有效约束", overview)
        self.assertIn("约束编号 3", overview)
        self.assertNotIn("约束编号 0", overview)
        self.assertNotIn("PT_START", overview)
        self.assertIn(f"/project history {key}", overview)
        all_rules = project_command(self.store, "new", "constraints")
        self.assertIn(long_note, all_rules)
        self.assertIn("约束编号 0", all_rules)
        self.assertNotIn("PT_FAIL_81", all_rules)
        with self.assertRaises(ValueError):
            project_command(self.store, "unbound", "overview")

    def test_history_overview_and_general_language_questions(self) -> None:
        """同题材的一般翻译、概念提问不自动展示项目，显式回查仍可用。"""
        self.store.add(self.pid, "goal", "减少尾部错误", "old")
        self.store.add(self.pid, "question", "跨域漂移尚待定位", "old")
        for query, expected in (
            ("我们的研究目标是什么？", "减少尾部错误"),
            ("还有哪些未解决的问题？", "跨域漂移"),
            ("这次想用类别对齐，但增加新约束", "PT_FAIL_81"),
        ):
            self.assertIn(
                expected, note_prompt(self.store, "new", query, automatic=True)
            )
        for query in (
            "类别对齐怎么翻译？",
            "类别对齐的定义",
            "如何解释类别对齐这个术语？",
        ):
            self.assertFalse(note_prompt(self.store, "new", query, automatic=True))
            self.assertIn("PT_FAIL_81", note_prompt(self.store, "new", query))

    def test_different_topic_and_same_project(self) -> None:
        """不能只因同属失败记录就把无关实验混进发送范围。"""
        self.store.add(self.pid, "failure", "光照补偿引发训练发散", "old")
        text = note_prompt(self.store, "new", _QUERY, automatic=True)
        self.assertIn(_FIRST, text)
        self.assertNotIn("光照补偿", text)
        self.assertFalse(
            note_prompt(
                self.store, "new", "我们之前为什么放弃随机旋转？", automatic=True
            )
        )

    async def test_explicit_recall_requires_send_and_fetches_only_current_revision(
        self,
    ) -> None:
        """用户明确确认才会把当前修订提交给运行时，撤销或换会话后预览失效。"""
        run = AsyncMock(return_value={"result": {"markdown": "收到"}})
        self.store.revise(self.pid, self.key, 1, _FIXED, "old")
        recall = "/project recall " + _QUERY
        with patch("papertrail.runtime.run_question", run):
            await self._chat([recall])
            run.assert_not_awaited()
            await self._chat([recall, "/project send", "/project send"])
        run.assert_awaited_once()
        prompt = run.call_args.args[1]
        self.assertIn(_FIXED, prompt)
        self.assertNotIn(_FIRST, prompt)
        self.assertNotIn("PT_SOURCE_92", prompt)

    async def _chat(self, steps: list[str]) -> str:
        """走真实终端循环，模拟另一窗口在预览后修订。"""
        args = argparse.Namespace(
            thread="new", online=False, online_only=False, folder=None
        )
        output = io.StringIO()
        commands = iter([*steps, "/exit"])

        def read(_: str) -> str:
            """预览后模拟并发修改。"""
            entry = next(commands)
            if entry == "change":
                self.store.revise(self.pid, self.key, 1, _FIXED, "old")
                return "/project send"
            return entry

        with patch("builtins.input", side_effect=read), redirect_stdout(output):
            await chat_loop(self.settings, args)
        return output.getvalue()

    async def test_retry_conditions_remain_local_and_confirmed(self) -> None:
        """仅显示所选版本的重试门槛，常规提醒与显式查询均不附加判断。"""
        text = "波段插值失败。失败原因：显存不足；重试门槛：显存≥16GB"
        key = self.store.add(self.pid, "failure", text, "old")["id"]
        query = "想重试波段插值。显存=8GB；数据版本=v3。能重试吗？"
        run = AsyncMock(return_value={"result": {"markdown": "收到"}})
        with patch("papertrail.runtime.run_question", run):
            for command in (
                query,
                f"/project ask {key} {query}",
                "/project recall " + query,
            ):
                out = await self._chat([command, "/project send"])
                self.assertIn("未达到所列门槛", out)
                prompt = run.call_args.args[1]
                self.assertIn(text, prompt)
                self.assertTrue(prompt.endswith(query))
                self.assertNotIn("未达到所列门槛", prompt)
                self.assertNotIn("PT_FAIL_81", prompt)
        self.assertEqual(run.await_count, 3)

    def test_opt_out_and_explicit_recall(self) -> None:
        """主动要求忽略旧手记时不打断，显式检索仍可按原文定位。"""
        for query in (
            "这次请不要参考之前的手记，重新做类别对齐。",
            "不必使用历史记录，先估算类别对齐的复杂度。",
            "帮我把类别对齐改写成一句标题。",
            "其他实验室通常怎样做类别对齐？",
        ):
            with self.subTest(query=query):
                self.assertFalse(note_prompt(self.store, "new", query, automatic=True))
                self.assertIn(_FIRST, note_prompt(self.store, "new", query))

    async def test_cancel_skip_and_race(self) -> None:
        """取消、重复发送、并发修订、跳过手记都不能泄露未选信息。"""
        run = AsyncMock(return_value={"result": {"markdown": "收到"}})
        with patch("papertrail.runtime.run_question", run):
            out = await self._chat(
                [
                    _QUERY,
                    "/project list",
                    "/project send",
                    _QUERY,
                    "change",
                    _QUERY,
                    "/project skip",
                    "/project send",
                ]
            )
        run.assert_awaited_once()
        self.assertEqual(run.call_args.args[1], _QUERY)
        self.assertIn("手记已更新", out)

    @asynccontextmanager
    async def _offline(self, model: harness.ScriptedModel) -> AsyncIterator[None]:
        """实际执行图与本地存储，拦截网络工具和模型连接。"""

        @asynccontextmanager
        async def connect(
            *args: object, **kwargs: object
        ) -> AsyncIterator[harness.InProcessClient]:
            """仅使用本地工具定义，不启动网络连接。"""
            yield harness.InProcessClient(self.settings)

        with (
            patch("papertrail.runtime.ROOT", self.root),
            patch("papertrail.runtime.create_chat_model", return_value=model),
            patch("papertrail.runtime.connect_research_tools", connect),
        ):
            yield

    async def test_changed_experiment_blocks_sent_decision_on_next_request(
        self,
    ) -> None:
        """实验更正后，两级下游的旧回答不能通过摘要、归档或对话消息继续传播。"""
        exp = self.store.add(self.pid, "experiment", "PT_SENSITIVE 原始记录", "old")[
            "id"
        ]
        decision = self.store.add(
            self.pid, "decision", "类别对齐暂缓 PT_DOWNSTREAM", "old"
        )["id"]
        project_command(self.store, "old", f"link {self.key} 1 支持 {exp} 1 PT_REASON")
        project_command(
            self.store, "old", f"link {decision} 1 限定 {self.key} 2 仅旧条件"
        )
        model = harness.ScriptedModel(
            AIMessage(content="最初决策 PT_ADVICE"), AIMessage(content="新会话回答")
        )
        async with self._offline(model):
            await self._chat([f"/project ask {decision} {_QUERY}", "/project send"])
            first = str(model.requests[0])
            self.assertIn("PT_DOWNSTREAM", first)
            self.assertNotIn("PT_REASON", first)
            self.assertNotIn("PT_SENSITIVE", first)
            self.store.revise(self.pid, exp, 1, "PT_CORRECTED", "old")
            await self._chat(["现在要做什么？"])
        self.assertEqual(len(model.requests), 2)
        sessions = SessionStore(self.settings.data_dir)
        scope = sessions.get("new")["scope_id"]
        self.assertEqual(sessions.recall("new", scope, "PT_ADVICE"), [])
        for text in (str(model.requests[-1]), str(sessions.context_history("new"))):
            for value in ("PT_ADVICE", "PT_DOWNSTREAM", "PT_CORRECTED"):
                self.assertNotIn(value, text)
        self.assertIn("PT_ADVICE", str(sessions.history("new")))

    async def test_updated_work_notes_do_not_replay_obsolete_decisions(self) -> None:
        """旧判断复制到工作笔记后，动态状态、历史与工具回读均应停止重发。"""
        model = harness.ScriptedModel(
            AIMessage(content="初次讨论"),
            harness.action("update_research_notes", confirmed=["PT_FAIL_81 旧判断"]),
            AIMessage(content="记录完毕 PT_SAVED"),
            harness.action("read_research_notes"),
            AIMessage(content="笔记可用"),
            harness.action("read_research_notes"),
            AIMessage(content="已重新检查"),
            harness.action("update_research_notes", confirmed=["PT_FRESH"]),
            AIMessage(content="新笔记已记录"),
        )
        sessions = SessionStore(self.settings.data_dir)
        async with self._offline(model):
            await self._chat([_QUERY, "/project send"])
            await self._chat(["记下刚才的判断"])
            await self._chat(["之前记的是什么"])
            self.assertIn("PT_FAIL_81", str(model.requests[4][-1].content))
            self.assertTrue(sessions.get("new")["note_sources"])
            self.store.revise(self.pid, self.key, 1, _FIXED, "old")
            await self._chat(["重新检查工作笔记"])
            self.assertEqual(len(model.requests), 7)
            for request in model.requests[5:]:
                for value in ("PT_FAIL_81", "PT_SAVED", "PT_FIX_82"):
                    self.assertNotIn(value, str(request))
            self.assertIn("PT_FAIL_81", str(sessions.get("new")["notes"]))
            self.assertNotIn("PT_SAVED", str(sessions.context_history("new")))
            self.assertEqual(
                sessions.recall("new", sessions.get("new")["scope_id"], "PT_SAVED"), []
            )
            await self._chat(["从新计划开始记录"])
            self.assertIn("PT_FRESH", str(model.requests[-1][-1].content))
            self.assertNotIn("PT_FAIL_81", str(model.requests[-1]))

    async def test_cross_session_confirmed_delivery_to_graph(self) -> None:
        """检查实际 LangGraph 首次模型输入，不能用最终脚本回答代替断言。"""
        model = harness.ScriptedModel(AIMessage(content="离线模拟"))

        async with self._offline(model):
            text = await self._chat([_QUERY, "/project send"])
        self.assertIn("跨会话项目提醒", text)
        self.assertEqual(len(model.requests), 1)
        payload = str(model.requests[0])
        for value in (_QUERY, self.key, "PT_FAIL_81"):
            self.assertIn(value, payload)
        for value in ("PT_OTHER_81", "PT_SOURCE_92"):
            self.assertNotIn(value, payload)

    async def test_sent_then_revised_excludes_history_and_prior_recall(self) -> None:
        """修订前能读到，修订后整轮及其回读均退出模型窗口，本地原件仍在。"""
        model = harness.ScriptedModel(
            AIMessage(content="最初结论 PT_OLD_REPLY"),
            harness.action("recall_conversation", query="类别对齐"),
            AIMessage(content="回读结论 PT_READ_REPLY"),
            AIMessage(content="正常聊天 PT_NORMAL"),
            AIMessage(content="继续讨论"),
        )
        sessions = SessionStore(self.settings.data_dir)
        async with self._offline(model):
            await self._chat([_QUERY, "/project send"])
            await self._chat(["回顾此前记录"])
            self.assertEqual(len(model.requests), 3)
            (recalled,) = [
                message
                for message in model.requests[-1]
                if message.type == "tool" and message.name == "recall_conversation"
            ]
            self.assertIn("PT_FAIL_81", str(recalled.content))
            await self._chat(["记录一条普通问题"])
            state = sessions.get("new")
            scope = state["scope_id"]
            self.assertIn("PT_FAIL_81", str(sessions.recall("new", scope, "类别对齐")))
            self.assertIn("PT_FAIL_81", str(sessions.context_history("new")))
            self.store.revise(self.pid, self.key, 1, _FIXED, "old")
            await self._chat(["现在该怎么办？"])
        self.assertEqual(len(model.requests), 5)
        latest = str(model.requests[-1])
        self.assertIn("PT_NORMAL", latest)
        self.assertIn("现在该怎么办", latest)
        for content in (latest, str(sessions.context_history("new"))):
            for token in ("PT_FAIL_81", "PT_FIX_82", "PT_OLD_REPLY", "PT_READ_REPLY"):
                self.assertNotIn(token, content)
        self.assertEqual(sessions.recall("new", scope, "类别对齐"), [])
        self.assertEqual(sessions.recall("new", scope, "PT_READ_REPLY"), [])
        self.assertIn("PT_FAIL_81", str(sessions.history("new")))
        self.assertIn("PT_FAIL_81", str(sessions.get("new")["messages"]))
        inspect = apply_context_action(
            state, ContextAction(action="inspect"), sessions, "new"
        )
        self.assertNotIn("PT_OLD_REPLY", str(inspect))
        self.assertNotIn("PT_FAIL_81", str(inspect))
        self.assertIn("PT_NORMAL", str(inspect))

    async def test_resume_retired_turn_requires_fresh_question(self) -> None:
        """中断后其他会话停用本轮手记时，恢复和归档回读均不得重发。"""
        model = harness.ScriptedModel(
            ConnectionError("合成故障"), AIMessage(content="重开问题")
        )
        prompt = note_prompt(self.store, "new", _QUERY)
        async with self._offline(model):
            with self.assertRaises(ConnectionError):
                await run_question(self.settings, prompt, thread_id="new")
            self.assertIn("PT_FAIL_81", str(model.requests[0]))
            project_command(self.store, "old", f"retire {self.key} 1 指标有误")
            with self.assertRaisesRegex(ValueError, "重新提问"):
                await run_question(self.settings, None, thread_id="new")
            self.assertEqual(len(model.requests), 1)
            await run_question(self.settings, "新的研究问题", thread_id="new")
        self.assertEqual(len(model.requests), 2)
        self.assertNotIn("PT_FAIL_81", str(model.requests[-1]))
        self.assertIn("新的研究问题", str(model.requests[-1]))

    def test_unverified_history_and_missing_database(self) -> None:
        """数据库消失、旧格式、混合过期版本都不应静默转发。"""
        path = self.settings.data_dir / "projects.sqlite3"
        self.store.add(self.pid, "decision", "类别对齐改进待验证", "old")
        prompt = note_prompt(self.store, "new", _QUERY)
        self.assertEqual(prompt.count('"条目"'), 2)
        messages = messages_to_dict(
            [
                HumanMessage(content=prompt),
                AIMessage(content="PT_OLD_REPLY"),
                HumanMessage(content="另一件事"),
            ]
        )
        self.assertEqual(visible_messages(path, "new", messages), messages)
        absent = self.root / "absent.sqlite3"
        for db, thread in [(absent, "new"), (path, "other")]:
            self.assertEqual(visible_messages(db, thread, messages), messages[-1:])
        self.assertFalse(absent.exists())
        self.store.revise(self.pid, self.key, 1, _FIXED, "old")
        self.assertEqual(visible_messages(path, "new", messages), messages[-1:])
        messages[0]["data"]["content"] = (
            NOTE_PREFIX + '\n{"正文":"旧记录"}\n本次问题：继续'
        )
        self.assertEqual(visible_messages(path, "new", messages), messages[-1:])

    async def test_evicted_observation_cannot_bypass_retirement(self) -> None:
        """观察移出工作窗口后仍可按编号回读，停用后阻止借归档绕过。"""
        model = harness.ScriptedModel(
            AIMessage(content="PT_ARCHIVED", id="reply-archived"),
            AIMessage(content="另一件事"),
        )
        async with self._offline(model):
            await self._chat([_QUERY, "/project send"])
            await self._chat(["换个话题"])
        sessions = SessionStore(self.settings.data_dir)
        state = sessions.get("new")
        state["messages"] = state["messages"][-2:]
        recall = ContextAction(action="recall", target_ids=["reply-archived"])
        self.assertIn(
            "PT_ARCHIVED", apply_context_action(state, recall, sessions, "new")["text"]
        )
        project_command(self.store, "old", f"retire {self.key} 1 数据修订")
        with self.assertRaisesRegex(ValueError, "手记"):
            apply_context_action(state, recall, sessions, "new")
