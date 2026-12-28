"""在实际模型入口核对混合来源的授权、隔离与中断恢复。"""

from __future__ import annotations

import unittest
from typing import Any
from unittest.mock import patch

from langchain_core.messages import AIMessage

from papertrail.project_commands import prepare_question, project_command
from papertrail.project_memory import note_prompt
from papertrail.projects import ProjectStore
from papertrail.runtime import run_question
from papertrail.sessions import SessionStore
from papertrail.user_memory import memory_command
from tests import test_project_memory as memory
from tests.test_harness import ScriptedModel, action

_MIXED = ("PT_PROPOSAL", "PT_DERIVED", "PT_DECISION", "PT_MIXED")


class MemoryRequestIsolationTests(unittest.IsolatedAsyncioTestCase):
    """使用全新本地库、真实执行图和记录模型验证每次请求。"""

    def setUp(self) -> None:
        """新建两个含同名主题的课题和三个会话，禁止外联。"""
        self.case = memory.ProjectMemoryTests()
        with patch.object(self.case, "addCleanup", self.addCleanup):
            self.case.setUp()
        self.store = self.case.store
        self.data = self.case.settings.data_dir
        self.sessions = SessionStore(self.data)
        for guard in (
            patch("socket.socket.connect", side_effect=AssertionError("禁止外联")),
            patch("papertrail.project_recall.semantic_scores", return_value=None),
        ):
            guard.start()
            self.addCleanup(guard.stop)
        memory_command(self.data, "new", "set 偏好 PT_PROFILE_556")

    def grant(self, thread: str = "new") -> None:
        """按会话确认一次偏好授权。"""
        _, preview = memory_command(self.data, thread, "use 偏好")
        memory_command(self.data, thread, "confirm", preview)

    def revise(self) -> None:
        """在另一会话更正原始手记。"""
        self.store.revise(self.case.pid, self.case.key, 1, memory._FIXED, "old")

    def prompt(self, key: str) -> str:
        """按 ID 生成项目问题。"""
        return prepare_question(self.store, "new", key + " " + memory._QUERY)

    async def ask(
        self, question: str | None, thread: str = "new", **kwargs: Any
    ) -> None:
        """驱动完整轮次或恢复检查点。"""
        await run_question(self.case.settings, question, thread_id=thread, **kwargs)

    async def check_dispatch(self, *, after_tool: bool) -> None:
        """在指定次模型开始事件中使一种来源失效，检查模型实际调用次数。"""
        self.grant()
        starts: list[int] = []
        steps = [action("read_research_notes")] if after_tool else []
        model = ScriptedModel(*steps, AIMessage(content="不应调用"))

        async def invalidate(event: dict[str, Any]) -> None:
            if event.get("activity") == "model_started":
                starts.append(len(model.requests))
                if len(starts) == len(steps) + 1:
                    if after_tool:
                        memory_command(self.data, "new", "off")
                    else:
                        self.revise()

        async with self.case._offline(model):
            with self.assertRaisesRegex(ValueError, "重新提问"):
                await self.ask(self.prompt(self.case.key), on_event=invalidate)
        self.assertEqual(starts, list(range(len(steps) + 1)))
        self.assertEqual(len(model.requests), len(steps))
        if after_tool:
            self.assertIn("PT_PROFILE_556", str(model.requests[0]))
            self.assertIn("PT_FAIL_81", str(model.requests[0]))

    async def test_revision_before_first_dispatch(self) -> None:
        """首个请求发出前手记被更正，旧版不应送达。"""
        await self.check_dispatch(after_tool=False)

    async def test_revocation_before_second_dispatch(self) -> None:
        """工具完成后的模型请求仍须检查撤回。"""
        await self.check_dispatch(after_tool=True)

    def model(self, *steps: Any) -> ScriptedModel:
        """先回答独立问题，再给出来自两个来源的可采纳假设。"""
        return ScriptedModel(
            AIMessage(content="PT_CLEAN"),
            action(
                "respond",
                message="PT_PROPOSAL",
                hypotheses=[
                    dict(
                        idea="PT_DERIVED",
                        basis=[],
                        experiment="重新实验",
                        failure_condition="无增益",
                    )
                ],
            ),
            *steps,
        )

    async def adopt(self, model: ScriptedModel) -> str:
        """确认保存模型候选并关联决策，返回决策 ID。"""
        await self.ask("纯净问题")
        self.assertNotIn("PT_PROFILE_556", str(model.requests[0]))
        self.grant()
        await self.ask(self.prompt(self.case.key))
        self.assertIn("PT_FAIL_81", str(model.requests[1]))
        self.assertIn("PT_PROFILE_556", str(model.requests[1]))
        pid = self.case.pid
        self.assertNotIn("PT_DERIVED", str(self.store.items(pid)))
        project_command(self.store, "new", "save 假设 1", self.sessions)
        (item,) = [i for i in self.store.items(pid) if i["kind"] == "hypothesis"]
        decision = self.store.add(pid, "decision", "PT_DECISION", "new")["id"]
        project_command(
            self.store,
            "new",
            f"link {decision} 1 支持 {item['id']} 1 依据",
            self.sessions,
        )
        return decision

    async def test_cross_session_and_cross_project(self) -> None:
        """另一会话的同值授权不可代用，同名课题各自可用。"""
        model = self.model(AIMessage(content="甲"), AIMessage(content="乙"))
        async with self.case._offline(model):
            decision = await self.adopt(model)
            self.store.bind("peer", self.case.pid)
            self.store.bind("other-peer", self.store.current("other")["id"])
            self.grant("peer")
            prompt = self.prompt(decision)
            for thread in ("peer", "other-peer"):
                with self.assertRaises(ValueError):
                    prepare_question(self.store, thread, decision + " " + memory._QUERY)
                with self.assertRaisesRegex(ValueError, "项目手记"):
                    await self.ask(prompt, thread)
                self.assertEqual(len(model.requests), 2)
            for thread in ("peer", "other-peer"):
                local = note_prompt(self.store, thread, memory._QUERY, automatic=True)
                self.assertTrue(local)
                await self.ask(local, thread)
        self.assertEqual(len(model.requests), 4)
        self.assertIn("PT_FAIL_81", str(model.requests[2]))
        self.assertIn("PT_PROFILE_556", str(model.requests[2]))
        self.assertNotIn("PT_OTHER_81", str(model.requests[:3]))
        self.assertIn("PT_OTHER_81", str(model.requests[3]))
        for marker in ("PT_PROFILE_556", "PT_FAIL_81"):
            self.assertNotIn(marker, str(model.requests[3]))
        for marker in (*_MIXED, "PT_CLEAN"):
            self.assertNotIn(marker, str(model.requests[2:]))

    async def check_resume(self, *, regrant: bool) -> None:
        """中断后更正上游或重新授权，检查恢复及随后每次工具回读。"""
        model = self.model(
            action("update_research_notes", confirmed=["PT_MIXED"]),
            ConnectionError("模拟断开"),
            action("read_research_notes"),
            action("recall_conversation", query="类别对齐"),
            AIMessage(content="已核对"),
            AIMessage(content="已重新核对有效手记"),
        )
        async with self.case._offline(model):
            decision = await self.adopt(model)
            with self.assertRaisesRegex(ConnectionError, "模拟断开"):
                await self.ask(self.prompt(decision))
            for marker in _MIXED:
                self.assertIn(marker, str(model.requests[3]))
            if regrant:
                memory_command(self.data, "new", "off")
                self.grant()
            else:
                self.revise()
            self.store = ProjectStore(self.store.path)
            self.sessions = SessionStore(self.data)
            with self.assertRaises(ValueError):
                self.prompt(decision)
            with self.assertRaisesRegex(ValueError, "重新提问"):
                await self.ask(None)
            self.assertEqual(len(model.requests), 4)
            await self.ask("查看笔记和历史")
            self.assertEqual(len(model.requests), 7)
            await self.ask(self.prompt(self.case.key))
        self.assertEqual(len(model.requests), 8)
        for request in model.requests[4:7]:
            text = str(request)
            for marker in (*_MIXED, "PT_FAIL_81", "PT_OTHER_81"):
                self.assertNotIn(marker, text)
            self.assertIn("PT_CLEAN", text)
            self.assertIn("PT_PROFILE_556", text)
        final = str(model.requests[-1])
        self.assertIn("PT_FAIL_81" if regrant else "PT_FIX_82", final)
        if not regrant:
            self.assertNotIn("PT_FAIL_81", final)
        for marker in (*_MIXED, "PT_OTHER_81"):
            self.assertNotIn(marker, final)
        self.assertIn("PT_PROPOSAL", str(self.sessions.history("new")))

    async def test_resume_after_regrant(self) -> None:
        """同值重授可用新偏好，旧决定及笔记不复活。"""
        await self.check_resume(regrant=True)

    async def test_resume_after_revision(self) -> None:
        """上游修订使多级派生失效，无关回答与偏好保留。"""
        await self.check_resume(regrant=False)
