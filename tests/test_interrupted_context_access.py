"""检查跨资料范围回读时，中断留下的工具原文是否仍有可核验的来源。"""

from __future__ import annotations

import json
import unittest
from contextlib import closing
from typing import Any
from unittest.mock import patch

from langchain_core.messages import AIMessage

from papertrail.project_commands import prepare_question
from papertrail.runtime import run_question
from papertrail.sessions import SessionStore
from papertrail.user_memory import memory_command
from tests import test_project_memory as memory
from tests.test_harness import ScriptedModel, action

_DERIVED = "PT_INTERRUPTED_NOTE"
_PROFILE = "PT_INTERRUPTED_STYLE"


class InterruptedContextAccessTests(unittest.IsolatedAsyncioTestCase):
    """从模型实际收到的 inspect 回执取编号，再切换资料范围并回读。"""

    def setUp(self) -> None:
        """准备临时双会话项目和独立用户资料库，关闭网络连接。"""
        self.case = memory.ProjectMemoryTests()
        with patch.object(self.case, "addCleanup", self.addCleanup):
            self.case.setUp()
        self.data = self.case.settings.data_dir
        self.sessions = SessionStore(self.data)
        for guard in (
            patch("socket.socket.connect", side_effect=AssertionError("禁止外联")),
            patch("papertrail.project_recall.semantic_scores", return_value=None),
        ):
            guard.start()
            self.addCleanup(guard.stop)

    async def ask(self, question: str, *paper_ids: str) -> None:
        """用固定会话切换合成论文范围，空参数明确表示空范围。"""
        await run_question(
            self.case.settings, question, thread_id="new", paper_ids=list(paper_ids)
        )

    async def produce(self, *, profile: bool, interrupted: bool) -> str:
        """让模型看到授权内容并写入笔记，按需在终态归档之前注入故障。"""
        case = self.case
        if profile:
            memory_command(self.data, "new", "set 偏好 " + _PROFILE)
            _, preview = memory_command(self.data, "new", "use 偏好")
            memory_command(self.data, "new", "confirm", preview)
            prompt = "记录研究安排"
        else:
            prompt = prepare_question(case.store, "new", case.key + " " + memory._QUERY)
        model = ScriptedModel(
            action("update_research_notes", confirmed=[_DERIVED]),
            action("manage_context", action="inspect"),
            AIMessage(content="已记录"),
        )
        save = SessionStore.save

        def interrupt(store: SessionStore, *args: Any, **kwargs: Any) -> None:
            """保留已提交的步骤，阻断正常结束及异常收尾的释放写入。"""
            if kwargs.get("release"):
                raise InterruptedError("模拟终态归档中断")
            save(store, *args, **kwargs)

        async with case._offline(model):
            if interrupted:
                with (
                    patch.object(SessionStore, "save", interrupt),
                    self.assertRaisesRegex(InterruptedError, "模拟终态归档中断"),
                ):
                    await self.ask(prompt)
            else:
                await self.ask(prompt)
        self.assertEqual(len(model.requests), 3)
        self.assertIn(_PROFILE if profile else "PT_FAIL_81", str(model.requests[0]))
        (inspection,) = [
            msg
            for msg in model.requests[-1]
            if msg.type == "tool" and msg.name == "manage_context"
        ]
        (entry,) = [
            item
            for item in json.loads(inspection.content)["items"]
            if item["tool"] == "update_research_notes"
        ]
        self.assertIn(_DERIVED, entry["preview"])
        if interrupted:
            with closing(self.sessions.connect()) as db, db:
                db.execute("UPDATE sessions SET lease_until=0 WHERE id='new'")
        return entry["id"]

    async def exercise(
        self, *, profile: bool, interrupted: bool, changed: bool
    ) -> None:
        """核对切换请求、回到原范围的首包和回读工具后的下一包。"""
        target = await self.produce(profile=profile, interrupted=interrupted)
        case = self.case
        if changed:
            if profile:
                memory_command(self.data, "new", "off")
            else:
                case.store.revise(case.pid, case.key, 1, memory._FIXED, "old")
        model = ScriptedModel(
            AIMessage(content="已切换"),
            action("manage_context", action="recall", target_ids=[target]),
            AIMessage(content="已检查"),
        )
        async with case._offline(model):
            await self.ask("切换范围", "test-paper")
            await self.ask("回读原来的工具结果")
        self.assertEqual(len(model.requests), 3)
        self.assertNotIn(_DERIVED, str(model.requests[:2]))
        (receipt,) = [
            msg
            for msg in model.requests[-1]
            if msg.type == "tool" and msg.name == "manage_context"
        ]
        payload = json.loads(receipt.content)
        if changed or interrupted:
            self.assertNotIn(_DERIVED, str(model.requests[-1]))
            self.assertIn("error", payload)
        else:
            self.assertIn(_DERIVED, payload["text"])
            self.assertTrue(receipt.response_metadata["note_sources"])
        if changed:
            for marker in (_PROFILE, "PT_FAIL_81", "PT_FIX_82"):
                self.assertNotIn(marker, str(model.requests))

    async def test_interrupted_revision(self) -> None:
        """中断后另一会话更正手记，旧回执不得重新进入请求。"""
        await self.exercise(profile=False, interrupted=True, changed=True)

    async def test_interrupted_revocation(self) -> None:
        """中断后关闭用户偏好，旧回执不得重新进入请求。"""
        await self.exercise(profile=True, interrupted=True, changed=True)

    async def test_interrupted_unchanged_note(self) -> None:
        """手记仍有效但无完整轮次，不能推断回执仅来自这一条手记。"""
        await self.exercise(profile=False, interrupted=True, changed=False)

    async def test_interrupted_unchanged_profile(self) -> None:
        """偏好仍有效也不能替代缺失的原轮来源。"""
        await self.exercise(profile=True, interrupted=True, changed=False)

    async def test_completed_revision(self) -> None:
        """完整归档的手记在更正后失效。"""
        await self.exercise(profile=False, interrupted=False, changed=True)

    async def test_completed_revocation(self) -> None:
        """完整归档的授权在撤回后失效。"""
        await self.exercise(profile=True, interrupted=False, changed=True)

    async def test_completed_unchanged_note(self) -> None:
        """正常手记归档可回读，且工具消息仍携带来源。"""
        await self.exercise(profile=False, interrupted=False, changed=False)

    async def test_completed_unchanged_profile(self) -> None:
        """正常偏好归档可回读，且工具消息仍携带来源。"""
        await self.exercise(profile=True, interrupted=False, changed=False)
