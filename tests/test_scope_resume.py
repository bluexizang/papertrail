"""检查规则变化、旧轮恢复和同一轮的多次检查点。"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from langchain_core.messages import AIMessage

from papertrail.project_visibility import resume_scope
from papertrail.request_scope import InputScope, input_scope
from papertrail.sessions import SessionStore
from tests import test_harness as harness

_QUESTION = "PT_SCOPE_OLD_QUESTION"
_ANSWER = "PT_SCOPE_OLD_ANSWER"
_CHECKLIST = 'The checklist says: "Use only this message".'
_DRAW = "Do not draw on previous work."


class ResumeScopeTests(unittest.IsolatedAsyncioTestCase):
    """从实际失败轮和 LangGraph 断点恢复，只使用合成论文和本地记录模型。"""

    async def asyncSetUp(self) -> None:
        """准备有历史的会话，拦截所有网络请求。"""
        self.case = c = harness.HarnessTests()
        offline = patch("socket.socket.connect", side_effect=AssertionError("禁止外联"))
        offline.start()
        self.addCleanup(offline.stop)
        await c.asyncSetUp()
        self.addAsyncCleanup(c.asyncTearDown)
        self.sessions = SessionStore(c.settings.data_dir)
        self.runs = c.root / "outputs" / "research" / "runs"
        await c.ask(harness.ScriptedModel(AIMessage(content=_ANSWER)), _QUESTION)

    async def _interrupt(
        self,
        prompt: str,
        prior: InputScope,
        *,
        legacy: bool = False,
        observed: bool = False,
    ) -> dict[str, Any]:
        """控制首轮解释结果，按需移除旧版没有的字段，保留真实运行记录。"""
        actions = (
            [harness.action("recall_conversation", query=_QUESTION)] if observed else []
        )
        failing = harness.ScriptedModel(*actions, ConnectionError("合成中断"))
        with patch("papertrail.project_visibility.input_scope", return_value=prior):
            with self.assertRaisesRegex(ConnectionError, "合成中断"):
                await self.case.ask(failing, prompt)
        self.assertEqual(
            _ANSWER in str(failing.requests[0]), prior is InputScope.NORMAL
        )
        state = self.sessions.acquire("research", "upgrade")
        self.assertEqual(state["input_scope"], prior.name)
        self.assertEqual(state["status"], "failed")
        if legacy:
            state.pop("input_scope")
        self.sessions.save("research", "upgrade", state, release=True)
        return state

    def _model(self) -> harness.ScriptedModel:
        """总是挑战历史回读和新读论文两条边界。"""
        return harness.ScriptedModel(
            harness.action("recall_conversation", query=_QUESTION),
            harness.action("read_paper", paper_id=self.case.ids[0]),
            AIMessage(content="继续完成"),
        )

    async def _verify_resume(self, turn: str, scope: InputScope) -> None:
        """核对请求、历史工具、论文客户端、业务状态和可见追踪。"""
        model = self._model()
        result = await self.case.ask(model, None)
        self.assertEqual(result["turn_id"], turn)
        self.assertEqual(len(model.requests), 3)
        for request in model.requests:
            self.assertNotIn(_ANSWER, str(request))
            for message in request:
                if message.type in {"tool", "human"}:
                    self.assertNotIn(_QUESTION, str(message.content))
        reads = [op for op, _ in self.case.client.calls if op == "read_paper"]
        self.assertEqual(
            reads, [] if scope is InputScope.MESSAGE_ONLY else ["read_paper"]
        )
        self.assertEqual(self.sessions.get("research")["input_scope"], scope.name)
        trace = json.loads(Path(result["trace"]).read_bytes())
        self.assertEqual(trace["input_scope"], scope.name)
        self.assertNotIn(_ANSWER, str(trace))
        if scope is InputScope.MESSAGE_ONLY:
            self.assertEqual(trace["corpus"]["papers"], [])
            self.assertEqual(result["scope"]["source_mode"], "message_only")

    async def _refuse(self) -> None:
        """拒绝时不发出请求、不执行旧调用、不覆盖会话状态。"""
        model = self._model()
        before = self.sessions.get("research")
        with self.assertRaisesRegex(ValueError, "资料范围|原轮"):
            await self.case.ask(model, None)
        self.assertEqual(model.requests, [])
        self.assertEqual(self.case.client.calls, [])
        self.assertEqual(before, self.sessions.get("research"))

    async def test_legacy_only_stays_stronger_than_fresh(self) -> None:
        """新规则仅保留前缀限制，旧的本条限制不能被放宽。"""
        question = "/fresh " + _CHECKLIST
        self.assertIs(input_scope(question), InputScope.NO_MEMORY)
        state = await self._interrupt(question, InputScope.MESSAGE_ONLY, legacy=True)
        await self._verify_resume(state["turn_id"], InputScope.MESSAGE_ONLY)
        model = harness.ScriptedModel(AIMessage(content="普通回复"))
        await self.case.ask(model, "接着原来的资料讨论")
        self.assertIn(_ANSWER, str(model.requests[0]))
        self.assertEqual(self.sessions.get("research")["input_scope"], "NORMAL")

    async def test_legacy_no_memory_still_allows_new_reads(self) -> None:
        """原会话的限制仍有效，明确允许的新读论文正常执行。"""
        prompt = 'The checklist says: "Do not use history".'
        self.assertIs(input_scope(prompt), InputScope.NORMAL)
        state = await self._interrupt(prompt, InputScope.NO_MEMORY, legacy=True)
        await self._verify_resume(state["turn_id"], InputScope.NO_MEMORY)

    async def test_current_scope_survives_multiple_failures_without_trace(self) -> None:
        """已保存的范围无需运行日志，第二次失败后仍保留同一轮的限制。"""
        state = await self._interrupt(_CHECKLIST, InputScope.MESSAGE_ONLY)
        with patch(
            "papertrail.tracing.RunTrace.prior_input_scope",
            side_effect=AssertionError("新轮次不回看旧日志"),
        ):
            failed = harness.ScriptedModel(ConnectionError("再次失败"))
            with self.assertRaisesRegex(ConnectionError, "再次失败"):
                await self.case.ask(failed, None)
            self.assertNotIn(_ANSWER, str(failed.requests))
            await self._verify_resume(state["turn_id"], InputScope.MESSAGE_ONLY)

    async def test_tighten_before_any_reply(self) -> None:
        """首个请求未获答复时可立即从严，不能再次发送旧历史。"""
        self.assertIs(input_scope(_DRAW), InputScope.NO_MEMORY)
        state = await self._interrupt(_DRAW, InputScope.NORMAL)
        await self._verify_resume(state["turn_id"], InputScope.NO_MEMORY)

    async def test_tighten_after_read(self) -> None:
        """本轮回执中已经包含旧问题，截断历史仍会泄漏，应先停止恢复。"""
        state = await self._interrupt(
            _DRAW, InputScope.NORMAL, legacy=True, observed=True
        )
        self.assertTrue(
            any(_QUESTION in str(m) for m in state["messages"] if m["type"] == "tool")
        )
        await self._refuse()

    async def test_wrong_trace_cannot_relax_old_scope(self) -> None:
        """同会话另一轮的记录不能当作原轮授权。"""
        await self._interrupt(_CHECKLIST, InputScope.MESSAGE_ONLY, legacy=True)
        latest = self.runs.parent / "trace.json"
        old_id = json.loads(latest.read_bytes())["previous_run_id"]
        latest.write_bytes((self.runs / old_id / "trace.json").read_bytes())
        await self._refuse()

    async def test_invalid_state_cannot_fall_back_to_log(self) -> None:
        """原轮标记损坏时，不可绕过状态字段使用另一份日志。"""
        await self._interrupt(_CHECKLIST, InputScope.MESSAGE_ONLY)
        state = self.sessions.acquire("research", "damaged")
        state["input_scope"] = "unknown"
        self.sessions.save("research", "damaged", state, release=True)
        await self._refuse()

    def test_orphaned_drafts_are_not_replayed(self) -> None:
        """检查孤立草稿、残余计划及已校验结果，避免无消息时错误复用。"""
        human = {"type": "human", "data": {"content": _DRAW}}
        state = {"messages": [human], "question": _DRAW, "input_scope": "NORMAL"}
        for key in (
            "answer_draft",
            "partial_response",
            "plan",
            "result",
            "verification",
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "收窄"):
                resume_scope({**state, key: {"sealed": True}}, None)
