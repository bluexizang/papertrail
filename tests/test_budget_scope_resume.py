"""用真实预算暂停和恢复验证首包前的资料范围变化。"""

from __future__ import annotations

import unittest
from dataclasses import replace
from unittest.mock import patch

from langchain_core.messages import AIMessage

from papertrail.request_scope import InputScope
from papertrail.sessions import SessionStore
from tests import test_harness as harness

_QUESTION = "Do not draw on previous work."
_HISTORY = "PT_PRE_DISPATCH_HISTORY_MARKER"
_THREAD = "research"


class BudgetScopeResumeTests(unittest.IsolatedAsyncioTestCase):
    """区分系统生成的暂停提示与模型已经产生的内容。"""

    async def asyncSetUp(self) -> None:
        """建立合成历史，所有请求交给本地脚本模型。"""
        offline = patch("socket.socket.connect", side_effect=AssertionError("禁止外联"))
        offline.start()
        self.addCleanup(offline.stop)
        self.case = harness.HarnessTests()
        await self.case.asyncSetUp()
        self.addAsyncCleanup(self.case.asyncTearDown)
        self.store = SessionStore(self.case.settings.data_dir)
        await self.case.ask(
            harness.ScriptedModel(AIMessage(content=_HISTORY)), "旧问题"
        )

    async def _pause(self, prior: InputScope) -> str:
        """令首包预留失败，保留真实暂停结果并给原轮追加额度。"""
        model = harness.ScriptedModel()
        limited = replace(self.case.settings, turn_token_budget=1)
        with (
            patch.object(self.case, "settings", limited),
            patch("papertrail.project_visibility.input_scope", return_value=prior),
        ):
            paused = await self.case.ask(model, _QUESTION)
        self.assertEqual(paused["session_status"], "paused")
        self.assertEqual(paused["result"]["reason_code"], "turn_tokens")
        self.assertEqual(model.requests, [])
        self.assertEqual(self.case.client.calls, [])
        state = self.store.get(_THREAD)
        self.assertEqual(state["input_scope"], prior.name)
        self.assertEqual(state["messages"][-1]["type"], "human")
        self.assertEqual(state["model_rounds"], 0)
        self.assertEqual(state["tool_calls"], 0)
        self.store.adjust_budget(_THREAD, "tokens", 2_000_000)
        return paused["turn_id"]

    async def _continue(self, turn_id: str) -> None:
        """原轮继续时只发当前问题，旧回答不得混入请求。"""
        model = harness.ScriptedModel(AIMessage(content="合成回答"))
        result = await self.case.ask(model, None)
        self.assertEqual(result["turn_id"], turn_id)
        self.assertEqual(result["session_status"], "ready")
        self.assertEqual(len(model.requests), 1)
        self.assertIn(_QUESTION, str(model.requests[0]))
        self.assertNotIn(_HISTORY, str(model.requests[0]))
        self.assertEqual(self.store.get(_THREAD)["input_scope"], "NO_MEMORY")

    async def _refuse(self) -> None:
        """拒绝风险恢复，不能改写原状态或再次派发工具。"""
        before = self.store.get(_THREAD)
        calls = list(self.case.client.calls)
        model = harness.ScriptedModel()
        with self.assertRaisesRegex(ValueError, "收窄"):
            await self.case.ask(model, None)
        self.assertEqual(model.requests, [])
        self.assertEqual(self.case.client.calls, calls)
        self.assertEqual(before, self.store.get(_THREAD))

    async def test_same_scope_before_dispatch(self) -> None:
        """保持既有禁历史限制，追加后正常继续。"""
        await self._continue(await self._pause(InputScope.NO_MEMORY))

    async def test_narrow_before_dispatch(self) -> None:
        """首次派发前收紧范围，按新权限重建输入。"""
        await self._continue(await self._pause(InputScope.NORMAL))

    async def test_legacy_narrow_before_dispatch(self) -> None:
        """旧库仅有同轮运行记录证明初始范围，也可安全续跑。"""
        turn_id = await self._pause(InputScope.NORMAL)
        state = self.store.acquire(_THREAD, "legacy")
        state.pop("input_scope")
        self.store.save(_THREAD, "legacy", state, release=True)
        await self._continue(turn_id)

    async def test_nonstandard_pause_refused(self) -> None:
        """有额外正文的暂停记录不能冒充预算占位。"""
        await self._pause(InputScope.NORMAL)
        state = self.store.acquire(_THREAD, "damaged")
        state["result"]["markdown"] += "\n旧回答片段 " + _HISTORY
        self.store.save(_THREAD, "damaged", state, release=True)
        await self._refuse()

    async def test_pause_after_read_refused(self) -> None:
        """真实阅读后耗尽模型次数，追加也不得跨范围复用回执。"""
        model = harness.ScriptedModel(
            harness.action("read_paper", paper_id=self.case.ids[0])
        )
        limited = replace(self.case.settings, max_model_rounds=1)
        with (
            patch.object(self.case, "settings", limited),
            patch(
                "papertrail.project_visibility.input_scope",
                return_value=InputScope.NORMAL,
            ),
        ):
            paused = await self.case.ask(model, _QUESTION)
        self.assertEqual(paused["result"]["reason_code"], "models")
        self.assertEqual([op for op, _ in self.case.client.calls], ["read_paper"])
        self.assertEqual(self.store.get(_THREAD)["messages"][-1]["type"], "tool")
        self.store.adjust_budget(_THREAD, "models", 1)
        await self._refuse()
