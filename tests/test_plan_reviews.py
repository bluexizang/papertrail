"""用真实检索回执验证反证任务的逐片段判断、拒绝及重新提议。"""

from __future__ import annotations

import json
import unittest
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

from papertrail.research_plan import render_plan
from papertrail.sessions import SessionStore
from tests import test_harness as harness
from tests.test_harness import ScriptedModel, action

_CLAIM = "甲文的对齐方法完全不使用源域标签。"
_QUOTE = "Synthetic alpha alignment uses source labels."
_REASON = "甲文明确使用源域标签，与待审主张相反。"


class PlanReviewTests(unittest.IsolatedAsyncioTestCase):
    """复用临时库与脚本模型，所有提案均经实际研究图处理。"""

    async def asyncSetUp(self) -> None:
        """初始化两篇独立合成文献及检索任务。"""
        self.fixture = harness.HarnessTests()
        await self.fixture.asyncSetUp()
        self.addAsyncCleanup(self.fixture.asyncTearDown)
        self.chunk = self.fixture.passages[0]["chunk_id"]
        self.start = action(
            "manage_plan",
            action="add",
            tasks=[
                {
                    "id": "c",
                    "title": "查反例",
                    "kind": "countersearch",
                    "claim": _CLAIM,
                },
                {"id": "b", "title": "核对乙文", "kind": "read"},
            ],
        )
        self.search = action(
            "find_in_paper", paper_id=self.fixture.ids[0], query="alpha", plan_task="c"
        )

    def _review(self, chunk_id: str, quote: str) -> AIMessage:
        """向任务 c 提交一条待核对判断。"""
        return action(
            "manage_plan",
            action="assess",
            task_id="c",
            review={
                "chunk_id": chunk_id,
                "quote": quote,
                "stance": "refutes",
                "reason": _REASON,
            },
        )

    def _saved(self) -> dict[str, Any]:
        """从新连接读取落库状态。"""
        state = SessionStore(self.fixture.settings.data_dir).get("research")
        assert state is not None
        return state

    def _assert_rejected(self, model: ScriptedModel, proposal: AIMessage) -> None:
        """按工具调用编号核实拒绝确实反馈给模型。"""
        call_id = proposal.tool_calls[0]["id"]
        feedback = [
            msg.content
            for request in model.requests
            for msg in request
            if isinstance(msg, ToolMessage) and msg.tool_call_id == call_id
        ]
        self.assertTrue(feedback)
        self.assertIn("error", json.loads(feedback[0]))

    async def test_empty_search_does_not_justify_novelty(self) -> None:
        """普通文字和结构化答案都不能直接从无命中推出首次。"""
        search = action(
            "find_in_paper",
            paper_id=self.fixture.ids[0],
            query="zzunmatchedzz",
            plan_task="c",
        )
        fixed = "当前选篇中未检出，因此不能判断是否首次。"
        model = ScriptedModel(
            self.start,
            search,
            AIMessage(content="未检出，因此这是首次尝试。"),
            action("respond", message="未命中，所以不存在反例。"),
            action("respond", message=fixed),
        )
        result = await self.fixture.ask(model)
        self.assertEqual(result["result"]["message"], fixed)
        self.assertEqual(result["model_rounds"], 5)
        feedback = [
            json.loads(msg.content)
            for msg in model.requests[-1]
            if isinstance(msg, ToolMessage) and msg.name == "respond"
        ]
        self.assertEqual(
            feedback[-1]["validation_errors"][0]["reason"],
            "unsupported_search_inference",
        )

    async def test_claim_and_review_survive_completion(self) -> None:
        """完成后仍能从计划查看原主张并定位引文、立场和理由。"""
        finish = action("manage_plan", action="complete", task_id="c", summary="已复核")
        model = ScriptedModel(
            self.start,
            self.search,
            self._review(self.chunk, _QUOTE),
            finish,
            self.fixture.fact_reply(),
        )
        result = await self.fixture.ask(model)
        self.assertEqual(result["result"]["status"], "cited")
        state = self._saved()
        task = state["plan"]["c"]
        self.assertEqual(task["claim"], _CLAIM)
        self.assertIn(_CLAIM, render_plan(state))
        self.assertEqual(task["summary"], "已复核")
        self.assertIn(self.chunk, task["receipts"][0]["chunk_ids"])
        review = task["reviews"][self.chunk]
        self.assertEqual(review["quote"], _QUOTE)
        self.assertEqual(review["stance"], "refutes")
        self.assertEqual(review["reason"], _REASON)

    async def test_forged_quote_rejected_then_corrected(self) -> None:
        """真实片段编号不能掩盖伪造引文，模型可原轮重新提交。"""
        invalid = self._review(self.chunk, "Synthetic alpha uses no source labels.")
        model = ScriptedModel(
            self.start,
            self.search,
            invalid,
            self._review(self.chunk, _QUOTE),
            self.fixture.fact_reply(),
        )
        await self.fixture.ask(model)
        self._assert_rejected(model, invalid)
        reviews = self._saved()["plan"]["c"]["reviews"]
        self.assertEqual(list(reviews), [self.chunk])
        self.assertEqual(reviews[self.chunk]["quote"], _QUOTE)
        names = [name for name, _ in self.fixture.client.calls]
        self.assertEqual(names, ["find_in_paper"])

    async def test_other_task_evidence_cannot_be_borrowed(self) -> None:
        """乙文已被另一任务实际读取，仍不可用其真实原文冒充甲任务依据。"""
        read = action("read_paper", paper_id=self.fixture.ids[1], plan_task="b")
        other = self.fixture.passages[1]["chunk_id"]
        invalid = self._review(other, "Synthetic beta alignment uses source labels.")
        model = ScriptedModel(
            self.start,
            self.search,
            read,
            invalid,
            self._review(self.chunk, _QUOTE),
            self.fixture.fact_reply(),
        )
        await self.fixture.ask(model)
        self._assert_rejected(model, invalid)
        state = self._saved()
        self.assertIn(other, state["evidence"])
        self.assertIn(other, state["plan"]["b"]["receipts"][0]["chunk_ids"])
        self.assertNotIn(other, state["plan"]["c"]["receipts"][0]["chunk_ids"])
        self.assertEqual(list(state["plan"]["c"]["reviews"]), [self.chunk])
