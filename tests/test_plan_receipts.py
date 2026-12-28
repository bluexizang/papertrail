"""通过脚本模型和真实图验证计划读取的执行边界及回执持久性。"""

from __future__ import annotations

import json
import unittest
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

from papertrail.research_plan import render_plan
from papertrail.sessions import SessionStore
from tests import test_harness as harness
from tests.test_harness import ScriptedModel, action


def _finish(task: str, summary: str) -> AIMessage:
    """提交指定任务的完成提议。"""
    return action("manage_plan", action="complete", task_id=task, summary=summary)


class PlanReceiptTests(unittest.IsolatedAsyncioTestCase):
    """组合使用现有临时库和模型夹具，避免重复收集原有测试。"""

    async def asyncSetUp(self) -> None:
        """为每个场景初始化两篇合成文献和进程内 MCP。"""
        self.fixture = harness.HarnessTests()
        await self.fixture.asyncSetUp()
        self.addAsyncCleanup(self.fixture.asyncTearDown)
        self.store = SessionStore(self.fixture.settings.data_dir)

    def _read(self, index: int, task: str) -> AIMessage:
        """读取指定论文并在调度层关联计划任务。"""
        return action("read_paper", paper_id=self.fixture.ids[index], plan_task=task)

    def _plan(self) -> dict[str, Any]:
        """重新读取持久化状态，避免误用内存中的任务对象。"""
        state = self.store.get("research")
        assert state is not None
        return state["plan"]

    def _check_receipt(self, task: str, call_id: str, index: int) -> None:
        """核对回执与工具提议、相应论文的证据片段一一关联。"""
        receipts = self._plan()[task]["receipts"]
        self.assertEqual(len(receipts), 1)
        self.assertEqual(receipts[0]["call_id"], call_id)
        self.assertEqual(receipts[0]["tool"], "read_paper")
        chunks = receipts[0]["chunk_ids"]
        self.assertIn(self.fixture.passages[index]["chunk_id"], chunks)
        self.assertNotIn(self.fixture.passages[1 - index]["chunk_id"], chunks)

    async def test_receipt_survives_completion_and_default_analysis(self) -> None:
        """读取回执随完成结果保留，默认分析任务无须再执行一次读取。"""
        start = action(
            "manage_plan",
            action="add",
            tasks=[
                {"id": "a", "title": "读取甲", "kind": "read"},
                {"id": "b", "title": "汇总依据", "after": ["a"]},
            ],
        )
        read = self._read(0, "a")
        model = ScriptedModel(
            start,
            read,
            _finish("a", "已读取甲"),
            _finish("b", "已汇总"),
            self.fixture.fact_reply(),
        )
        result = await self.fixture.ask(model)
        self.assertEqual(result["result"]["status"], "cited")
        self._check_receipt("a", read.tool_calls[0]["id"], 0)
        plan = self._plan()
        self.assertEqual(plan["a"]["summary"], "已读取甲")
        self.assertEqual(plan["b"]["kind"], "analysis")
        self.assertEqual(plan["b"]["summary"], "已汇总")
        self.assertEqual(len(self.fixture.client.calls), 1)
        self.assertNotIn("plan_task", self.fixture.client.calls[0][1])

    async def test_waiting_and_unsubstantiated_completion_rejected(self) -> None:
        """已有无关联证据不能冒充任务回执，等待项也不能发往 MCP。"""
        start = action(
            "manage_plan",
            action="add",
            tasks=[
                {"id": "a", "title": "读取甲", "kind": "read"},
                {"id": "b", "title": "读取乙", "kind": "read", "after": ["a"]},
            ],
        )
        unrelated = action("read_paper", paper_id=self.fixture.ids[0])
        premature = _finish("a", "虚报完成")
        waiting = self._read(1, "b")
        model = ScriptedModel(
            start, unrelated, premature, waiting, self.fixture.fact_reply()
        )
        await self.fixture.ask(model)
        plan = self._plan()
        for task in ("a", "b"):
            self.assertFalse(plan[task].get("summary"))
            self.assertFalse(plan[task].get("receipts"))
        self.assertEqual(
            [args["paper_id"] for _, args in self.fixture.client.calls],
            [self.fixture.ids[0]],
        )
        observations = {
            msg.tool_call_id: msg.content
            for msg in model.requests[-1]
            if isinstance(msg, ToolMessage)
        }
        for message in (premature, waiting):
            call_id = message.tool_calls[0]["id"]
            self.assertIn("error", json.loads(observations[call_id]))

    async def test_countersearch_keeps_only_actual_searches(self) -> None:
        """空检索可报告，重复请求和普通阅读均不能冒充新的反证检索。"""
        start = action(
            "manage_plan",
            action="add",
            tasks=[{"id": "c", "title": "查反例", "kind": "countersearch"}],
        )
        args = dict(
            paper_id=self.fixture.ids[0], query="zzzzunmatchedzzzz", plan_task="c"
        )
        model = ScriptedModel(
            start,
            self._read(0, "c"),
            action("find_in_paper", **args),
            action("find_in_paper", **args),
            _finish("c", "本次未检出"),
            action("read_paper", paper_id=self.fixture.ids[0]),
            self.fixture.fact_reply(),
        )
        await self.fixture.ask(model)
        task = self._plan()["c"]
        self.assertEqual(task["summary"], "本次未检出")
        self.assertEqual(len(task["receipts"]), 1)
        self.assertEqual(task["receipts"][0]["chunk_ids"], [])
        self.assertEqual(task["receipts"][0]["query"], args["query"])
        self.assertEqual(task["receipts"][0]["paper_ids"], [self.fixture.ids[0]])
        self.assertIn("keyword Top-5", render_plan({"plan": self._plan()}))
        self.assertIn("不能据此断言不存在", render_plan({"plan": self._plan()}))
        self.assertEqual(
            [name for name, _ in self.fixture.client.calls],
            ["find_in_paper", "read_paper"],
        )

    async def test_search_uses_effective_scope_and_mode(self) -> None:
        """并行路径记录实际注入的选篇范围与自动选出的检索方式。"""
        start = action(
            "manage_plan",
            action="add",
            tasks=[{"id": "c", "title": "检索例外", "kind": "countersearch"}],
        )
        batch = action("search_passages", query="alpha", plan_task="c", top_k=2)
        read = action("read_paper", paper_id=self.fixture.ids[0])
        batch.tool_calls += read.tool_calls
        model = ScriptedModel(start, batch, self.fixture.fact_reply())
        await self.fixture.ask(model, paper_ids=self.fixture.ids[:1])
        receipt = self._plan()["c"]["receipts"][0]
        self.assertEqual(receipt["paper_ids"], self.fixture.ids[:1])
        self.assertEqual(receipt["mode"], "keyword")
        self.assertEqual(receipt["requested_mode"], "auto")
        self.assertEqual(receipt["top_k"], 2)
        self.assertTrue(receipt["chunk_ids"])

    async def test_parallel_receipt_survives_disconnect_and_resume(self) -> None:
        """并发首项断连时先提交后项，原轮恢复只补首项且不串证据。"""
        start = action(
            "manage_plan",
            action="add",
            tasks=[
                {"id": "a", "title": "读取甲", "kind": "read"},
                {"id": "b", "title": "读取乙", "kind": "read"},
            ],
        )
        batch = self._read(0, "a")
        batch.tool_calls += self._read(1, "b").tool_calls
        first, second = [call["id"] for call in batch.tool_calls]
        self.fixture.client.fail_once = "read_paper"
        with self.assertRaises(ConnectionError):
            await self.fixture.ask(ScriptedModel(start, batch))
        self.assertFalse(self._plan()["a"].get("receipts"))
        self._check_receipt("b", second, 1)
        resumed = ScriptedModel(
            _finish("a", "甲已读取"),
            _finish("b", "乙已读取"),
            self.fixture.fact_reply(),
        )
        result = await self.fixture.ask(resumed, None)
        self.assertEqual(result["result"]["status"], "cited")
        self.assertEqual(
            [args["paper_id"] for _, args in self.fixture.client.calls],
            [self.fixture.ids[0], self.fixture.ids[1], self.fixture.ids[0]],
        )
        self._check_receipt("a", first, 0)
        self._check_receipt("b", second, 1)
        self.assertEqual(self._plan()["a"]["summary"], "甲已读取")
        self.assertEqual(self._plan()["b"]["summary"], "乙已读取")
