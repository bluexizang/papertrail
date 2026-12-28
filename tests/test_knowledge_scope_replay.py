"""用合成文献实测范围换版、终端重开和中断恢复的最终模型可见内容。"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import unittest
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, redirect_stdout
from typing import Any
from unittest.mock import patch

from langchain_core.messages import AIMessage

from papertrail.jobs import JobManager
from papertrail.knowledge_bases import KnowledgeBaseRegistry
from papertrail.sessions import SessionStore
from papertrail.terminal import chat_loop
from papertrail.web import ResearchRequest
from tests import test_harness as harness

_MULTIPLE = "knowledge_base_ids" in ResearchRequest.model_fields


def selection(key: str) -> dict[str, Any]:
    """按运行版本提供显式单选。"""
    return {"knowledge_base_ids": [key]} if _MULTIPLE else {"knowledge_base_id": key}


class KnowledgeScopeReplayTests(unittest.IsolatedAsyncioTestCase):
    """验证真实执行图、进程内文献工具、脚本模型与临时存档。"""

    async def asyncSetUp(self) -> None:
        """准备两篇论文，甲库只含第一篇，乙库含两篇。"""
        guard = patch("socket.socket.connect", side_effect=AssertionError("禁止外联"))
        guard.start()
        self.addCleanup(guard.stop)
        self.case = harness.HarnessTests()
        await self.case.asyncSetUp()
        self.addCleanup(self.case.temporary.cleanup)
        self.settings = self.case.settings
        self.store = SessionStore(self.settings.data_dir)
        registry = KnowledgeBaseRegistry(self.settings.data_dir)
        self.a, self.b = [registry.create(name)["id"] for name in ("甲", "乙")]
        registry.add_papers(self.a, self.case.ids[:1])
        registry.add_papers(self.b, self.case.ids)

    @asynccontextmanager
    async def connection(
        self, *args: Any, **kwargs: Any
    ) -> AsyncIterator[harness.InProcessClient]:
        """执行真实工具定义，不启动远端服务。"""
        yield self.case.client

    def change_archive(self, fields: dict[str, Any]) -> str:
        """保留原轮次，按另一种选库格式重建历史范围及其归档键。"""
        state = self.store.acquire("research", "fixture")
        scope = state["scope"]
        scope.pop("knowledge_base_id", None)
        scope.pop("knowledge_base_ids", None)
        scope.update(fields)
        key = hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()
        state["scope_id"] = key
        self.store.save("research", "fixture", state, release=True)
        return key

    async def test_reopen_to_actual_model_and_library(self) -> None:
        """旧快照自动重算后，目录、工具查询和两次模型输入均只含甲库。"""
        await self.case.ask(
            harness.ScriptedModel(AIMessage(content="PT_PRIOR_SCOPE")),
            **selection(self.a),
        )
        foreign = (
            {"knowledge_base_id": self.a}
            if _MULTIPLE
            else {"knowledge_base_ids": [self.a]}
        )
        old_key = self.change_archive(foreign)
        self.store.save_evidence("research", old_key, {"tag": {"text": "范围标记"}})
        args = argparse.Namespace(
            thread="research", online_only=False, online=False, folder=None
        )
        model = harness.ScriptedModel(
            harness.action("list_papers"), AIMessage(content="读取成功")
        )
        with (
            patch("papertrail.runtime.ROOT", self.case.root),
            patch("papertrail.runtime.create_chat_model", return_value=model),
            patch("papertrail.runtime.connect_research_tools", self.connection),
            patch("builtins.input", side_effect=["列出当前论文", "/exit"]),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(await chat_loop(self.settings, args), 0)
        self.assertEqual(len(model.requests), 2)
        self.assertEqual(len(self.case.client.calls), 1)
        name, params = self.case.client.calls[0]
        self.assertEqual(name, "list_papers")
        self.assertEqual(params["paper_ids"], self.case.ids[:1])
        for messages in model.requests:
            self.assertIn(self.case.ids[0], str(messages))
            self.assertNotIn(self.case.ids[1], str(messages))
            self.assertIn("PT_PRIOR_SCOPE", str(messages))
        for _ in range(2):
            state = self.store.get("research")
            self.assertEqual(state["scope_id"], old_key)
            self.assertEqual(state["scope"]["paper_ids"], self.case.ids[:1])
            self.assertIsNotNone(self.store.get_evidence("research", old_key, "tag"))
            await self.case.ask(
                harness.ScriptedModel(AIMessage(content="原库继续")),
                **selection(self.a),
            )
        # 即使手选同一篇，换库后也不能复用原范围历史。
        other = harness.ScriptedModel(AIMessage(content="切换完成"))
        await self.case.ask(other, paper_ids=self.case.ids[:1], **selection(self.b))
        changed = self.store.get("research")["scope_id"]
        self.assertNotEqual(changed, old_key)
        self.assertIsNone(self.store.get_evidence("research", changed, "tag"))
        self.assertNotIn("PT_PRIOR_SCOPE", str(other.requests))

    async def test_interrupted_invalid_scope_preserves_retry(self) -> None:
        """范围冲突或缺少原轮快照时不送模型，修复后仍能继续原轮次。"""
        with self.assertRaises(ConnectionError):
            await self.case.ask(
                harness.ScriptedModel(ConnectionError("合成中断")), **selection(self.a)
            )
        original = self.store.get("research")
        for fields in (
            {"knowledge_base_id": self.a, "knowledge_base_ids": [self.b]},
            {"knowledge_base_ids": []},
            {"knowledge_base_ids": [self.a], "paper_ids": None},
        ):
            with self.subTest(fields=fields):
                self.store.acquire("research", "reset")
                self.store.save("research", "reset", original, release=True)
                self.change_archive(fields)
                before = self.store.get("research")
                model = harness.ScriptedModel(AIMessage(content="不应派发"))
                with self.assertRaises(ValueError):
                    await self.case.ask(model, question=None)
                self.assertFalse(model.requests)
                self.assertEqual(self.store.get("research"), before)
        self.assertFalse(self.case.client.calls)
        self.store.acquire("research", "fix")
        self.store.save("research", "fix", original, release=True)
        accepted = harness.ScriptedModel(AIMessage(content="原轮继续"))
        result = await self.case.ask(accepted, question=None)
        self.assertEqual(result["turn_id"], original["turn_id"])
        self.assertEqual(len(accepted.requests), 1)
        self.assertNotIn(self.case.ids[1], str(accepted.requests))

    async def test_unrelated_archive_key_is_not_a_schema_change(self) -> None:
        """范围正文看似相同但归档键属于别库时，不能借字段兼容复用历史。"""
        await self.case.ask(
            harness.ScriptedModel(AIMessage(content="PT_WRONG_LIBRARY")),
            paper_ids=self.case.ids[:1],
            **selection(self.b),
        )
        state = self.store.acquire("research", "fixture")
        other_key = state["scope_id"]
        state["scope"].update(selection(self.a))
        self.store.save("research", "fixture", state, release=True)
        self.store.save_evidence("research", other_key, {"tag": {"text": "乙库标记"}})
        model = harness.ScriptedModel(AIMessage(content="新轮答复"))
        await self.case.ask(model, paper_ids=self.case.ids[:1], **selection(self.a))
        actual = self.store.get("research")["scope_id"]
        self.assertNotEqual(actual, other_key)
        self.assertIsNone(self.store.get_evidence("research", actual, "tag"))
        self.assertNotIn("PT_WRONG_LIBRARY", str(model.requests))

    async def test_job_replay_keeps_scope_and_does_not_queue_conflict(self) -> None:
        """排队研究经真实执行图重放，冲突任务拒绝创建重试后继。"""
        manager = JobManager(self.settings)
        payload = {
            "thread_id": "job-replay",
            "question": "列出原知识库",
            "knowledge_base_ids": [self.a],
        }
        job = manager.store.create("research", payload)
        model = harness.ScriptedModel(AIMessage(content="完成"))
        with (
            patch("papertrail.runtime.ROOT", self.case.root),
            patch("papertrail.runtime.create_chat_model", return_value=model),
            patch("papertrail.runtime.connect_research_tools", self.connection),
        ):
            result = await manager._execute(job["id"])
        self.assertEqual(result["scope"]["paper_ids"], self.case.ids[:1])
        self.assertEqual(len(model.requests), 1)
        self.assertIn(self.case.ids[0], str(model.requests))
        self.assertNotIn(self.case.ids[1], str(model.requests))
        invalid = manager.store.create(
            "research", {**payload, "knowledge_base_id": self.b}
        )
        self.assertTrue(manager.store.update(invalid["id"], "failed"))
        before = manager.store.list()
        with self.assertRaises(ValueError):
            await manager.retry(invalid["id"])
        self.assertEqual(manager.store.list(), before)
        self.assertTrue(manager.queue.empty())
