"""验证终端重开、排队任务和导入预检读取同一种持久化选库范围。"""

from __future__ import annotations

import argparse
import io
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

from langchain_core.tools import StructuredTool

from papertrail.config import Settings
from papertrail.jobs import JobManager
from papertrail.knowledge_bases import KnowledgeBaseRegistry
from papertrail.sessions import SessionStore
from papertrail.terminal import chat_loop
from papertrail.tools import ToolExecutor
from papertrail.web import ResearchRequest
from tests.test_terminal import state_for


class SavedKnowledgeScopeTests(unittest.IsolatedAsyncioTestCase):
    """自动重算论文范围时，不能把不支持的库范围静默转换成全库。"""

    def setUp(self) -> None:
        """两座临时库分别包含不同的合成论文，不读取个人配置。"""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.settings = Settings(data_dir=Path(temporary.name))
        self.store = SessionStore(self.settings.data_dir)
        registry = KnowledgeBaseRegistry(self.settings.data_dir)
        first = registry.create("甲")["id"]
        second = registry.create("乙")["id"]
        registry.add_papers(first, ["a" * 24])
        registry.add_papers(second, ["b" * 24])
        multi = "knowledge_base_ids" in ResearchRequest.model_fields
        self.cases = [
            ({"knowledge_base_ids": [first]}, [first]),
            ({"knowledge_base_id": first, "knowledge_base_ids": [second]}, None),
            ({"knowledge_base_ids": []}, None),
            (
                {"knowledge_base_ids": [first, second]},
                [first, second] if multi else None,
            ),
        ]

    def _check_dispatch(self, run: AsyncMock, expected: list[str] | None) -> None:
        """在真实执行入口核对选库参数，无法表达的组合不能派发。"""
        if expected is None:
            run.assert_not_awaited()
            return
        run.assert_awaited_once()
        request = run.await_args.kwargs
        self.assertIsNone(request["paper_ids"])
        selected = request.get("knowledge_base_ids", [request.get("knowledge_base_id")])
        self.assertCountEqual(selected or [], expected)

    async def test_reopen_auto_scope(self) -> None:
        """自动刷新时旧论文快照会被释放，选库约束必须保留。"""
        for index, (fields, expected) in enumerate(self.cases):
            with self.subTest(fields=fields):
                thread = f"reader-{index}"
                state = state_for("合成历史", f"turn-{index}")
                state["auto_papers"] = True
                state["scope"].update(fields, paper_ids=["a" * 24])
                self.store.acquire(thread, "seed")
                self.store.save(thread, "seed", state, release=True)
                args = argparse.Namespace(
                    thread=thread, online_only=False, online=False, folder=None
                )
                run = AsyncMock(return_value={"result": {"markdown": "合成回答"}})
                with (
                    patch("builtins.input", side_effect=["继续检索", "/exit"]),
                    patch("papertrail.runtime.run_question", run),
                    redirect_stdout(io.StringIO()),
                    self.assertRaises(ValueError)
                    if expected is None
                    else nullcontext(),
                ):
                    await chat_loop(self.settings, args)
                self._check_dispatch(run, expected)

    async def test_queued_research(self) -> None:
        """从临时任务库重读尚未启动的任务，跳过浏览器入队校验。"""
        manager = JobManager(self.settings)
        for fields, expected in self.cases:
            with self.subTest(fields=fields):
                payload = {"thread_id": "reader", "question": "继续检索", **fields}
                job = manager.store.create("research", payload)
                run = AsyncMock(return_value={})
                with (
                    patch("papertrail.runtime.run_question", run),
                    self.assertRaises(ValueError)
                    if expected is None
                    else nullcontext(),
                ):
                    await manager._execute(job["id"])
                self._check_dispatch(run, expected)

    def test_import_without_explicit_target(self) -> None:
        """单选导入当前库，多选或无效记录均不可自行猜测导入目标。"""
        name = "import_downloaded_paper"
        tool = StructuredTool(
            name=name, description="合成导入", args_schema={"type": "object"}
        )
        executor = ToolExecutor(self.settings, Mock(), [tool], self.store, "reader")
        for fields, expected in self.cases:
            with self.subTest(fields=fields):
                state: dict[str, Any] = {"scope": {"paper_ids": [], **fields}}
                if expected is None or len(expected) > 1:
                    with self.assertRaises(ValueError):
                        executor.prepare(name, {}, state)
                else:
                    args = executor.prepare(name, {}, state)
                    self.assertEqual(args["knowledge_base_id"], expected[0])
