"""受限轮的运行回显、逐步快照、暂停恢复与后续普通会话。"""

from __future__ import annotations

import asyncio
import inspect
import json
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

from langchain_core.messages import AIMessage

from papertrail.knowledge_bases import KnowledgeBaseRegistry
from papertrail.runtime import run_question
from papertrail.sessions import SessionStore
from papertrail.tracing import corpus_snapshot, replace_snapshot
from tests import test_harness as harness

_OLD = ("PT_PREVIOUS_GOAL", "PT_PREVIOUS_REPLY", "PT_ARCHIVED_TEXT", "PT_OLD_PIN")


class TurnResultIsolationTests(unittest.IsolatedAsyncioTestCase):
    """使用独立 SQLite 与脚本回执验证两种受限模式。"""

    async def asyncSetUp(self) -> None:
        network = patch("socket.socket.connect", side_effect=AssertionError("禁止联网"))
        network.start()
        self.addCleanup(network.stop)
        self.case = harness.HarnessTests()
        await self.case.asyncSetUp()
        self.addCleanup(self.case.temporary.cleanup)
        self.store = SessionStore(self.case.settings.data_dir)
        self.registry = KnowledgeBaseRegistry(self.case.settings.data_dir)
        self.keys: list[str] = []
        self.selected: dict[str, Any] = {"paper_ids": self.case.ids}
        # 提交基线使用单库，开发工作区可选择多个库。两边都应保留两篇论文。
        if "knowledge_base_ids" in inspect.signature(run_question).parameters:
            for i, paper in enumerate(self.case.ids):
                key = self.registry.create(f"合成库{i}")["id"]
                self.registry.add_papers(key, [paper])
                self.keys.append(key)
            self.selected["knowledge_base_ids"] = self.keys
        else:
            key = self.registry.create("合成库")["id"]
            self.registry.add_papers(key, self.case.ids)
            self.keys.append(key)
            self.selected["knowledge_base_id"] = key
        await self.case.ask(
            harness.ScriptedModel(
                harness.action("read_paper", paper_id=self.case.ids[0]),
                harness.action("update_research_notes", goal=_OLD[0]),
                AIMessage(content=_OLD[1]),
            ),
            **self.selected,
        )
        state = self.store.acquire("research", "inject")
        self.original_scope = state["scope"]
        state["evidence"]["archive"] = {
            "paper_id": "past",
            "chunk_id": "archive",
            "text": _OLD[2],
        }
        state["context_pins"] = [_OLD[3]]
        self.store.save("research", "inject", state, release=True)
        self.snapshots: list[str] = []

    def capture(self, temporary: Path, target: Path) -> None:
        """读取每次发布前的临时文件，不能只检查最终覆盖的结果。"""
        self.snapshots.append(temporary.read_text(encoding="utf8"))
        replace_snapshot(temporary, target)

    def check_run(self, directory: Path, only: bool) -> dict[str, Any]:
        """同时检查运行目录、最新快照、增量日志与输出正文。"""
        paths = [
            directory / "trace.json",
            directory / "events.jsonl",
            directory.parents[1] / "trace.json",
        ]
        if (directory / "answer.md").exists():
            paths.append(directory / "answer.md")
        for text in [*self.snapshots, *(p.read_text(encoding="utf8") for p in paths)]:
            for old in _OLD:
                self.assertFalse(old in text, old)
            if only:
                for key in self.case.ids + self.keys:
                    self.assertFalse(key in text, key)
        trace = json.loads(paths[0].read_text(encoding="utf8"))
        coverage = trace["coverage"]
        self.assertEqual(coverage["active_evidence_paper_ids"], [] if only else None)
        if not only:
            self.assertEqual(coverage["active_evidence_status"], "unknown")
        self.assertFalse(trace.get("last_state", {}).get("notes"))
        self.assertEqual(trace["corpus"]["paper_count"], 0 if only else 2)
        return trace

    async def exercise(self, only: bool, interrupt: bool) -> None:
        """运行受限问答，可选取消后按原轮恢复，最后确认普通记忆仍在。"""
        question = "/only 仅整理本条合成文字" if only else "/fresh 重新读取所选论文"
        answer = AIMessage(content="PT_CURRENT_RESULT")
        model = harness.ScriptedModel(
            *(
                []
                if only
                else [harness.action("read_paper", paper_id=self.case.ids[1])]
            ),
            *([asyncio.CancelledError()] if interrupt else []),
            answer,
        )
        with (
            patch(
                "papertrail.runtime.corpus_snapshot", wraps=corpus_snapshot
            ) as snapshot,
            patch("papertrail.tracing.replace_snapshot", self.capture),
        ):
            if interrupt:
                with self.assertRaises(asyncio.CancelledError):
                    await self.case.ask(model, question, **self.selected)
                paused = self.store.get("research")
                self.assertEqual(paused["status"], "paused")
                root = self.case.root / "outputs" / "research"
                run = json.loads((root / "trace.json").read_text(encoding="utf8"))[
                    "run_id"
                ]
                trace = self.check_run(root / "runs" / run, only)
                self.assertEqual(trace["status"], "cancelled")
                output = await self.case.ask(model, None)
                self.assertEqual(paused["turn_id"], output["turn_id"])
            else:
                output = await self.case.ask(model, question, **self.selected)
            self.assertGreater(len(self.snapshots), 2)
            trace = self.check_run(Path(output["trace"]).parent, only)
            self.assertEqual(snapshot.call_count, 0 if only else 1 + int(interrupt))
        self.assertEqual(output["notes"], {})
        self.assertIn("PT_CURRENT_RESULT", output["result"]["markdown"])
        for old in _OLD:
            self.assertNotIn(old, str(output))
            self.assertNotIn(old, str(model.requests))
        if only:
            self.assertEqual(output["scope"]["paper_ids"], [])
            self.assertNotIn("Synthetic alpha", str(model.requests))
            self.assertFalse(trace["effective_request"]["paper_ids"])
        else:
            self.assertIn("Synthetic beta", str(model.requests))
            if not interrupt:
                self.assertIn(
                    self.case.ids[1], trace["coverage"]["observed_source_ids_this_run"]
                )
            self.assertEqual(output["scope"], self.original_scope)
        state = self.store.get("research")
        self.assertEqual(state["scope"], self.original_scope)
        self.assertEqual(state["notes"]["goal"], _OLD[0])
        self.assertIn(_OLD[1], str(state["messages"]))
        self.assertEqual(state["evidence"]["archive"]["text"], _OLD[2])
        self.assertIn(_OLD[3], state["context_pins"])
        normal = harness.ScriptedModel(AIMessage(content="普通回答"))
        following = await self.case.ask(normal, "继续研究", **self.selected)
        self.assertIn(_OLD[0], str(normal.requests))
        self.assertEqual(following["notes"]["goal"], _OLD[0])
        normal_trace = json.loads(Path(following["trace"]).read_text(encoding="utf8"))
        self.assertEqual(normal_trace["last_state"]["notes"]["goal"], _OLD[0])
        self.assertIn("past", normal_trace["coverage"]["active_evidence_paper_ids"])

    async def test_budget_pause_only(self) -> None:
        self.case.settings = replace(self.case.settings, turn_token_budget=1)
        model = harness.ScriptedModel(AIMessage(content="已恢复"))
        with (
            patch("papertrail.runtime.corpus_snapshot", wraps=corpus_snapshot) as spy,
            patch("papertrail.tracing.replace_snapshot", self.capture),
        ):
            paused = await self.case.ask(model, "/only 预算", **self.selected)
            self.assertEqual(paused["result"]["reason_code"], "turn_tokens")
            self.assertEqual(paused["notes"], {})
            self.assertFalse(model.requests)
            self.check_run(Path(paused["trace"]).parent, True)
            self.store.adjust_budget("research", "tokens", 100000)
            resumed = await self.case.ask(model, None, **self.selected)
            self.assertEqual(resumed["turn_id"], paused["turn_id"])
            self.assertIn("已恢复", resumed["result"]["markdown"])
            self.check_run(Path(resumed["trace"]).parent, True)
            spy.assert_not_called()

    async def test_failure_fresh(self) -> None:
        model = harness.ScriptedModel(
            harness.action("read_paper", paper_id=self.case.ids[1]),
            ConnectionError("合成故障"),
            AIMessage(content="故障已恢复"),
        )
        with patch("papertrail.tracing.replace_snapshot", self.capture):
            with self.assertRaises(ConnectionError):
                await self.case.ask(model, "/fresh 合成请求", **self.selected)
            root = self.case.root / "outputs" / "research"
            run = json.loads((root / "trace.json").read_text(encoding="utf8"))["run_id"]
            trace = self.check_run(root / "runs" / run, False)
            self.assertEqual(trace["status"], "failed")
            self.assertIn(
                self.case.ids[1], trace["coverage"]["observed_source_ids_this_run"]
            )
            count = len(self.case.client.calls)
            resumed = await self.case.ask(model, None)
            self.assertEqual(len(self.case.client.calls), count)
            self.assertIn("故障已恢复", resumed["result"]["markdown"])
            self.check_run(Path(resumed["trace"]).parent, False)

    async def test_only(self) -> None:
        await self.exercise(True, False)

    async def test_fresh(self) -> None:
        await self.exercise(False, False)

    async def test_resume_only(self) -> None:
        await self.exercise(True, True)

    async def test_resume_fresh(self) -> None:
        await self.exercise(False, True)
