"""跨会话只更新人工复核，核对模型实收、历史问答及窗口外工具原文。"""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, ToolMessage

from papertrail.project_commands import prepare_question, project_command
from papertrail.project_lookup import lookup
from papertrail.projects import ProjectStore
from papertrail.sessions import SessionStore
from tests import test_harness as harness
from tests.test_harness import ScriptedModel, action

_DECISION = "优先进行对照 PT_DECISION_71"
_ANSWER = "沿用旧安排 PT_REPLY_72"
_DERIVED = "派生笔记 PT_DERIVED_73"
_SOURCE = "Synthetic alpha alignment uses source labels."
_SEARCH = "松石方案"
_INITIAL = "PT_REVIEW_74"
_LATER = "PT_REVIEW_75"
_LINK = "PT_LINK_76"


class ReviewRequestFlowTests(unittest.IsolatedAsyncioTestCase):
    """保持发现和决策正文不变，比较保存复核、仅预览和无依赖对照。"""

    async def asyncSetUp(self) -> None:
        """用临时文献库实际收录命中段，两个会话只共享合成项目。"""
        guard = patch("socket.socket.connect", side_effect=AssertionError("禁止外联"))
        guard.start()
        self.addCleanup(guard.stop)
        self.case = harness.HarnessTests()
        await self.case.asyncSetUp()
        self.addCleanup(self.case.temporary.cleanup)
        self.data = self.case.settings.data_dir
        self.store = ProjectStore(self.data / "projects.sqlite3")
        self.pid = self.store.create("对照实验", thread_id="author")["id"]
        self.store.bind("reader", self.pid)
        paper = self.case.ids[0]
        found = lookup(self.store, "author", f"find {paper} 标签 alignment", [paper])
        command = next(
            line.removeprefix("/project ")
            for line in found.splitlines()
            if line.startswith("/project accept ")
        )
        lookup(self.store, "author", command, [paper])
        self.finding = self.store.items(self.pid)[0]["id"]
        self.snapshot = self.store.snapshot(self.pid, self.finding, thread_id="author")
        self.assertIn(_SOURCE, str(self.snapshot))
        self.review("支持", _INITIAL, save=True)
        self.key = self.store.add(self.pid, "decision", _DECISION, "author")["id"]

    def review(self, stance: str, reason: str, *, save: bool) -> None:
        """从作者会话预览，按分组选择是否执行实际确认命令。"""
        preview = project_command(
            self.store, "author", f"review {self.finding} 1 {stance} {reason}"
        )
        line = preview.splitlines()[-1]
        self.assertTrue(line.startswith("/project review-save "))
        if save:
            project_command(self.store, "author", line.removeprefix("/project "))

    async def ask(self, model: ScriptedModel, question: str, index: int = 0) -> None:
        """同一读者会话按明确选篇走运行时、执行图和进程内工具。"""
        await self.case.ask(
            model, question, thread="reader", paper_ids=[self.case.ids[index]]
        )

    def receipt(self, model: ScriptedModel, tool: str) -> ToolMessage:
        """只检查下一次实际进入模型的最后一份指定工具回执。"""
        return [
            msg
            for msg in model.requests[-1]
            if isinstance(msg, ToolMessage) and msg.name == tool
        ][-1]

    async def exercise(self, *, linked: bool, save: bool) -> None:
        """检验只改变复核意见时，显式登记的依赖能否阻止旧判断经两路回流。

        Parameters
        ----------
        linked
            是否由用户显式登记该决策依赖首版发现。
        save
            是否确认新版人工意见。只预览时不应影响原决策。
        """
        if linked:
            project_command(
                self.store, "author", f"link {self.key} 1 支持 {self.finding} 1 {_LINK}"
            )
        prompt = prepare_question(
            self.store, "reader", f"{self.key} 如何安排{_SEARCH}？"
        )
        old = ScriptedModel(
            action("update_research_notes", confirmed=[_DERIVED]),
            action("manage_context", action="inspect"),
            AIMessage(content=_ANSWER),
        )
        await self.ask(old, prompt)
        self.assertEqual(len(old.requests), 3)
        self.assertIn(prompt, [message.content for message in old.requests[0]])
        self.assertIn(_DECISION, prompt)
        inspection = json.loads(self.receipt(old, "manage_context").content)
        (note,) = [
            item
            for item in inspection["items"]
            if item["tool"] == "update_research_notes"
        ]
        self.assertIn(_DERIVED, note["preview"])
        original = self.store.history(self.pid, self.finding)
        decision = self.store.history(self.pid, self.key)
        self.store = ProjectStore(self.store.path)
        self.review("证据不足", _LATER, save=save)
        self.store = ProjectStore(self.store.path)
        latest = self.store.latest_review(self.pid, self.finding)
        assert latest is not None
        self.assertEqual(latest["reason"], _LATER if save else _INITIAL)
        self.assertEqual(self.store.history(self.pid, self.finding), original)
        self.assertEqual(self.store.history(self.pid, self.key), decision)
        self.assertEqual(
            self.store.snapshot(self.pid, self.finding, thread_id="author"),
            self.snapshot,
        )
        blocked = linked and save
        pending = project_command(self.store, "reader", "pending")
        self.assertEqual(self.key in pending, blocked)
        if blocked:
            self.assertIn(
                "复核意见已更新",
                project_command(self.store, "reader", f"basis {self.key}"),
            )
            with self.assertRaises(ValueError):
                prepare_question(self.store, "reader", f"{self.key} 后续安排？")
        model = ScriptedModel(
            action("recall_conversation", query=_SEARCH),
            AIMessage(content="已核对问答"),
        )
        await self.ask(model, "请核对上次讨论")
        self.assertEqual(len(model.requests), 2)
        self.assertEqual(_ANSWER in str(model.requests[0]), not blocked)
        turns = json.loads(self.receipt(model, "recall_conversation").content)["turns"]
        self.assertEqual(
            [turn["answer"] for turn in turns], [] if blocked else [_ANSWER]
        )
        self.assertIn(_ANSWER, str(SessionStore(self.data).history("reader")))

        archive = ScriptedModel(
            AIMessage(content="已切换"),
            action("manage_context", action="recall", target_ids=[note["id"]]),
            AIMessage(content="已核对工具回执"),
        )
        await self.ask(archive, "切换材料", index=1)
        await self.ask(archive, "取回原来的工具回执")
        self.assertEqual(len(archive.requests), 3)
        self.assertNotIn(_DERIVED, str(archive.requests[:2]))
        receipt = self.receipt(archive, "manage_context")
        result = json.loads(receipt.content)
        if blocked:
            self.assertIn("原始上下文包含已变更或无法核验", str(result["error"]))
            for marker in (_DECISION, _ANSWER, _DERIVED):
                self.assertNotIn(marker, str(model.requests + archive.requests))
        else:
            self.assertIn(_DERIVED, result["text"])
            self.assertTrue(receipt.response_metadata["note_sources"])
        for marker in (_SOURCE, _INITIAL, _LATER, _LINK):
            self.assertNotIn(
                marker, str(old.requests + model.requests + archive.requests)
            )

    async def test_changed_review_blocks_registered_decision(self) -> None:
        """登记依赖后，只改复核也会阻断旧问答和已归档的工具原文。"""
        await self.exercise(linked=True, save=True)

    async def test_preview_alone_keeps_visible(self) -> None:
        """相同依赖下仅预览第二次复核，旧问答和工具原文仍可回读。"""
        await self.exercise(linked=True, save=False)

    async def test_unlinked_decision_keeps_visible(self) -> None:
        """未登记依赖的独立决策不会因同项目中另一条复核而失效。"""
        await self.exercise(linked=False, save=True)
