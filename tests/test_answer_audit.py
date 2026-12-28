"""终端审查只读取当前回答和校验快照。"""

import argparse
import io
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

from langchain_core.messages import AIMessage

from papertrail.answer_audit import render_audit
from papertrail.responses import Response, render_response
from papertrail.sessions import SessionStore
from papertrail.terminal import chat_loop
from tests import test_harness as harness
from tests.test_project_capture import _answer_state


class AuditTests(unittest.TestCase):
    """用真实结构化交付和篡改样本检查显示边界。"""

    def test_delivered(self) -> None:
        """事实、带依据假设和无依据假设分别显示。"""
        state = _answer_state()
        before = deepcopy(state)
        report = render_audit(state)
        self.assertIn("F1 · 摘录匹配", report)
        self.assertIn("H1 · 已列依据", report)
        self.assertIn("H2 · 未列依据", report)
        self.assertIn("两个百分点", render_audit(state, "f1"))
        self.assertIn("失败条件", render_audit(state, "H1"))
        self.assertEqual(state, before)
        with self.assertRaises(ValueError):
            render_audit(state, "f9")

    def test_image_and_bad_reference(self) -> None:
        """页图不能算文本匹配，丢失或错配的编号不得冒充原文。"""
        state = _answer_state()
        ref = state["result"]["references"][0]
        ref["text"] = "另一个片段"
        self.assertIn("F1 · 待核对", render_audit(state))
        ref["evidence_level"] = "page_image"
        self.assertIn("图像仅定位", render_audit(state, "F1"))
        ref["chunk_id"] = "other"
        self.assertIn("未确认出处", render_audit(state, "F1"))

    def test_discussion(self) -> None:
        """自由正文不计入事实覆盖，空会话不伪造结果。"""
        result = render_response(Response(message="建议先做对照。"), {}, None)
        report = render_audit({"result": result})
        self.assertIn("结构化事实 0 条", report)
        self.assertIn("M1 · 自由正文", report)
        self.assertNotIn("L1 ·", report)
        self.assertIn("暂无", render_audit({}))


class AuditGraphTests(unittest.IsolatedAsyncioTestCase):
    """通过临时库和模型脚本验证暂停、恢复与终端入口。"""

    async def asyncSetUp(self) -> None:
        """创建隔离的会话与两篇合成文献。"""
        self.fixture = harness.HarnessTests()
        await self.fixture.asyncSetUp()
        self.addAsyncCleanup(self.fixture.asyncTearDown)

    async def test_pause_resume_and_terminal(self) -> None:
        """退回的草稿不算已交付，修正后终端能按编号回查。"""
        fixture = self.fixture
        fixture.settings = replace(fixture.settings, max_model_rounds=1)
        await fixture.ask(harness.ScriptedModel(fixture.fact_reply()))
        store = SessionStore(fixture.settings.data_dir)
        paused = render_audit(store.get("research"))
        self.assertIn("未交付", paused)
        self.assertIn("E1 · 校验反馈", paused)
        store.adjust_budget("research", "models", 5)
        read = harness.action("read_paper", paper_id=fixture.ids[0])
        await fixture.ask(harness.ScriptedModel(read, fixture.fact_reply()), None)
        args = argparse.Namespace(
            thread="research", online=False, online_only=False, folder=None
        )
        output = io.StringIO()
        with (
            patch("builtins.input", side_effect=["/audit", "/audit F1", "/exit"]),
            patch("papertrail.runtime.run_question") as run,
            redirect_stdout(output),
        ):
            await chat_loop(fixture.settings, args)
        run.assert_not_called()
        self.assertIn("F1 · 摘录匹配", output.getvalue())
        self.assertIn(fixture.passages[0]["chunk_id"], output.getvalue())

    async def test_plain_message(self) -> None:
        """普通文字交付后只列正文，不生成引文通过率。"""
        await self.fixture.ask(harness.ScriptedModel(AIMessage(content="讨论方向")))
        state = SessionStore(self.fixture.settings.data_dir).get("research")
        self.assertIn("讨论方向", render_audit(state))
