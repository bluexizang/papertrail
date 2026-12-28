"""离线验证无出处结果的终端提示与会话留存边界。"""

from __future__ import annotations

import io
import unittest
from typing import Any
from unittest.mock import patch

from langchain_core.messages import AIMessage
from rich.console import Console

from papertrail.answer_audit import render_audit
from papertrail.discussion_attribution import unbound_split_note
from papertrail.responses import Response, render_response
from papertrail.sessions import SessionStore
from papertrail.terminal import ResearchTerminal
from tests import test_harness as harness
from tests.test_answer_consistency import _reply

_F1 = "Nova 在测试集上的 F1 为 0.947。"
_ACC = "Nova 在测试集上的准确率为 0.947。"
_NOTICES = (
    _F1,
    _ACC,
    _F1 + "[1]",
    "论文报告：Nova 在验证集上的准确率为 94.7% [12]。",
    "Nova reached 0.947 accuracy on the test split.",
    "The paper reports that Nova achieved 94.7% macro-F1 on the test set [2].",
)
_QUIET = (
    "计划让" + _F1,
    "以下是假想实验。" + _F1,
    "Nova 在测试集上的准确率为 94.7% 吗？",
    "如果准确率达到 94.7%，我们就复现。",
    "准确率计算公式是 85/100=85%。",
    "我认为测试集结果很有启发性。",
    "我已完成 80%。",
    "Nova 的准确率为 94.7%。",
    "Nova 在测试集上的准确率为 94.7。",
    "预计先训练 100 轮。",
    _F1 + "后续应再核查。",
    _F1 + "[1][2]",
    _F1 + "[1,2]",
    _F1 + "[p]",
    "It achieved 94.7% accuracy on the test set.",
    "We plan to reach 95% accuracy on the test set.",
    "Did Nova reach 95% accuracy on the test set?",
    "I think Nova reached 95% accuracy on the test set.",
    "F1 = 2PR/(P+R), P=0.8, R=0.9.",
)


def _display(result: dict[str, Any]) -> str:
    """捕获真实终端面板，避免对模型正文做后处理。"""
    stream = io.StringIO()
    ResearchTerminal(Console(file=stream, width=140)).answer(result)
    return stream.getvalue()


class FreeClaimTests(unittest.TestCase):
    """仅单句、明确对象与划分的分值陈述触发主动提醒。"""

    def test_single_claim(self) -> None:
        """数字脚注不产生引用，首字符位置按原始文本计算。"""
        for text in _NOTICES:
            with self.subTest(text=text):
                result = render_response(Response(message="  " + text), {}, None)
                audit = render_audit({"result": result}, "M1")
                self.assertIn("正文字符 3 起", audit)
                self.assertIn("无法核实划分归属", audit)
                self.assertEqual(result["references"], [])
                self.assertEqual(_display(result).count("/audit M1"), 1)

    def test_not_single_result(self) -> None:
        """问题、观点、计划、公式、条件及多句不弹出主动提示。"""
        for text in _QUIET:
            with self.subTest(text=text):
                result = render_response(Response(message=text), {}, None)
                self.assertIsNone(unbound_split_note(text))
                self.assertNotIn("/audit M1", _display(result))
                self.assertEqual(result["markdown"], text)

    def test_other_fields(self) -> None:
        """正式引用、另有语境的讨论和未交付状态不触发独立正文提示。"""
        cited = _reply(_F1, _F1, _F1)
        self.assertEqual(cited["status"], "cited")
        self.assertEqual(len(cited["references"]), 1)
        discussion = render_response(
            Response(message=_F1, limitations=["仅为示例。"]), {}, None
        )
        analysis = render_response(
            Response.model_validate({"analyses": [{"text": _F1, "basis": ["p"]}]}),
            {"p": {"paper_id": "P1", "text": _F1}},
            ["P1"],
        )
        for result in (
            cited,
            discussion,
            analysis,
            {"kind": "paused", "status": "discussion", "message": _F1, "markdown": _F1},
        ):
            self.assertNotIn("/audit M1", _display(result))


class FreeClaimGraphTests(unittest.IsolatedAsyncioTestCase):
    """分别经直接回复和 respond 工具提交相同内容并重读本地会话。"""

    async def test_unchanged_delivery(self) -> None:
        """终端提醒独立于正文，历史、状态和引用列表不变。"""
        offline = patch("socket.socket.connect", side_effect=AssertionError("禁止联网"))
        offline.start()
        self.addCleanup(offline.stop)
        fixture = harness.HarnessTests()
        await fixture.asyncSetUp()
        self.addAsyncCleanup(fixture.asyncTearDown)
        store = SessionStore(fixture.settings.data_dir)
        for index, text in enumerate((_F1, _ACC, _F1 + "[1]", _QUIET[4], _QUIET[9])):
            responses = (
                AIMessage(content=text),
                harness.action("respond", message=text),
            )
            for route, reply in enumerate(responses):
                with self.subTest(text=text, route=route):
                    thread = f"notice-{index}-{route}"
                    out = await fixture.ask(harness.ScriptedModel(reply), thread=thread)
                    visible = _display(out["result"])
                    self.assertEqual("/audit M1" in visible, text in _NOTICES)
                    saved = store.get(thread)
                    result = saved["result"]
                    self.assertEqual(result["status"], "discussion")
                    self.assertTrue(result["valid"])
                    self.assertEqual(result["message"], text)
                    self.assertEqual(result["markdown"], text)
                    self.assertFalse(result["claims"] or result["references"])
                    if text in _NOTICES:
                        self.assertIn("未绑定出处", render_audit(saved, "M1"))
                    rows = store.history(thread)
                    self.assertEqual(rows[-1]["answer"], text)
                    stream = io.StringIO()
                    ResearchTerminal(Console(file=stream, width=140)).history(rows)
                    self.assertNotIn("/audit M1", stream.getvalue())
