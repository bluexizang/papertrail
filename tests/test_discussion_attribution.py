"""对照同一 F1 陈述在独立分析、无绑定正文和研究假设中的不同含义。"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

from papertrail.answer_audit import render_audit
from papertrail.responses import Response, render_response
from scripts.check_qasper_evidence import SOURCE, paragraphs
from tests.test_f1_assignment import _BAD, _CASES, _GOOD, _SOURCE, _deliver

_Row = dict[str, Any]


def _analysis(text: str, *basis: str) -> _Row:
    """创建显式列出来源的推断。"""
    return {"analyses": [{"text": text, "basis": list(basis) or ["p"]}]}


def _hypothesis(text: str) -> _Row:
    """故意在假设与判据中使用同样的数值。"""
    return {
        "hypotheses": [
            {
                "idea": text,
                "basis": ["p"],
                "experiment": "重跑一次测试。",
                "failure_condition": text,
            }
        ]
    }


def _public() -> tuple[str, str, str]:
    """只回放此前已见的开发片段。"""
    paragraph = paragraphs(json.loads(SOURCE.read_text(encoding="utf8"))["1907.03187"])[
        "p9.0"
    ]
    return (
        paragraph[paragraph.index("Our best model") : paragraph.index(" Also note")],
        "最佳模型在测试集上的 F1 为 0.8254。",
        "最佳模型在测试集上的 F1 为 0.8099。",
    )


def _drafts(bad: str, good: str) -> dict[str, _Row]:
    """让同一错误值分别出现在两个复述、一个无绑定正文和两个保留场景。"""
    return {
        "plain": _analysis(bad),
        "reported": _analysis("原文报告：" + bad),
        "correct": _analysis(good),
        "message": {"message": bad},
        "hypothesis": _hypothesis(bad),
        "correction": _analysis("前面误写为“" + bad + "”应更正为“" + good + "”"),
    }


_BOUNDARIES = {
    "interpretation": _analysis("可能与训练集污染有关，因为" + _BAD),
    "hypothetical": _analysis("如果" + _BAD + "那么需要重跑。"),
    "plan": _analysis("计划达到如下目标：" + _BAD),
    "question": _analysis(_BAD[:-1] + "吗？"),
    "negation": _analysis("原文并未报告：" + _BAD),
    "quotation": _analysis("“" + _BAD + "”"),
    "other_setup": _analysis("使用增强后，" + _BAD),
    "other_model": _analysis(_BAD.replace("Nova", "OtherNet")),
    "other_metric": _analysis(_BAD.replace("F1", "Macro-F1")),
    "points": _analysis(_BAD.replace("0.947", "0.947 个百分点")),
    "percent": _analysis(_BAD.replace("0.947", "0.947%")),
    "unitless": _analysis(_BAD.replace("0.947", "94.7")),
    "rounded": _analysis(_BAD.replace("0.947", "0.95")),
    "percent_correct": _analysis(_GOOD.replace("0.832", "83.2%")),
    "another_analysis": {
        "analyses": [
            {"text": "下面是假想场景。", "basis": ["p"]},
            *_analysis(_BAD)["analyses"],
        ]
    },
    "context": {"message": "以下是假想实验。", **_analysis(_BAD)},
    "limitation": {"limitations": ["仅用于举例。"], **_analysis(_BAD)},
    "other_field": {**_hypothesis(_GOOD), **_analysis(_BAD)},
}


class DiscussionAttributionTests(unittest.IsolatedAsyncioTestCase):
    """从真实节点持久状态检查交付、退回原因与审计视图。"""

    async def asyncSetUp(self) -> None:
        network = patch("socket.socket.connect", side_effect=AssertionError("禁止联网"))
        network.start()
        self.addCleanup(network.stop)
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    async def check_case(self, prefix: str, source: str, bad: str, good: str) -> None:
        """在相同来源下对照字段角色和陈述语气。"""
        for name, draft in _drafts(bad, good).items():
            with self.subTest(prefix=prefix, name=name):
                saved = await _deliver(self.root, prefix + name, source, draft)
                result = saved["result"]
                if name in {"plain", "reported"}:
                    self.assertFalse(result.get("markdown"))
                    check = saved["verification"]
                    self.assertEqual(check["status"], "needs_revision")
                    error = check["validation_errors"][0]
                    self.assertEqual(error["reason"], "analysis_f1_split_conflict")
                    self.assertEqual(error["path"], "analyses[0].text")
                    self.assertEqual(error["chunk_id"], "p")
                    self.assertIn("F1", error["message"])
                    self.assertIn(error["message"], render_audit(saved, "E1"))
                    self.assertIn("划分", render_audit(saved, "A1"))
                else:
                    self.assertEqual(result["status"], "discussion")
                    self.assertTrue(result["markdown"])
                    if name == "message":
                        for selection in ("", "M1"):
                            audit = render_audit(saved, selection)
                            self.assertIn("未绑定出处", audit)
                            self.assertIn("无法核实划分", audit)
                            self.assertNotIn("归给了", audit)
                            self.assertNotIn(source, audit)

    async def test_synthetic(self) -> None:
        for index, case in enumerate(_CASES):
            await self.check_case(f"group{index}", *case)

    @unittest.skipUnless(SOURCE.is_file(), "本机没有 QASPER 开发集")
    async def test_seen(self) -> None:
        await self.check_case("seen", *_public())

    async def test_contexts(self) -> None:
        for name, draft in _BOUNDARIES.items():
            with self.subTest(name=name):
                saved = await _deliver(self.root, name, _SOURCE, draft)
                self.assertEqual(saved["result"]["status"], "discussion")
                self.assertTrue(saved["result"]["markdown"])

    def test_source_limits(self) -> None:
        """核验未知、越界与未授权证据时，不泄露原文值。"""
        passage = {"chunk_id": "p", "paper_id": "P1", "text": _SOURCE}
        draft = Response.model_validate(_analysis(_BAD))
        for extra in (
            {"source_url": "https://example.invalid/"},
            {"evidence_level": "abstract"},
            {"evidence_level": "page_image"},
            {"truncated": True},
            {"text": _SOURCE + "结果待核对。"},
        ):
            result = render_response(draft, {"p": {**passage, **extra}}, ["P1"])
            self.assertEqual(result["status"], "discussion")
        multi = Response.model_validate(_analysis(_BAD, "p", "q"))
        evidence = {"p": passage, "q": {**passage, "chunk_id": "q", "text": _BAD}}
        self.assertEqual(
            render_response(multi, evidence, ["P1"])["status"], "discussion"
        )
        for data, reason in (({}, "unknown_evidence"), (evidence, "outside_scope")):
            result = render_response(draft, data, ["P2"])
            self.assertEqual(result["validation_errors"][0]["reason"], reason)
            self.assertNotIn("0.832", str(result))

    def test_unbound_note_does_not_infer_truth(self) -> None:
        """无出处的同一句话在相反内容的工作集上产生相同的复核提示。"""
        draft = Response(message="  " + _GOOD)
        reports = []
        for source in (_SOURCE, _BAD):
            passage = {"chunk_id": "p", "paper_id": "P1", "text": source}
            result = render_response(draft, {"p": passage}, ["P1"])
            self.assertEqual(result["status"], "discussion")
            reports.append(render_audit({"result": result}, "M1"))
        self.assertIn("正文字符 3 起", reports[0])
        self.assertIn("无法核实划分归属", reports[0])
        self.assertEqual(reports[0], reports[1])
