"""F1 划分错配的完整引文、正文与真实交付路径回放。"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, messages_to_dict
from langgraph.runtime import Runtime

from papertrail.config import Settings
from papertrail.graph import ResearchContext, verify_node
from papertrail.sessions import SessionStore
from papertrail.tools import ToolExecutor, internal_tools
from papertrail.tracing import RunTrace
from scripts.check_interview_claims import Offline
from scripts.check_qasper_evidence import SOURCE, paragraphs
from tests.test_answer_consistency import _reply

_SOURCE = "Nova 在验证集上的 F1 为 0.947。Nova 在测试集上的 F1 为 0.832。"
_BAD = "Nova 在测试集上的 F1 为 0.947。"
_GOOD = "Nova 在测试集上的 F1 为 0.832。"
_EN = (
    "Lyra obtained a 3-fold mean F1-score of 0.786 on the validation split "
    "and a test split F1 of 0.712 - a decrease of 0.074 in F1."
)
_CASES = (
    (_SOURCE, _BAD, _GOOD),
    (_EN, "Lyra 在测试集的 F₁ 为 78.6%。", "Lyra 在测试集的 F1 得分为 71.2%。"),
    (
        "Delta 在训练集和验证集上的宏平均 F1 分数分别为 83% 和 77%。",
        "Delta 在训练集的 Macro-F1 为 0.77。",
        "Delta 在训练集的 macro F1 为 83%。",
    ),
    (
        "Atlas achieved 0.62 and 0.74 micro-F1 on the test and validation sets, "
        "respectively.",
        "Atlas achieved 74% micro F1 on the test set.",
        "Atlas 在测试集上的微平均 F1 为 62%。",
    ),
)
_UNCLEAR = (
    (_SOURCE.split("。")[0] + "。", _BAD),
    (_SOURCE.replace("测试集", "验证集"), _BAD),
    (_SOURCE.replace("0.832", "0.947"), _BAD),
    (_SOURCE.replace("0.832", "0.9469"), _BAD),
    (_SOURCE.replace("0.832", "83"), _BAD),
    (_SOURCE.replace("0.832", "1.3"), _BAD),
    (_SOURCE.replace("验证集上的 F1", "验证集上的 Macro-F1"), _BAD),
    (_SOURCE.replace("测试集上的 F1", "测试集上的准确率"), _BAD),
    (_SOURCE.replace("Nova 在验证", "Delta 在验证"), _BAD),
    (_SOURCE, _BAD.replace("F1", "weighted F1")),
    (_SOURCE, _BAD.replace("F1", "准确率")),
    (_SOURCE, "如果" + _BAD),
    (_SOURCE, _BAD.replace("0.947", "0.94")),
    (_SOURCE + "结果未经确认。", _BAD),
    (_EN.replace("0.074", "0.071"), _CASES[1][1]),
    (_EN.replace("decrease", "increase"), _CASES[1][1]),
    (_EN, "Lyra 在验证集的 F1 为 0.712。"),
    (_EN.replace("test split", "test split macro"), _CASES[1][1]),
    (_CASES[2][0].replace("分别", ""), _CASES[2][1]),
    (_CASES[3][0].replace(", respectively", ""), _CASES[3][1]),
)


async def _deliver(
    root: Path, thread: str, text: str, draft: dict[str, Any]
) -> dict[str, Any]:
    """通过真实提交和核验节点，从临时会话库读取交付结果。"""
    settings = Settings(data_dir=root)
    store = SessionStore(root)
    question = "核对实验结果"
    trace = RunTrace(root, settings, thread, {"question": question})
    store.acquire(thread, trace.data["run_id"])
    executor = ToolExecutor(settings, Offline(), internal_tools(), store, thread)
    context = ResearchContext(settings, None, executor, [], store, thread, trace)
    call = {"id": "submit", "name": "respond", "args": draft}
    state: dict[str, Any] = {
        "messages": messages_to_dict(
            [HumanMessage(content=question), AIMessage(content="", tool_calls=[call])]
        ),
        "scope": {"paper_ids": ["P1"]},
        "scope_id": "local",
        "turn_id": thread,
        "question": question,
        "evidence": {},
        "status": "running",
    }
    passage = {
        "paper_id": "P1",
        "chunk_id": "p",
        "text": text,
        "title": "Results",
        "location": "第 1 行",
        "page": None,
    }
    executor.accept_evidence({"passage": passage}, state)
    receipt, _ = await executor.execute("respond", draft, state)
    if receipt["status"] != "pending_verification":
        raise AssertionError(receipt)
    state["answer_draft"]["tool_call_id"] = "submit"
    await verify_node(state, Runtime(context=context))
    return store.get(thread)


class F1AssignmentTests(unittest.IsolatedAsyncioTestCase):
    """按每次候选答复计数，区分讨论和附引文的事实。"""

    async def check_delivery(self, source: str, bad: str, good: str) -> None:
        """分别检查错事实、正确事实、自由讨论和正文与事实冲突。"""

        def facts(value: str) -> dict[str, Any]:
            return {
                "facts": [
                    {"text": value, "citations": [{"chunk_id": "p", "quote": source}]}
                ]
            }

        with (
            TemporaryDirectory() as root,
            patch("socket.socket.connect", side_effect=AssertionError("禁止联网")),
        ):
            for name, draft, expected in (
                ("wrong", facts(bad), "f1_split_conflict"),
                ("correct", facts(good), "cited"),
                ("free", {"message": bad}, "discussion"),
                ("mixed", {"message": bad, **facts(good)}, "message_fact_conflict"),
            ):
                with self.subTest(name=name, bad=bad):
                    saved = await _deliver(Path(root), name, source, draft)
                    result = saved["result"]
                    if expected in {"cited", "discussion"}:
                        self.assertTrue(result["markdown"])
                        self.assertEqual(result["status"], expected)
                    else:
                        self.assertFalse(result.get("markdown"))
                        feedback = saved["verification"]
                        self.assertEqual(
                            feedback["validation_details"][0]["accepted"],
                            name == "mixed",
                        )
                        self.assertEqual(
                            feedback["validation_errors"][0]["reason"], expected
                        )

    async def test_synthetic(self) -> None:
        for case in _CASES:
            await self.check_delivery(*case)

    @unittest.skipUnless(SOURCE.is_file(), "本机没有 QASPER 开发集")
    async def test_seen_dev(self) -> None:
        source = paragraphs(
            json.loads(SOURCE.read_text(encoding="utf8"))["1907.03187"]
        )["p9.0"]
        sentence = source[source.index("Our best model") : source.index(" Also note")]
        await self.check_delivery(
            sentence,
            "最佳模型在测试集上的 F1 为 0.8254。",
            "最佳模型在测试集上的 F1 为 0.8099。",
        )

    async def test_abstain(self) -> None:
        """仅验证未被强制退回，不把通过核验等同于语义正确。"""
        with (
            TemporaryDirectory() as root,
            patch("socket.socket.connect", side_effect=AssertionError("禁止联网")),
        ):
            for index, (source, claim) in enumerate(_UNCLEAR):
                with self.subTest(source=source, claim=claim):
                    fact = {
                        "text": claim,
                        "citations": [{"chunk_id": "p", "quote": source}],
                    }
                    saved = await _deliver(
                        Path(root), f"unclear{index}", source, {"facts": [fact]}
                    )
                    self.assertEqual(saved["result"]["status"], "cited")
                    self.assertTrue(saved["result"]["markdown"])

    def test_scope_and_metric(self) -> None:
        for source, metric in (
            (_SOURCE, "准确率"),
            (_SOURCE.replace("F1", "准确率"), "F1"),
        ):
            self.assertTrue(
                _reply(source, _GOOD.replace("F1", metric), _BAD.replace("F1", metric))[
                    "valid"
                ]
            )
        for options in ({"copies": 2}, {"section": "假设"}):
            self.assertTrue(_reply(_SOURCE, _BAD, **options)["valid"])
        for alternative in ("准确率", "宏平均 F1", "微平均 F1", "F2"):
            self.assertTrue(
                _reply(_SOURCE, _GOOD, _BAD.replace("F1", alternative))["valid"]
            )
