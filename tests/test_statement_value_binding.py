"""用真实 verify 节点核验单条完整本地引文中的数值归属。"""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, ToolMessage

from papertrail.citations import AnswerDraft, validate_answer
from papertrail.fact_conflicts import detect_fact_conflict
from papertrail.library import PaperLibrary
from papertrail.statement_review import statement_warnings
from scripts.check_interview_claims import Example, _probe
from tests import test_harness as harness

_EPOCHS = "Nova trained for 12 epochs. Luna trained for 21 epochs."
_VALIDATION = "Nova reached 91% accuracy on the validation set."
_SPLITS = _VALIDATION + " Nova reached 87% accuracy on the test set."
_MODELS = "模型甲在测试集上的准确率为91.25%。模型乙在测试集上的准确率为88.5%。"
_RATIOS = "Atlas achieved 0.905 accuracy. Sirius achieved 0.825 accuracy."
_UNSUPPORTED = "Nova 在测试集上的准确率为 91%。"

# 每组只替换答案中的数字，原始证据及授权完全一致。
_PAIRS = (
    (_EPOCHS, "Nova 训练了 21 轮。", "Nova 训练了 12 轮。", "training_epochs_conflict"),
    (
        _EPOCHS,
        "Luna trained for 12 epochs.",
        "Luna trained for 21 epochs.",
        "training_epochs_conflict",
    ),
    (
        "模型甲训练了12轮，模型乙训练了21轮。",
        "模型甲训练了21轮。",
        "模型甲训练了12轮。",
        "training_epochs_conflict",
    ),
    (
        _SPLITS,
        _UNSUPPORTED,
        "Nova 在测试集上的准确率为 87%。",
        "accuracy_split_conflict",
    ),
    (
        _SPLITS,
        "Nova 在验证集上准确率 87.0％。",
        "Nova 在验证集上准确率 91%。",
        "accuracy_split_conflict",
    ),
    (
        _MODELS,
        "模型乙在测试集准确率为 91.25%。",
        "模型乙在测试集准确率为 88.50%。",
        "accuracy_model_conflict",
    ),
    (
        _RATIOS,
        "Atlas 的准确率是82.5%。",
        "Atlas 的准确率是90.5%。",
        "accuracy_model_conflict",
    ),
)


class ValueBindingTests(unittest.IsolatedAsyncioTestCase):
    """每例独立会话，检查待修改回执和实际落库正文。"""

    async def verify(
        self, key: str, quote: str, claim: str, reason: str | None
    ) -> None:
        """运行工具预检、草稿暂存、节点校验和 SQLite 回读。"""
        case = Example(
            key,
            "合成",
            "对象与数值",
            claim=claim,
            quote=quote,
            passage=quote,
            supported=reason is None and key != "missing",
        )
        with (
            tempfile.TemporaryDirectory() as temp,
            patch("socket.socket.connect", side_effect=AssertionError("禁止外联")),
        ):
            result = await _probe(Path(temp), case)
        self.assertTrue(result["captured"])
        self.assertTrue(result["layers"]["prepare"])
        self.assertTrue(result["layers"]["staged"])
        self.assertEqual(result["reason"], reason)
        self.assertEqual(result["layers"]["verify"], reason is None)
        self.assertEqual(result["delivered"], reason is None)
        self.assertEqual(
            result["status"], "cited" if reason is None else "needs_revision"
        )

    async def test_paired_verify(self) -> None:
        """错误归属退回，正确对照仍交付。"""
        for i, (quote, bad, good, reason) in enumerate(_PAIRS):
            with self.subTest(index=i, claim=bad):
                await self.verify(f"swap_{i}", quote, bad, reason)
            with self.subTest(index=i, claim=good):
                await self.verify(f"control_{i}", quote, good, None)

    async def test_missing_split_is_not_exclusion(self) -> None:
        """只给验证集分数时，提醒补证，不能推出测试集分数不同。"""
        await self.verify("missing", _VALIDATION, _UNSUPPORTED, None)
        warnings = statement_warnings(_UNSUPPORTED, [_VALIDATION])
        self.assertIn("测试集", warnings[0])
        self.assertIn("验证集", warnings[0])
        self.assertIn("补充", warnings[0])

    async def test_graph_corrects_swapped_split(self) -> None:
        """全文入库，首稿被拒，脚本模型收到错误并只订正正文。"""
        offline = patch("socket.socket.connect", side_effect=AssertionError("禁止外联"))
        offline.start()
        self.addCleanup(offline.stop)
        case = harness.HarnessTests()
        await case.asyncSetUp()
        self.addCleanup(case.temporary.cleanup)
        path = case.root / "scores.txt"
        path.write_text(_SPLITS, encoding="utf-8")
        with closing(PaperLibrary(case.settings)) as library:
            key = library.ingest(path, keyword_only=True)["paper_id"]
            chunk = library.read_paper(key)["matches"][0]["chunk_id"]

        def respond(text: str) -> AIMessage:
            return harness.action(
                "respond",
                facts=[
                    {"text": text, "citations": [{"chunk_id": chunk, "quote": _SPLITS}]}
                ],
            )

        correct = "Nova 在测试集上的准确率为 87%。"
        model = harness.ScriptedModel(
            harness.action("read_paper", paper_id=key),
            respond(_UNSUPPORTED),
            respond(correct),
        )
        output = await case.ask(model, "测试集准确率是多少？", paper_ids=[key])
        feedback = next(
            m
            for m in model.requests[2]
            if isinstance(m, ToolMessage) and m.name == "respond"
        )
        error = json.loads(feedback.content)["validation_errors"][0]
        self.assertEqual(error["reason"], "accuracy_split_conflict")
        for part in ("验证集", "测试集", "91%", "87%"):
            self.assertIn(part, error["message"])
        self.assertEqual(output["result"]["status"], "cited")
        self.assertIn(correct, output["result"]["markdown"])
        self.assertNotIn(_UNSUPPORTED, output["result"]["markdown"])
        self.assertEqual([name for name, _ in case.client.calls], ["read_paper"])

    def test_abstain(self) -> None:
        """不从模糊对象、同分、缺失条件、近似值或多种可能结果判定偷换。"""
        same = "Nova reached 91% accuracy. Luna reached 91.0% accuracy."
        for statement, passage in (
            ("Nova 训练了17轮。", _EPOCHS),
            ("Juno 训练了21轮。", _EPOCHS),
            ("Nova 在测试子集训练了21轮。", _EPOCHS),
            (
                "Nova 训练了21轮。",
                "Nova trained for 12 epochs. Nova trained for 21 epochs.",
            ),
            ("Nova 训练了21轮。", _EPOCHS + " Nova trained for 21 epochs."),
            (
                "Nova 训练了21轮。",
                "Nova trained for 12 epochs. It trained for 21 epochs.",
            ),
            ("Nova 的准确率为91%。", same),
            ("Nova 的准确率为91%。", _SPLITS),
            ("Nova 在训练集上的准确率为91%。", _SPLITS),
            ("Nova 在测试集上的准确率约为91%。", _SPLITS),
            ("Nova 在测试集上的准确率为90%。", _SPLITS),
            ("Nova 在测试集上的召回率为91%。", _SPLITS),
            (_UNSUPPORTED, _SPLITS + " Nova reached 91% accuracy on the test set."),
            (_UNSUPPORTED, _SPLITS.replace("87%", "91.0%")),
            (_UNSUPPORTED, _SPLITS.replace("87%", "90.97%")),
            (
                "Nova 在测试集上准确率为 91.4%。",
                _SPLITS.replace("91%", "91.4%").replace("87%", "91%"),
            ),
            (_UNSUPPORTED, _SPLITS.replace("87%", "at least 87%")),
            (_UNSUPPORTED, _SPLITS.replace("Nova reached 87", "Luna reached 87")),
            (_UNSUPPORTED, _SPLITS.replace("validation", "test")),
            ("Atlas accuracy was 82.5 percentage points.", _RATIOS),
            ("Atlas 的准确率是 82.5。", _RATIOS),
            ("Atlas 的准确率是 0.825%。", _RATIOS),
            ("Atlas 的准确率是 82.5%。", _RATIOS.replace("0.905", "0.825")),
        ):
            with self.subTest(statement=statement, passage=passage):
                self.assertIsNone(
                    detect_fact_conflict(statement, [passage], passage=passage)
                )

    def test_only_one_whole_local_text(self) -> None:
        """直接用实际引用入口检查部分摘录、多引文、网页和图片的边界。"""
        citation = {"chunk_id": "P1:1", "quote": _SPLITS}
        for extra, count in (
            ({"text": _SPLITS + " Another run reported different results."}, 1),
            ({}, 2),
            ({"source_url": "https://example.invalid/"}, 1),
            ({"evidence_level": "page_image"}, 1),
            ({"evidence_level": "abstract"}, 1),
        ):
            passage = {
                "chunk_id": "P1:1",
                "paper_id": "P1",
                "title": "Demo",
                "text": _SPLITS,
                "page": 1,
                **extra,
            }
            draft = AnswerDraft(
                claims=[{"text": _UNSUPPORTED, "citations": [citation] * count}]
            )
            with self.subTest(extra=extra, count=count):
                result = validate_answer(draft, {"P1:1": passage}, ["P1"])
                self.assertEqual(result["validation_errors"], [])
