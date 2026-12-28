"""逐字出处、并列归属与回答内部矛盾的合成回放。"""

from __future__ import annotations

import unittest
from typing import Any

from papertrail.answer_audit import render_audit
from papertrail.responses import Response, render_response
from papertrail.statement_review import statement_warnings

_SPLITS = "Orion 在验证集和测试集上的准确率分别为 93% 和 86%。"
_RESULT = "Orion 在测试集上的准确率为 86%。"
_SWAP = "Orion 在测试集上的准确率为 93%。"
_ABLATION = "Orion 启用门控时准确率为 93%，移除门控后准确率为 86%。"
_PAIRS = (
    (_SPLITS, _RESULT, "accuracy_split_conflict"),
    (
        "Orion reached 93% and 86% accuracy on the validation and test sets, "
        "respectively.",
        _RESULT,
        "accuracy_split_conflict",
    ),
    (
        "Cedar 和 Orion 在测试集上的准确率分别为 93% 和 86%。",
        _RESULT,
        "accuracy_model_conflict",
    ),
    (
        "Cedar and Orion reached 93% and 86% accuracy on the test set, respectively.",
        _RESULT,
        "accuracy_model_conflict",
    ),
    (
        "Cedar 和 Orion 分别训练了 93 轮和 86 轮。",
        "Orion 训练了 86 轮。",
        "training_epochs_conflict",
    ),
    (
        "Cedar and Orion were trained for 93 and 86 epochs, respectively.",
        "Orion 训练了 86 轮。",
        "training_epochs_conflict",
    ),
    (_ABLATION, "Orion 移除门控后准确率为 86%。", "accuracy_ablation_conflict"),
)


def _reply(
    source: str,
    fact: str,
    message: str = "",
    *,
    section: str = "事实",
    extra: dict[str, Any] | None = None,
    copies: int = 1,
) -> dict[str, Any]:
    """以一篇可见本地文献构造用户可见的回答。"""
    evidence = {
        "p": {
            "paper_id": "local",
            "chunk_id": "p",
            "text": source,
            "title": "Paper",
            "location": "p1",
            "page": 1,
            **(extra or {}),
        }
    }
    draft = Response.model_validate(
        {
            "message": message,
            "facts": [
                {
                    "text": fact,
                    "section": section,
                    "citations": [{"chunk_id": "p", "quote": source}] * copies,
                }
            ],
        }
    )
    return render_response(draft, evidence, ["local"])


class AnswerConsistencyTests(unittest.TestCase):
    """区分确切矛盾、未绑定正文和证据不足。"""

    def test_explicit_attribution(self) -> None:
        """并列语句按原文顺序对应，混合输出退回时保留正确事实。"""
        for source, good, reason in _PAIRS:
            with self.subTest(source=source):
                bad = good.replace("86", "93")
                self.assertEqual(_reply(source, good, good)["status"], "cited")
                fact = _reply(source, bad)
                self.assertEqual(fact["validation_errors"][0]["reason"], reason)
                self.assertFalse(fact["markdown"])
                mixed = _reply(source, good, bad)
                self.assertFalse(mixed["valid"])
                self.assertFalse(mixed["markdown"])
                self.assertEqual(mixed["status"], "needs_revision")
                self.assertTrue(mixed["validation_details"][0]["accepted"])
                error = mixed["validation_errors"][0]
                self.assertEqual(error["reason"], "message_fact_conflict")
                self.assertEqual(error["path"], "message")
                self.assertEqual(error["chunk_id"], "p")
                self.assertIn(good, error["message"])
                self.assertIn(bad, error["message"])

    def test_single_grounded_value(self) -> None:
        """单条确切值也能核对同一对象，不能把未核实事实当标准答案。"""
        self.assertFalse(_reply(_RESULT, _RESULT, _SWAP)["valid"])
        reverse = _reply(_RESULT, _SWAP, _RESULT)
        self.assertEqual(reverse["validation_errors"][0]["path"], "facts[0]")
        self.assertTrue(_reply(_RESULT, _SWAP, _SWAP.replace("93", "77"))["valid"])
        self.assertTrue(
            _reply(_RESULT, _RESULT, _RESULT.replace("86%", "0.86"))["valid"]
        )
        for count in ("86.4%", "85.5%"):
            self.assertTrue(
                _reply(_RESULT, _RESULT, _RESULT.replace("86%", count))["valid"]
            )

    def test_abstain_on_context(self) -> None:
        """不从引用、问句、假设及其他条件的独立值推出正文矛盾。"""
        for message in (
            "假设" + _SWAP,
            "“" + _SWAP + "”",
            _SWAP.replace("。", "？"),
            _SWAP.replace("Orion", "Cedar"),
            _SWAP.replace("测试集", "验证集"),
            _SWAP.replace("准确率", "召回率"),
            _SWAP.replace("为", "约为"),
            "准确率为 93% 表示每一百个样本中约九十三个预测正确。",
            "在另一份配置中。" + _SWAP,
        ):
            with self.subTest(message=message):
                self.assertTrue(_reply(_SPLITS, _RESULT, message)["valid"])
        free = render_response(Response(message=_SWAP), {}, [])
        self.assertEqual(free["status"], "discussion")
        self.assertIn("自由正文未逐句核对", render_audit({"result": free}, "M1"))

    def test_local_whole_evidence_only(self) -> None:
        """局部引文、多个引用及网页图片均不能供强判，错误出处优先处理。"""
        for kwargs in (
            {"section": "假设"},
            {"copies": 2},
            {"extra": {"source_url": "https://example.invalid"}},
            {"extra": {"text": _SPLITS + "另一次结果不同。"}},
            {"extra": {"evidence_level": "page_image"}},
            {"extra": {"evidence_level": "abstract"}},
        ):
            with self.subTest(kwargs=kwargs):
                self.assertTrue(_reply(_SPLITS, _RESULT, _SWAP, **kwargs)["valid"])
        bad = _reply(_SPLITS, _RESULT, _SWAP, extra={"text": _RESULT})
        self.assertEqual(
            [e["reason"] for e in bad["validation_errors"]], ["quote_mismatch"]
        )

    def test_no_mapping_by_cooccurrence(self) -> None:
        """条件不齐、分数相同、无顺序关系和同名多值不做阻断。"""
        for source in (
            _SPLITS.replace("分别", ""),
            _SPLITS.replace("86%", "93%"),
            _SPLITS.replace("93%", "93"),
            _SPLITS.replace("验证集", "测试集"),
            _SPLITS.replace("验证集", "训练集和验证集"),
            _SPLITS + "这是另一种配置。",
        ):
            with self.subTest(source=source):
                self.assertTrue(_reply(source, _SWAP)["valid"])
        for source in (
            _ABLATION.replace("启用门控", "启用注意力"),
            _ABLATION.replace("启用", "关闭"),
            _ABLATION.replace("移除", "Cedar 移除"),
        ):
            self.assertTrue(_reply(source, "Orion 移除门控后准确率为 93%。")["valid"])

    def test_group_direction_only_warns(self) -> None:
        """按组回到对应分句，不把不同组的数值相加，也不确认语义。"""
        source = "类别原型在 A 组提升了 3%，在 B 组下降了 2%。"
        bad = "类别原型在 B 组提升了 3%。"
        self.assertTrue(_reply(source, bad)["valid"])
        notes = statement_warnings(bad, [source])
        self.assertTrue(
            any("增减方向" in note and "B 组下降" in note for note in notes)
        )
        self.assertFalse(statement_warnings("类别原型在 B 组下降了 2%。", [source]))
