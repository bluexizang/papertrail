"""用独立声明和实际终端请求核对重试条件的证据边界。"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage

from papertrail.project_memory import note_prompt
from papertrail.project_retry import compare_conditions, retry_hint
from tests import test_project_memory as memory
from tests.test_harness import ScriptedModel

_LIMIT = "重试门槛：显存≥12GB"
_PASS = "所列门槛均已达到"
_REASON = "当时显存=8GB；失败原因：重试要求显存≥12GB；时限≤1h"
_QUERY = "显存=8GB；时限=45分钟"


def _hint(old: str, query: str) -> str:
    """仅传入一条有效的合成失败记录。"""
    return retry_hint([dict(kind="failure", id="a", version=1, text=old)], query)


class StatementScopeTests(unittest.TestCase):
    """一句话中提到的值不一定是本次已确认的实测。"""

    def test_unparsed_requirement_in_reason(self) -> None:
        """原因中的要求不能被其他已满足的门槛掩盖。"""
        for reason in ("重试要求显存≥12GB", "至少需要12GB", "时限不超过半小时"):
            with self.subTest(reason=reason):
                hint = _hint(_REASON.replace("重试要求显存≥12GB", reason), _QUERY)
                self.assertNotIn(_PASS, hint)
                self.assertIn("暂缓判断", hint)
        self.assertIn(_PASS, _hint("失败原因：显存不足；" + _LIMIT, "显存=12GB"))
        self.assertIn("未达到所列门槛", _hint("原因：显存不足；" + _LIMIT, "显存=8GB"))

    def test_withdrawn_declarations_cannot_be_reused(self) -> None:
        """后置否定也覆盖上一句的声明，两处接口都不能保留已撤销的通过行。"""
        for suffix in (
            "；以上仅为旧值",
            "。上述数据不是本次配置",
            "；这些数值均未确认",
            "，这是上次的配置",
            "。以上只是举例",
            "。以上仅是假设，当前显存=12GB",
            "；实际没有这么多",
            "；上次填错，实际显存=8GB",
            "；之前登记有误；实际显存=8GB；实际显存=8GB",
        ):
            with self.subTest(suffix=suffix):
                query = "显存=12GB" + suffix
                self.assertNotIn(_PASS, _hint(_LIMIT, query))
                self.assertNotIn(
                    "达到所列门槛",
                    [pair["status"] for pair in compare_conditions(_LIMIT, query)],
                )

    def test_past_measurement_is_not_a_current_assertion(self) -> None:
        """实际只说明测量性质，不能擅自切换时段。"""
        for prefix in ("旧条件：", "上次", "历史实测："):
            with self.subTest(prefix=prefix):
                old = prefix + "时限=1h；实际显存=12GB"
                self.assertNotIn(_PASS, _hint(_LIMIT, old))
                self.assertIn("未达到所列门槛", _hint(_LIMIT, old + "；当前显存=8GB"))
                self.assertIn(_PASS, _hint(_LIMIT, old + "；本次显存=12GB"))
        self.assertIn(_PASS, _hint(_LIMIT, "实际显存=12GB"))
        self.assertIn("多项声明", _hint(_LIMIT, "当前显存=12GB；实际显存=8GB"))
        self.assertNotIn(_PASS, _hint(_LIMIT, "显存=8GB；之前写错。实际显存=12GB"))
        self.assertIn(_PASS, _hint(_LIMIT, "显存=8GB；之前写错。本次显存=12GB"))
        self.assertIn(
            "未达到所列门槛", _hint(_LIMIT, "显存=12GB；上次填错。当前显存=8GB")
        )

    def test_new_explicit_section_after_withdrawal(self) -> None:
        """重新明确本次条件后从空集核对，不沿用上一段的时限。"""
        old = _LIMIT + "；时限≤1h"
        query = "时限=30分钟；显存=8GB。以上是旧值。本次显存=12GB"
        self.assertIn("缺少本次值", _hint(old, query))
        self.assertIn(_PASS, _hint(old, query + "；时限=60分钟"))
        self.assertIn("未达到所列门槛", _hint(old, query + "；时限=90分钟"))

    def test_builtin_placeholders_and_exact_custom_values(self) -> None:
        """内建标识缺失时不能按相等判定，自定义区域码仍作为字面值。"""
        for label in ("数据集", "模型版本", "设备", "标注版本", "数据划分", "划分版本"):
            with self.subTest(label=label):
                for value in ("未指定", "Unspecified", "NA"):
                    field = f"{label}={value}"
                    self.assertNotIn(_PASS, _hint("重试门槛：" + field, field))
                    self.assertFalse(compare_conditions(field, field))
        fields = "模型版本=NA-1；条件.区域=NA；批大小=4"
        self.assertIn(_PASS, _hint("重试门槛：" + fields, fields))
        self.assertIn(
            "未达到所列门槛",
            _hint("重试门槛：" + fields, fields.replace("NA-1", "na-1")),
        )


class StatementPreviewTests(unittest.IsolatedAsyncioTestCase):
    """终端核对仅供本机阅读，发送正文不随提示改变。"""

    async def test_reason_warning_stays_local(self) -> None:
        """确认前没有模型请求，确认后仅发送原始手记和问题。"""
        case = memory.ProjectMemoryTests()
        with patch.object(case, "addCleanup", self.addCleanup):
            case.setUp()
        key = case.store.add(case.pid, "failure", _REASON, "old")["id"]
        expected = note_prompt(case.store, "new", _QUERY, key=key)
        command = f"/project ask {key} {_QUERY}"
        model = ScriptedModel(AIMessage(content="合成答复"))
        with patch("socket.socket.connect", side_effect=AssertionError("禁止外联")):
            async with case._offline(model):
                output = await case._chat([command])
                self.assertFalse(model.requests)
                await case._chat([command, "/project send"])
        self.assertNotIn(_PASS, output)
        self.assertIn("暂缓判断", output)
        self.assertEqual(len(model.requests), 1)
        request = model.requests[0]
        self.assertIn(
            expected, [m.content for m in request if isinstance(m, HumanMessage)]
        )
        self.assertIn(_REASON, expected)
        self.assertIn(_QUERY, expected)
        for text in ("重试核对", "暂缓判断", _PASS):
            self.assertNotIn(text, str(request))
