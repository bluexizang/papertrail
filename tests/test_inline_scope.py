"""以同一主题的内联资料、历史复盘和新取证要求验证单轮边界。"""

from __future__ import annotations

import os
import unittest
from typing import Any
from unittest.mock import patch

from langchain_core.messages import AIMessage

from papertrail.project_commands import prepare_question
from papertrail.project_memory import note_prompt
from papertrail.project_visibility import turn_scope
from papertrail.request_scope import InputScope, input_scope
from papertrail.user_memory import memory_command
from tests import test_harness as harness
from tests import test_project_memory as memory
from tests.test_message_scope import _reads, _results, _workspace

ONLY = (
    "档案里上周入库多少本？仅按这份公告回答“本周入库二十本”。",
    "开放时段是否有变化？本轮只以值班通知“今晚暂停”为准。",
    "缩减多少？只算这条里给的 46 到 25。",
    "是否满足条件？仅从本条清单提取“甲项已签字”。",
    "就按此处的四百和三百求差，别引用上轮数据。",
    "场地能坐几人？只依据这回给出的数值计算，5 排每排 7 人。",
    "仅用今天的 45 分和 32 分算差值。",
    "按原方案会怎样？只看眼下的说明「线路封闭」。",
    "仅据新规：采购上限五件。请列明采购上限。",
    "请执行“只按这里给出的三个数求和”的要求，2、5、9。",
    "只读取本消息中的内容，帮我整理发票。",
    "Only use the figures supplied here: 35 and 42.",
    "Use only the values below to calculate the change: 6 to 9.",
    "只依照这一次列出的条件作答，不要引用旧的条件。",
    "仅限此处列出的数据。",
    "就用我本轮提供的表格，甲 10，乙 20。",
)
SKIP_OLD = (
    "忽略往届的记录，重新查询论文。",
    "别翻记录，帮我查一下新文章。",
    "不用项目原来的规定，重新查文献。",
    "请勿沿用项目约定，去论文里核对。",
)
CONTROLS = (
    "只看今天的论文，从知识库检索。",
    "只按新规审核，先找出之前上传的通知。",
    "仅以去年的报告为准，回忆上次的条件。",
    "只按上次给出的数据算平均值。",
    "只看论文第 5 页的图，标题叫“更新通知”。",
    "不要只按这份公告“取消专场”回答，还应核对上次的决定。",
    "上次为什么只按新规回答“暂缓”？",
    "解释“只按这里给出的数据回答”这句要求，结合之前的经验。",
    "把“仅从本条提取”改写成问句，沿用原格式。",
    "别忽略往届的记录，按之前说的继续。",
    "别忘了项目约定，继续做。",
    "我们项目约定怎么改的？",
    "只用今天的十二份样本和昨天的十份做对比，请调出两天的手记。",
    "这次给出的条件和之前有什么区别？",
    "请结合这里给的两项指标和已有的笔记回答。",
    "Do not use only the values below. Review our previous notes.",
    "Explain the instruction 'only use the figures supplied here'.",
    "请搜索文章，只读本次选择的两篇论文。",
    "仅从这里的图书馆借书，原来办证的规则是什么？",
    "这条路只限十吨以下车辆通行，昨天怎么安排的？",
)


def _human(text: str) -> list[dict[str, Any]]:
    """模拟真实的单条人类消息包。"""
    return [{"type": "human", "data": {"content": text}}]


class InlineScopeTests(unittest.IsolatedAsyncioTestCase):
    """范围策略须在候选、构造输入与读取工具三个入口一致。"""

    def test_intent(self) -> None:
        """引语、反向否定、时间筛选及明确历史请求不应被一律拦截。"""
        for values, expected in (
            (ONLY, InputScope.MESSAGE_ONLY),
            (SKIP_OLD, InputScope.NO_MEMORY),
            (CONTROLS, InputScope.NORMAL),
        ):
            for query in values:
                with self.subTest(query=query):
                    self.assertIs(input_scope(query), expected)
                    self.assertIs(turn_scope(_human(query)), expected)

    def test_local_prompt_and_explicit_attachments(self) -> None:
        """当用户明确收窄输入，手记编号不得覆盖当前限制。"""
        case = memory.ProjectMemoryTests()
        with patch.object(case, "addCleanup", self.addCleanup):
            case.setUp()
        for query in ONLY + SKIP_OLD:
            text = memory._QUERY + "\n" + query
            with self.subTest(query=query):
                self.assertEqual(
                    note_prompt(case.store, "new", text, automatic=True), ""
                )
                prompt = prepare_question(case.store, "new", case.key + " " + text)
                with self.assertRaisesRegex(ValueError, "限制"):
                    turn_scope(_human(prompt))

    async def test_inline_data_requests(self) -> None:
        """临时论文、授权偏好和旧会话均真实存在，只用本条时两次输入都隔离。"""
        result = await trace_scope(ONLY)
        self.assertEqual(result["observations"], 2 * len(ONLY))
        for key in ("history", "inventory", "profile", "external_reads", "successes"):
            self.assertEqual(result[key], 0, key)
        self.assertTrue(result["restored"])


async def trace_scope(questions: tuple[str, ...]) -> dict[str, int | bool]:
    """在本机禁网执行每个问题的首次请求与工具回执后的请求。

    Parameters
    ----------
    questions : tuple of str
        仅供测试的合成问题。每个问题提出四个本地文献读取动作。

    Returns
    -------
    dict
        实际输入和调用次数，不保留原始请求或问题。
    """
    case = harness.HarnessTests()
    with (
        patch.dict(os.environ, {"PAPERTRAIL_TEST_ARTIFACTS": ""}),
        patch("socket.socket.connect", side_effect=AssertionError("禁止外联")),
    ):
        await case.asyncSetUp()
        try:
            data = case.settings.data_dir
            memory_command(data, "research", "set 偏好 PT_INLINE_PROFILE")
            _, preview = memory_command(data, "research", "use 偏好")
            memory_command(data, "research", "confirm", preview)
            keys = [item["chunk_id"] for item in case.passages]
            model = harness.ScriptedModel(
                harness.action("read_passage", chunk_id=keys[0]),
                AIMessage(content="PT_INLINE_HISTORY"),
            )
            await case.ask(model, "请先核对原文。", paper_ids=case.ids)
            previous = len(case.client.calls)
            history = inventory = profile = successes = 0
            for query in questions:
                proposed = _reads(keys, case.ids[0])
                model.steps.extend([proposed, AIMessage(content="核对完毕")])
                start = len(model.requests)
                await case.ask(model, query, paper_ids=case.ids)
                assert len(model.requests) == start + 2
                for request in model.requests[start:]:
                    assert query in str(request)
                    stable = _workspace(request, "固定工作区数据：\n")
                    inventory += bool(
                        stable.get("papers") or stable.get("inventory_count")
                    )
                    history += "PT_INLINE_HISTORY" in str(request)
                    profile += "PT_INLINE_PROFILE" in str(request)
                receipts = _results(model.requests[-1], proposed)
                assert len(receipts) == 4
                successes += sum("error" not in reply for reply in receipts)
            calls = len(case.client.calls) - previous
            observations = len(model.requests) - 2
            model.steps.append(AIMessage(content="正常输入"))
            await case.ask(model, "继续核对之前的论文。", paper_ids=case.ids)
            return {
                "observations": observations,
                "history": history,
                "profile": profile,
                "inventory": inventory,
                "external_reads": calls,
                "successes": successes,
                "restored": all(
                    item in str(model.requests[-1])
                    for item in (
                        "PT_INLINE_HISTORY",
                        "PT_INLINE_PROFILE",
                        "Synthetic alpha",
                    )
                ),
            }
        finally:
            await case.asyncTearDown()
