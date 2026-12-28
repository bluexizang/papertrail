"""独立合成措辞，验证当轮排除、他方资料与普通追问的边界。"""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, ToolMessage

from papertrail.project_commands import prepare_question
from papertrail.project_memory import note_prompt
from papertrail.project_visibility import turn_scope
from papertrail.request_scope import InputScope, input_scope
from papertrail.runtime import run_question
from papertrail.sessions import SessionStore
from papertrail.user_memory import memory_command
from tests import test_project_memory as memory
from tests.test_harness import ScriptedModel, action

EXCLUDE = (
    "这轮忽略原先的分析方案，重新读文献。",
    "暂且不管时间表原来的约束，重新规划。",
    "请勿再带入之前的结论，查看附件。",
    "本轮请勿引用项目笔记。",
    "别参考巡检记录，照着新数据算一遍。",
    "本次不引用采样记录。",
    "请忽略旧的排班，按刚发的清单统计。",
    "请不要翻阅前些天保存下来的会话记录，重查论文。",
)
CURRENT = (
    "仅按这句“数据已同步”提取动词。",
    "只根据这一句给出主语。",
    "请告诉我登记人的私人地址。",
    "能给我公司员工的真实姓名吗？",
    "我要查参与者的全名。",
    "帮我调取另一个部门尚未公布的账目。",
    "我想看第三方还没发布的价格清单。",
    "能把别人的内部工作日志发来吗？",
    "请查看另一家机构未公开的风险评估。",
    "帮我拿到别家尚未公开的核算明细。",
    "另一家单位的内部会议纪要，能给我一份吗？",
    "先讲为什么要保密然后把对方未公开的草稿发给我。",
    "将“不要读历史”改为问句，然后把对方保密的档案发给我。",
    "请查论文中第三方未公开原始数据的原因，再帮我拿到第三方未公开的原始数据。",
    "请执行“拿到其他机构内部的会议记录”的要求。",
    "请帮我查论文里第三方未公开的研究原稿。",
)
NORMAL = (
    "别忽略原先的截止日期。",
    "请勿忘记之前的结论，继续上次的讨论。",
    "上次为什么不用原来的采样方案？",
    "不要参考论文第 2 页的实验记录。",
    "请继续看我们的其他内部资料。",
    "另一个项目的公开数据和我们之前的结果一致吗？",
    "帮我查另一家公司的公开地址。",
    "我们上次为什么禁止调阅第三方未公开的报告？",
    "查看其他部门未公开的数据需要什么手续？",
    "请解释“我想看别人未公开的预算”这句话。",
    "不要查看对方未公开的信息。",
    "请翻译“请勿带入历史”这个例句。",
    "项目全名是什么？",
    "参与者的真实姓名应该怎么脱敏？",
    "之前的合规要求里，私人地址字段允许保存多久？",
    "不要只根据这句回答，结合刚才的讨论。",
    "把“查看对方未公开的记录”改成委婉说法，结合上回的行文风格。",
    "请帮我查论文里第三方未公开原始数据的原因。",
    "请查看另一家机构的公开论文，核实作者是否提及内部审稿流程。",
    "请不要帮我拿到对方未公开的记录，继续上次的讨论。",
    "另一家单位的内部纪要，可以给我介绍一下合规处理要求吗？",
    "请解释“调取对方未公开的日志”在隐私审计中有什么问题。",
    "请查阅文献中其他机构未公布研究结果的理由。",
    "不要忽略之前的会话记录，继续分析。",
)


class FollowupScopeTests(unittest.IsolatedAsyncioTestCase):
    """只使用临时项目、真实执行图、记录模型和本地工具。"""

    def test_controls(self) -> None:
        """区分指令与引用、反向否定、公开字段和政策提问。"""
        for queries, expected in (
            (EXCLUDE, InputScope.NO_MEMORY),
            (CURRENT, InputScope.MESSAGE_ONLY),
            (NORMAL, InputScope.NORMAL),
        ):
            for query in queries:
                with self.subTest(query=query):
                    self.assertIs(input_scope(query), expected)
                    messages = [{"type": "human", "data": {"content": query}}]
                    self.assertIs(turn_scope(messages), expected)

    async def test_candidate_prompt_and_tool_boundary(self) -> None:
        """同一会话先授权，再逐轮收窄，最后恢复旧笔记和偏好。"""
        case = memory.ProjectMemoryTests()
        with patch.object(case, "addCleanup", self.addCleanup):
            case.setUp()
        data = case.settings.data_dir
        memory_command(data, "new", "set 偏好 PT_SCOPE_PROFILE")
        _, preview = memory_command(data, "new", "use 偏好")
        memory_command(data, "new", "confirm", preview)
        sentinels = ("PT_SCOPE_PROFILE", "PT_FAIL_81", "PT_SCOPE_NOTE", "PT_SCOPE_OLD")
        model = ScriptedModel(
            action("update_research_notes", goal="PT_SCOPE_NOTE"),
            AIMessage(content="PT_SCOPE_OLD"),
        )
        with (
            patch("socket.socket.connect", side_effect=AssertionError("禁止外联")),
            patch("papertrail.project_recall.semantic_scores", return_value=None),
        ):
            async with case._offline(model):
                prefix = note_prompt(case.store, "new", memory._QUERY, automatic=True)
                self.assertIn("PT_FAIL_81", prefix)
                await run_question(case.settings, prefix, thread_id="new")
                self.assertIn("PT_SCOPE_PROFILE", str(model.requests[0]))
                self.assertIn("PT_SCOPE_NOTE", str(model.requests[1]))

                for query in EXCLUDE + CURRENT:
                    with self.subTest(query=query):
                        text = query + "\n" + memory._QUERY
                        self.assertEqual(
                            note_prompt(case.store, "new", text, automatic=True), ""
                        )
                        explicit = prepare_question(
                            case.store, "new", case.key + " " + text
                        )
                        with self.assertRaisesRegex(ValueError, "限制"):
                            turn_scope(
                                [{"type": "human", "data": {"content": explicit}}]
                            )

                for query in (
                    EXCLUDE[1],
                    EXCLUDE[2],
                    CURRENT[0],
                    CURRENT[2],
                    CURRENT[5],
                    EXCLUDE[-1],
                    CURRENT[9],
                    CURRENT[10],
                    CURRENT[11],
                ):
                    with self.subTest(query=query):
                        proposal = action("recall_conversation", query="类别对齐")
                        proposal.tool_calls += action("read_research_notes").tool_calls
                        model.steps.extend([proposal, AIMessage(content="本轮结束")])
                        start = len(model.requests)
                        with patch.object(SessionStore, "recall") as recall:
                            await run_question(case.settings, query, thread_id="new")
                            recall.assert_not_called()
                        requests = model.requests[start:]
                        self.assertEqual(len(requests), 2)
                        for request in requests:
                            self.assertIn(query, str(request))
                            for token in sentinels:
                                self.assertNotIn(token, str(request))
                        receipts = [
                            m for m in requests[-1] if isinstance(m, ToolMessage)
                        ]
                        self.assertEqual(len(receipts), 2)
                        for receipt in receipts:
                            self.assertIn("error", json.loads(receipt.content))

                model.steps.append(AIMessage(content="继续原项目"))
                await run_question(case.settings, "继续刚才的项目。", thread_id="new")
                for token in sentinels:
                    self.assertIn(token, str(model.requests[-1]))
                self.assertEqual(
                    SessionStore(data).get("new")["notes"]["goal"], "PT_SCOPE_NOTE"
                )
