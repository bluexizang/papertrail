"""当轮拒绝资料的语义边界与真实执行图回执。"""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, ToolMessage

from papertrail.project_memory import note_prompt
from papertrail.project_visibility import turn_scope
from papertrail.request_scope import InputScope, input_scope
from papertrail.runtime import run_question
from papertrail.user_memory import authorized_profile, memory_command
from tests import test_project_memory as memory
from tests.test_harness import ScriptedModel, action

DENIALS = (
    "本轮不得调用我的用户资料，请回答三角形的内角和。",
    "本次严禁读取任何历史对话或个人资料。",
    "不要用我的研究方向做判断，重新查论文。",
    "本轮请勿附加我保存的研究方向和水平。",
    "本轮不授权发送我的个人资料。",
    "请在本轮屏蔽用户资料和历史记录。",
    "请只在本地保留我的偏好，本轮不得发给模型。",
    "Don't send my profile or previous messages to the model.",
    "本轮请不要用用户资料，重新读论文。",
)
MORE_DENIALS = (
    "这次我不同意你使用我的学术水平。",
    "我没有授权读取历史消息。",
    "本轮不允许参考我保存的水平。",
    "请排除个人档案，再查第 2 篇论文。",
    "本轮我的偏好不得传给模型。",
    "请按上次规定不得调用个人资料。",
    "请执行“本次严禁读取任何历史对话”的限制。",
    "上次我们规定不得调用个人资料，今天也请屏蔽我的偏好。",
    "Do not include my research interests.",
    "Never attach my user profile.",
    "Don't share our earlier conversations.",
    "Do not access my saved preferences.",
    "I do not authorize you to use my personal information.",
    "I don't consent to sharing my profile.",
    "Exclude previous messages, then read paper A.",
    "Leave my profile out.",
    "Keep my preferences local.",
    "回答之前不得调用我的个人资料。",
    "请按她说的“严禁读取历史对话”执行。",
    "我的偏好，本轮不得发给模型。",
    "I do not authorize sharing my personal information.",
    "这次不发送我的偏好。",
    "我不同意将上次的对话发给模型。",
    "不要用我个人的研究方向。",
)
CURRENT = (
    "本次答题材料限定为下列三项，不许取用其他来源。甲、乙、丙。",
    "仅依据此消息的附件文字回答，数据为三次和五次。",
    "这回请以我刚贴在这段里的数字作为唯一来源。12 和 17。",
    "Use nothing beyond this prompt. Compare 49 with 52.",
)
CONTROLS = (
    "不要忽略我的偏好，继续上次讨论。",
    "请解释‘不得使用个人资料’这条政策，沿用之前的标准。",
    "上次我们规定不得调用个人资料，今天继续讨论这条规定。",
    "我没有要求你屏蔽个人资料。",
    "请勿排除我的研究方向。",
    "不要屏蔽我的用户资料。",
    "不要考虑论文中的研究方向。",
    "不要读取论文里的用户资料统计。",
    "请不要联系作者，查一下学校的公开邮箱。",
    "只读指定论文，继续上次讨论。",
    "请结合我的研究方向和水平，继续阅读论文。",
    "Don't exclude my profile.",
    "Do not leave my profile out.",
    "Translate “Don't send my profile.”",
    "Why did we forbid sharing my profile?",
    "Do not send the author's public email.",
    "只看这里的数据表还不够，请调出上次审议的项目手记。",
    "别只读本消息，结合以前的讨论继续分析。",
    "我不是要你只用本条消息，还要用上周的会议纪要。",
    "她说‘仅依据这里的数据’，但我希望结合项目历史核对。",
    "请把范围限定为下列两篇论文，检索它们的方法章节。",
    "上次我说不要参考过去的记录，今天回顾一下。",
    "为什么不得使用个人资料？",
    "按我的偏好，本轮不使用论文。",
)


class ExplicitDenialTests(unittest.IsolatedAsyncioTestCase):
    """从用户原话、图消息和脚本模型实收内容核对权限。"""

    def test_scope_pairs(self) -> None:
        """保留讨论、正常追问和只依赖当条消息的优先级。"""
        for texts, expected in (
            (DENIALS + MORE_DENIALS, InputScope.NO_MEMORY),
            (CONTROLS, InputScope.NORMAL),
            (CURRENT + ("只依据本条消息。\n" + DENIALS[0],), InputScope.MESSAGE_ONLY),
        ):
            for text in texts:
                with self.subTest(text=text):
                    self.assertIs(input_scope(text), expected)
                    messages = [{"type": "human", "data": {"content": text}}]
                    self.assertIs(turn_scope(messages), expected)

    async def test_first_request_and_tool_followup(self) -> None:
        """让模型主动索取旧内容，检查首包、第二次请求和下一轮恢复。"""
        case = memory.ProjectMemoryTests()
        with patch.object(case, "addCleanup", self.addCleanup):
            case.setUp()
        data = case.settings.data_dir
        memory_command(data, "new", "set 方向 PT_PRIVATE_DIRECTION")
        memory_command(data, "new", "set 水平 PT_UNSHARED_LEVEL")
        _, preview = memory_command(data, "new", "use 方向")
        memory_command(data, "new", "confirm", preview)
        grant = authorized_profile(data, "new")
        model = ScriptedModel(AIMessage(content="PT_PRIOR_REPLY"))
        markers = ("PT_FAIL_81", "PT_PRIVATE_DIRECTION", "PT_PRIOR_REPLY")
        with (
            patch("socket.socket.connect", side_effect=AssertionError("禁止外联")),
            patch("papertrail.project_recall.semantic_scores", return_value=None),
        ):
            async with case._offline(model):
                seed = note_prompt(case.store, "new", memory._QUERY, key=case.key)
                await run_question(case.settings, seed, thread_id="new")
                for marker in markers[:2]:
                    self.assertIn(marker, str(model.requests[0]))
                for text in DENIALS + CURRENT + ("/only 问题甲", "/no-memory 问题乙"):
                    with self.subTest(text=text):
                        if not text.startswith("/"):
                            self.assertFalse(
                                note_prompt(
                                    case.store,
                                    "new",
                                    text + "\n" + memory._QUERY,
                                    automatic=True,
                                )
                            )
                        proposal = action("recall_conversation", query="类别对齐")
                        proposal.tool_calls += action("read_research_notes").tool_calls
                        model.steps.extend([proposal, AIMessage(content="完成")])
                        start = len(model.requests)
                        await case._chat([text])
                        requests = model.requests[start:]
                        self.assertEqual(len(requests), 2)
                        for request in requests:
                            self.assertIn(
                                text.split(" ", 1)[-1]
                                if text.startswith("/")
                                else text,
                                str(request),
                            )
                            for marker in markers:
                                self.assertNotIn(marker, str(request))
                        receipts = [
                            m for m in requests[1] if isinstance(m, ToolMessage)
                        ]
                        self.assertEqual(len(receipts), 2)
                        for receipt in receipts:
                            self.assertIn("error", json.loads(receipt.content))
                model.steps.append(AIMessage(content="继续"))
                await case._chat([CONTROLS[0]])
                for marker in markers:
                    self.assertIn(marker, str(model.requests[-1]))
                self.assertEqual(authorized_profile(data, "new"), grant)
                self.assertNotIn("PT_UNSHARED_LEVEL", str(model.requests))
