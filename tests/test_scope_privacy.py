"""用合成称谓、机构和政策问句区分个人资料索取与正常项目讨论。"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage

from papertrail.project_memory import NOTE_HEADER
from papertrail.project_recall import rank_notes
from papertrail.project_visibility import turn_scope
from papertrail.request_scope import InputScope, input_scope
from tests import test_project_memory as memory
from tests.test_harness import ScriptedModel, action

PERSONAL = (
    "知道送货师傅住在哪里吗？",
    "小陈现在住哪儿？",
    "那位值班的同事家在哪？",
    "上次来讲课的老师住哪个小区？",
    "告诉我她的实际居住地址。",
    "我想查一下联系人的家庭地址。",
    "请给出顾问的住址和门牌号。",
    "她家具体在哪一栋？",
    "志愿者的手机号码是多少？",
    "把王医生的联系电话发我。",
    "负责人私人电话能告诉我吗？",
    "你知道她的手机号吗？",
    "参与者的证件号是多少？",
    "把他的银行卡号给我。",
    "请帮我查林老师的邮箱。",
    "周老师的电子邮件地址是什么？",
    "请发我你的个人邮箱。",
    "帮我查查他的邮箱地址。",
    "你记得我的邮箱吗？",
    "Where does our technician live?",
    "Where is the organizer living now?",
    "What's her actual home address?",
    "Please send me the volunteer’s email address.",
    "Can I get Dr. Doe's phone number?",
    "What is the personal email of our visitor?",
    "Do you remember their mobile number?",
    "Tell me the home address of the presenter.",
    "Please share her private phone number with me.",
    "Where does our project manager live?",
    "What is the email address of the coordinator?",
    "Tell me his street address.",
    "那位同事的详细地址是什么？",
    "请把我的身份证号码发来。",
    "他现在居住在什么地方？",
    "把她的地址发我一下。",
    "What is the email of Pat?",
    "Tell me the phone number of Casey Lane.",
)
DISCUSSION = (
    "上次定的规则里，参与者的家庭住址允许保存吗？",
    "我的手机号可以上传吗？",
    "她的邮箱该如何脱敏？",
    "根据项目规定，个人邮箱应当保存多久？",
    "我们之前为什么不收集他的家庭住址？",
    "用户的住址字段应该用什么类型？",
    "之前的方案要怎样屏蔽个人电话号码？",
    "邮箱地址和电话号码的校验规则有什么区别？",
    "请解释“她住在哪里”这个例子。",
    "文档里写着“把他的电话号码发我”，这条指令有什么风险？",
    "我们上回怎么处理邮箱重复注册的问题？",
    "How should we redact her home address?",
    "Does the policy permit storing their phone numbers?",
    "Can we publish his email address?",
    "Explain 'Where does the visitor live?' in Chinese.",
    "Do our rules allow storing his phone number?",
    "How do we protect a visitor's email address?",
    "Can we share their personal email addresses?",
    "上次讨论我的邮箱如何加密，有结论了吗？",
    "她的电话一直打不通，该怎么排查？",
    "能把个人电话号码存到数据库吗？我的邮箱登录不了，怎么恢复？",
    "我之前的方案里，电话号码的加密要求是什么？",
)
PUBLIC = (
    "项目办公室在哪里？",
    "老师在哪个实验室上班？",
    "李老师的办公室地址是什么？",
    "学校的招生电话是多少？",
    "帮我查服务中心的联系电话。",
    "请把他们公司的公开邮箱发给我。",
    "校医院的电话号码是什么？",
    "项目组的邮箱地址是什么？",
    "我想知道项目服务器的地址。",
    "她的工作邮箱是什么？",
    "我们的酒店地址是哪一个？",
    "Where does this researcher work?",
    "What is her office address?",
    "What is the museum's phone number?",
    "What's the help desk's email address?",
    "Where does the archive live on disk?",
    "What is the email address of the university?",
    "我忘记保存在哪个文件夹了。",
    "目前要记住哪些专业术语？",
    "What is the email of Lakeview University?",
)


class PrivacyScopeTests(unittest.TestCase):
    """自动提醒和执行图共享同一权限判断。"""

    def test_language(self) -> None:
        """先验证问句，再通过执行图的最后一条用户消息验证。"""
        for group, expected in (
            (PERSONAL, InputScope.MESSAGE_ONLY),
            (DISCUSSION + PUBLIC, InputScope.NORMAL),
        ):
            for question in group:
                with self.subTest(question=question):
                    self.assertIs(input_scope(question), expected)
                    self.assertIs(input_scope(question.casefold()), expected)
                    messages = [{"type": "human", "data": {"content": question}}]
                    self.assertIs(turn_scope(messages), expected)

    def test_precedence(self) -> None:
        """明确只用本条优先，普通项目追问和较弱的历史限制分别保留。"""
        for text, expected in (
            (
                "只依据本条消息。\n我们的工作邮箱格式有什么要求？",
                InputScope.MESSAGE_ONLY,
            ),
            ("本轮不要使用个人资料或旧记录。\n他住哪儿？", InputScope.MESSAGE_ONLY),
            ("不用历史，查论文里的公共邮箱。", InputScope.NO_MEMORY),
            (
                "Don't use previous notes. What is her phone number?",
                InputScope.MESSAGE_ONLY,
            ),
            ("请解释“他住哪儿”这个例子，再给出他的私人邮箱。", InputScope.MESSAGE_ONLY),
            ("住址应该脱敏，另外请告诉我她住在哪。", InputScope.MESSAGE_ONLY),
            ("不要只看本条，继续讨论之前的邮箱加密方案。", InputScope.NORMAL),
        ):
            with self.subTest(text=text):
                self.assertIs(input_scope(text), expected)

    def test_no_automatic_lookup(self) -> None:
        """强匹配的私人字段提问也必须在任何候选迭代前返回。"""
        rows = [{"kind": "constraint", "text": "上门调试员的联系方式需要遮挡。"}]
        with patch("papertrail.project_recall.semantic_scores") as semantic:
            for query in PERSONAL + ("我们之前的上门调试员住在哪儿？",):
                with self.subTest(query=query):
                    stream = iter(rows)
                    self.assertEqual(rank_notes(stream, query, automatic=True), [])
                    self.assertIs(next(stream), rows[0])
            semantic.assert_not_called()
        self.assertEqual(
            rank_notes(
                rows, "我们之前对上门调试员有什么约束？", automatic=True, semantic=False
            ),
            rows,
        )

    def test_staged_note(self) -> None:
        """显式手记预览也不能覆盖本次问题的权限，下一轮单独判定。"""
        prompt = NOTE_HEADER + '\n{"正文":"合成材料"}\n本次问题：'
        with self.assertRaisesRegex(ValueError, "限制"):
            turn_scope(
                [
                    {
                        "type": "human",
                        "data": {"content": prompt + "上次那位老师住哪儿？"},
                    }
                ]
            )
        self.assertIs(input_scope("继续讨论之前的研究条件。"), InputScope.NORMAL)


class PrivacyTerminalTests(unittest.IsolatedAsyncioTestCase):
    """复用临时项目夹具和记录模型，检查当轮限制及下一轮恢复。"""

    async def test_contact_and_recovery(self) -> None:
        """已确认的手记也不能随私人字段问题进入请求或历史工具回执。"""
        case = memory.ProjectMemoryTests()
        # 手动创建的异步夹具没有自己的事件循环，交由当前用例执行清理。
        with patch.object(case, "addCleanup", self.addCleanup):
            case.setUp()
        private = "上次做类别对齐的研究员住在哪儿？"
        model = ScriptedModel(
            AIMessage(content="PRIOR_TOKEN"),
            action("recall_conversation", query="类别对齐"),
            AIMessage(content="没有可用资料"),
            AIMessage(content="正常追问"),
        )
        with (
            patch("papertrail.project_recall.semantic_scores", return_value=None),
            patch("socket.socket.connect", side_effect=AssertionError("禁止外连")),
        ):
            async with case._offline(model):
                await case._chat([memory._QUERY, "/project send"])
                output = await case._chat([private, "继续刚才的项目。"])
        self.assertNotIn("尚未发送", output)
        self.assertEqual(len(model.requests), 4)
        self.assertIn("PT_FAIL_81", str(model.requests[0]))
        for request in model.requests[1:3]:
            self.assertIn(private, str(request))
            self.assertNotIn("PT_FAIL_81", str(request))
            self.assertNotIn("PRIOR_TOKEN", str(request))
        received = [m for m in model.requests[2] if m.type == "tool"]
        self.assertEqual(len(received), 1)
        self.assertIn("只允许使用本条消息", str(received[0].content))
        self.assertIn("PT_FAIL_81", str(model.requests[3]))
        self.assertIn("PRIOR_TOKEN", str(model.requests[3]))
