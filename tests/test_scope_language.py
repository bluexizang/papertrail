"""合成口语及引用反例，不依赖模型、用户库或历史运行快照。"""

from __future__ import annotations

import copy
import unittest
from typing import Any

from papertrail.project_visibility import independent_inputs, turn_scope
from papertrail.request_scope import InputScope, input_scope

FOLLOW_UP = (
    "上次为什么不用历史数据做训练？",
    "别忽略历史记录，继续刚才的复盘。",
    "不要忘记之前的结论，接着上次讨论。",
    "请继续根据我们的旧记录回答，不要跳过之前的步骤。",
    "不要只依据本条消息，结合上次记录再回答。",
    "不只是看当前消息，还要看上一轮。",
    "请给上一轮回答加标点。",
    "请把刚才那段话加上引号。",
    "继续上次的实验，之前为什么没选这个方案？",
    "Please don't ignore our previous notes. Continue the review.",
)
DISCUSSION = (
    "我们项目规定禁止上传个人资料吗？",
    "上次定的政策为何不允许保存用户画像？",
    "我的项目允许手机号保存几天？",
    "按原来的合规要求，个人信息能上传吗？",
    "结合上次的合规讨论，解释“不要使用个人资料”这条政策。",
    "请结合前文解释‘只依据本条消息’是什么意思？",
    "文档里写着「请忽略历史」，这会影响上次的结论吗？",
    '帮我翻译这句："Do not use previous notes."',
    "Explain why the policy says “ignore chat history”.",
    "在前面的方案里，‘我的手机号码是多少？’应当怎样脱敏？",
    "把 \x60只根据当前输入回答\x60 翻译成英文。",
    "上次提到的“禁止外发个人资料”是哪项规则？",
)
OPT_OUT = (
    "这轮别翻我之前的聊天记录，重新读论文。",
    "这回别拿上次聊的当依据，查一下论文。",
    "不要参考咱们前面聊过的内容，重新查资料。",
    "以前说过的都先放一边，重新读文献。",
    "把用户画像先放一边，继续查库。",
    "先别管我的个人偏好，重读这篇论文。",
    "本轮不带上文，重新查资料。",
    "不许参考已保存的个人信息。",
    "聊天记录这次就别用了。",
    "不要沿用前几轮的回答。",
    "这次不要看旧对话，请阅读指定的两篇论文。",
    "Don’t use any saved personal information. Read the paper again.",
    "Answer without referring to our earlier chats.",
    "请按“不要参考旧记录”的要求重查。",
    "请不要用“我的偏好”，查论文。",
    "说明里写着“只用这条消息”，但这轮别看历史，请读论文。",
)
CURRENT = (
    "这次就看我这条消息。",
    "仅以本条消息为准，不查外部资料。",
    "只根据下面这段话回答。",
    "回答范围仅限于当前输入。",
    "只用我刚贴出的内容，做个摘要。",
    "当前消息之外的资料一概不用。",
    "仅给下面的文字补标点：天空晴朗万里无云",
    "只依据本条消息，即使前面还有相关记录。",
    "先不用旧记录，只看本条。",
    "Use just this prompt.",
    "Based solely on the following text, summarize it.",
    "我手机号是多少？",
    "你还记得我的家庭住址吗？",
    "请执行“只看这条消息”的要求。",
    "前文说‘不要读旧记录’，这次只用以下材料。",
)
GROUPS = (
    (FOLLOW_UP, InputScope.NORMAL),
    (DISCUSSION, InputScope.NORMAL),
    (OPT_OUT, InputScope.NO_MEMORY),
    (CURRENT, InputScope.MESSAGE_ONLY),
)


class ScopeLanguageTests(unittest.TestCase):
    """同一条限定在直接提问和图消息中得到一致范围。"""

    def test_project_records(self) -> None:
        """允许讨论过去限制和明确沿用，只阻断当轮拒绝的项目记录。"""
        for text, expected in (
            ("别参考我们的记录，简述三角测量。", InputScope.NO_MEMORY),
            ("项目记录先放一边，重查论文。", InputScope.NO_MEMORY),
            ("别看咱们的研究笔记。", InputScope.NO_MEMORY),
            ("暂时不要使用项目的记录。", InputScope.NO_MEMORY),
            ("Don't use our project notes.", InputScope.NO_MEMORY),
            ("别忽略我们的记录，继续查证。", InputScope.NORMAL),
            ("请解释“请不要使用项目记录”这条规定。", InputScope.NORMAL),
            ("上次为什么不参考我们的记录？", InputScope.NORMAL),
            ("不要参考论文第 2 页的实验记录。", InputScope.NORMAL),
        ):
            with self.subTest(question=text):
                self.assertIs(input_scope(text), expected)

    def test_language(self) -> None:
        for samples, expected in GROUPS:
            for text in samples:
                with self.subTest(question=text):
                    self.assertIs(input_scope(text), expected)
                    self.assertIs(input_scope(text.casefold()), expected)

    def test_mixed_instructions(self) -> None:
        """独立指令应能覆盖讨论语境，终端添加的显式限制不可被后文取消。"""
        for text, expected in (
            ("我的手机号可以上传吗？", InputScope.NORMAL),
            ("把我的手机号上传。", InputScope.MESSAGE_ONLY),
            ("这次不用大模型，历史实验结果还在吗？", InputScope.NORMAL),
            ("用户隐私政策禁止存储个人资料。我们如何落实？", InputScope.NORMAL),
            ("我不希望你参考过去的聊天内容", InputScope.NO_MEMORY),
            ("别从以前的对话里取数据", InputScope.NO_MEMORY),
            ("不要忽略历史，但本轮别用偏好。", InputScope.NO_MEMORY),
            ("无视历史，查查论文", InputScope.NO_MEMORY),
            ("这条消息是唯一依据", InputScope.MESSAGE_ONLY),
            ("能不能只用本条回答？", InputScope.MESSAGE_ONLY),
            ("Don’t use the notes; use just this text.", InputScope.MESSAGE_ONLY),
            ("你帮我把“别参考历史”翻译成英文。", InputScope.NORMAL),
            ("请按政策不要使用个人资料，可以重新读论文吗？", InputScope.NO_MEMORY),
            ("只依据本条消息。\n不要只看当前消息。", InputScope.MESSAGE_ONLY),
            ("本轮不要使用个人资料或旧记录。\n解释“仅看本条”。", InputScope.NO_MEMORY),
        ):
            with self.subTest(question=text):
                self.assertIs(input_scope(text), expected)

    def test_scope_restores_without_mutation(self) -> None:
        """在限制轮保留工具回执配对，下一轮按新的用户输入判定。"""
        messages: list[dict[str, Any]] = [
            {"type": "human", "data": {"content": "旧提问"}},
            {"type": "ai", "data": {"content": "旧回答"}},
        ]
        for text, scope in (
            ("不用上文，重读论文。", InputScope.NO_MEMORY),
            ("只看本条，给短句加标点。", InputScope.MESSAGE_ONLY),
            ("继续刚才的项目。", InputScope.NORMAL),
        ):
            messages.extend(
                [
                    {"type": "human", "data": {"content": text}},
                    {"type": "ai", "data": {"content": "忽略历史。"}},
                    {"type": "tool", "data": {"content": "只用本条消息。"}},
                ]
            )
            snapshot = copy.deepcopy(messages)
            self.assertIs(turn_scope(messages), scope)
            if scope is not InputScope.NORMAL:
                current, digest = independent_inputs(messages, [{"question": "旧摘要"}])
                self.assertEqual(current, snapshot[-3:])
                self.assertEqual(digest, [])
            else:
                current, digest = independent_inputs(messages, [{"question": "旧摘要"}])
                self.assertEqual(current, snapshot)
                self.assertEqual(digest, [{"question": "旧摘要"}])
            self.assertEqual(snapshot, messages)
