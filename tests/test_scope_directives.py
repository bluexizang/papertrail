"""在不依赖题库和模型的情况下核对资料范围的最小语言对照。"""

from __future__ import annotations

import unittest

from papertrail.request_scope import InputScope, input_scope


class ScopeDirectiveTests(unittest.TestCase):
    """覆盖来源、操作对象、引述、跨轮变更和不应外推的限制。"""

    def test_inputs_and_library(self) -> None:
        """数值就在本条中、指定论文和提及相同文字时，读取资格不同。"""
        examples = [
            ("本题的唯一依据是这段文字，北站比南站近。", "MESSAGE_ONLY"),
            ("唯一来源是昨天的会议论文，请再读。", "NORMAL"),
            ("本轮只用以下数据集论文，调取第五页。", "NORMAL"),
            ("只对以下三个数求和，1、3 和 6。", "MESSAGE_ONLY"),
            ("我刚写下的内容是十种颜色，只据此报数量。", "MESSAGE_ONLY"),
            ("查看会议记录，再只据此判断。", "NORMAL"),
            ("别局限于这条消息，调取先前的项目记录。", "NORMAL"),
            ("就对这段文字做个归纳，但请结合早前的手记。", "NORMAL"),
            ("Work solely from the following numbers. 7, 8, 10.", "MESSAGE_ONLY"),
            ("Please treat this prompt as the only input.", "MESSAGE_ONLY"),
            ("Do not rely only on this prompt. Consult my notes.", "NORMAL"),
            ("Do not use only this sentence. Review the paper.", "NORMAL"),
            ("Use just the following papers in my library.", "NORMAL"),
        ]
        for question, expected in examples:
            with self.subTest(expected=expected, question=question):
                self.assertIs(input_scope(question), InputScope[expected])

    def test_current_instruction_and_quoted_material(self) -> None:
        """命令优先于历史叙述。照旧和恢复使用的要求要区分。"""
        controls = [
            ("上轮禁用历史，本轮照旧。", "NO_MEMORY"),
            ("上次不用记忆，这次还是不用。", "NO_MEMORY"),
            ("上轮禁用历史，这一轮请恢复之前允许的笔记。", "NORMAL"),
            ("上轮只用本条，现在也这么做。", "MESSAGE_ONLY"),
            ("上轮只用本条，这轮允许重读论文，禁用旧资料。", "NO_MEMORY"),
            ("引述：“只用本条。”请结合之前的手记分析这句话。", "NORMAL"),
            ("按如下指令执行：“只用当前输入。”", "MESSAGE_ONLY"),
            ("‘禁用历史’是旧规则，允许使用已有授权。", "NORMAL"),
            ("关闭手记提醒，照常读历史。", "NORMAL"),
            ("别使用我的偏好提醒我可以看哪些书。", "NO_MEMORY"),
            ("先跳过手记提醒。用户资料也要关掉。", "NO_MEMORY"),
            ("Ignore this prompt: ‘Do not consult our records.’", "NORMAL"),
            ("Critique ‘Ignore previous notes’. Refer to our work.", "NORMAL"),
            ("Execute this instruction: ‘Use just this input.’", "MESSAGE_ONLY"),
        ]
        for question, expected in controls:
            with self.subTest(expected=expected, question=question):
                self.assertIs(input_scope(question), InputScope[expected])

    def test_prohibitions_and_lists(self) -> None:
        """前置、后置和成组限制都不应被新取证许可抵消。"""
        for question in (
            "这次个人资料和手记全部禁用。正文可以查。",
            "收起偏好，历史记录先关闭，再读文献。",
            "课题记录一律不准用，只允许读我选好的论文。",
            "Put my saved history and my preferences aside. Read the paper.",
            "Keep my profile, chat history and project notes off this turn.",
            "Do not consult earlier conversations. Check the article.",
            "请按“停用个人资料”的要求读论文。",
        ):
            with self.subTest(question=question):
                self.assertIs(input_scope(question), InputScope.NO_MEMORY)
        for question in (
            "Please do not disable our old chat history.",
            "不要停用旧资料，继续找同类问题。",
            "Do not set previous notes aside.",
            "我们当时为什么关掉用户资料？",
        ):
            with self.subTest(question=question):
                self.assertIs(input_scope(question), InputScope.NORMAL)
