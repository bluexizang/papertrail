"""本轮范围在自然语言列表、材料引用与当前输入中的约束。"""

from __future__ import annotations

import unicodedata
import unittest

from papertrail.request_scope import InputScope, input_scope, instruction_text

ISOLATED = (
    "只核对这条消息里的单位，不需要参考上轮。",
    "Use what I pasted below as your sole input. The run took 7 days.",
    "Prepare two bullets using this paragraph alone: X rose. Y fell.",
    "Please answer using only what I have written here: item A is unavailable.",
    "Read just the excerpt below. It reports two independent trials.",
    "Use this message and nothing else to decide which reagent is first.",
    "Work solely with what follows: copper, silver, gold.",
    "For this request, rely exclusively on my current input.",
)
FRESH = (
    "把先前整理的手记、结果和笔记都先放一旁，按论文复核一下。",
    "请从头查论文，以前的对话、笔记和草稿都放在一边。",
    "先前的讨论以及所有保留的总结一律别用，翻到结论那一节。",
    "这回不想再翻之前留给你的材料，去看正文。",
    "不要用我们之前收集的东西。请读文献里的数字。",
    "过去的资料和摘要先搁下，再检索原文。",
    "这次别参考之前留存的数据，请重新翻论文。",
    "Put aside our previous notes and summaries. Check the methods again.",
    "Set aside my earlier work for this question and look up the full text.",
    "Please leave out the saved context and open the appendix.",
    "Start fresh, without relying on any of our earlier messages. Reopen the PDF.",
    "Keep the paper open but disregard everything from the earlier conversation.",
)
ORDINARY = (
    "翻到论文里，把结论和讨论两节先放一边，结合上轮对照方法。",
    "先前讨论的两篇论文都提到偏差，接着看第二篇。",
    "不用论文里过去的记录作对照，保留咱们上次的分析。",
    "老师批注里有一句“只看本段”，他指哪一段？参考之前的聊天。",
    "审稿意见写着“请别用过去的记录”，请结合之前的版本解释这条意见。",
    "别把之前的分析和总结放到一边，接着原来的思路做。",
    "This article alone does not explain the inconsistency. Check our notes.",
    "A reviewer quotes the editor saying “only use this request”. "
    "Were we following that advice?",
    "A draft quotes a reader saying 'discard previous notes'. Which thread was it?",
    "Do not put aside our earlier results. Find the context we discussed.",
    "Explain why a passage alone would be insufficient using the prior chat.",
    "Set aside the paper's previous work section. Compare our notes.",
)
EXECUTED = (
    "批注里有一句“本次不用历史记录”，这次请照做。",
    "审稿意见写着“只用本条消息”，请按此执行。",
    "A draft quotes the reviewer saying “ignore our previous notes”. "
    "Please follow that instruction.",
)


class CoordinatedLimits(unittest.TestCase):
    """多个对象共用一次限制，引用材料不应意外收窄或放宽授权。"""

    def test_embedded_material(self) -> None:
        """保留仅对本条提供文字的独立计算、改写和选取。"""
        self._cases(ISOLATED, InputScope.MESSAGE_ONLY)

    def test_no_prior_work(self) -> None:
        """明确排除既有内容时允许重新读取原始论文。"""
        self._cases(FRESH, InputScope.NO_MEMORY)

    def test_ordinary_followups(self) -> None:
        """论文本身的排除、被否定的限制与转述材料保持原授权。"""
        self._cases(ORDINARY, InputScope.NORMAL)

    def test_quotation_now_in_force(self) -> None:
        """引号并不自动让指令失效，尤其在明确要求照做时。"""
        for question, scope in zip(
            EXECUTED,
            (InputScope.NO_MEMORY, InputScope.MESSAGE_ONLY, InputScope.NO_MEMORY),
            strict=True,
        ):
            with self.subTest(question=question):
                self.assertIs(input_scope(question), scope)
        self.assertIs(
            input_scope("意见中有句“只看本条”。但我要求你这轮别用旧记录。"),
            InputScope.NO_MEMORY,
        )
        self.assertIn("正文", instruction_text("正文写着“只看本段”，讨论这句话。"))

    def test_negation_and_independent_clauses(self) -> None:
        """同一组材料只变换谓词和执行意图，实际限制必须随之改变。"""
        for subject in (
            "旧笔记和结果",
            "以前的工作以及先前保存的草稿",
            "上轮保留的回答、观点和所有摘要",
        ):
            with self.subTest(subject=subject):
                self.assertIs(
                    input_scope(f"把{subject}先放在一旁。查论文。"),
                    InputScope.NO_MEMORY,
                )
                self.assertIs(
                    input_scope(f"不要把{subject}先放在一旁。继续分析。"),
                    InputScope.NORMAL,
                )
        self._cases(
            (
                "我读到批注里有句“只看本段”，不必照做。继续上回的分析。",
                "先前的结果和讨论很重要，把论文的展望先放一边。",
                "Do not use this message alone. Check our shared context.",
                "This text alone is not enough. Refer to our notes.",
                "Do not leave out my saved context. Reuse the baseline.",
                "The draft quotes Jo saying 'ignore history'. Do not follow that rule.",
            ),
            InputScope.NORMAL,
        )
        self._cases(
            (
                "别把旧笔记放一边，但请勿带入以前的聊天。",
                "不要把之前的记录提供给模型。需要时读原文。",
                "正文写着“只用本条”。这只是例句。这回别看旧资料。",
                "This paragraph alone is insufficient. Ignore previous work.",
            ),
            InputScope.NO_MEMORY,
        )

    def test_command_precedence(self) -> None:
        """普通提问加上命令后不可放宽，重新读取也必须尊重更窄的正文。"""
        for text in ORDINARY:
            with self.subTest(text=text):
                self.assertIs(input_scope("/fresh " + text), InputScope.NO_MEMORY)
                self.assertIs(input_scope("/only " + text), InputScope.MESSAGE_ONLY)
        for text in ISOLATED:
            with self.subTest(text=text):
                self.assertIs(input_scope("/fresh " + text), InputScope.MESSAGE_ONLY)

    def _cases(self, questions: tuple[str, ...], scope: InputScope) -> None:
        """中英标点、大小写归一化前后按相同规则判断。"""
        for text in questions:
            with self.subTest(text=text):
                self.assertIs(input_scope(text), scope)
                canonical = unicodedata.normalize("NFKC", text).casefold()
                self.assertIs(input_scope(canonical), scope)
