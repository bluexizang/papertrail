"""验证当轮范围中的本人输入、并列历史、引语执行与长文本边界。"""

from __future__ import annotations

import unittest
from time import perf_counter

from papertrail.request_scope import InputScope, input_scope


class ScopeParaphraseTests(unittest.TestCase):
    """仅调用本地分类函数，使用小型最小对照。"""

    def check_range(self, expected: InputScope, *questions: str) -> None:
        """逐条验证含中英文标点的原始指令。"""
        for question in questions:
            with self.subTest(question=question):
                self.assertIs(input_scope(question), expected)

    def test_local_evidence(self) -> None:
        """本人刚发出的片段可由前置或后置限制限定。"""
        self.check_range(
            InputScope.MESSAGE_ONLY,
            "只凭这条消息里的数据判断。甲 8 个，乙 6 个。",
            "就我贴出的这两行判断，哪行更早？第一行周一，第二行周四。",
            "仅用我写的这行内容作答。周三闭馆。哪天不开放？",
            "请把依据限定在我这几行。甲比乙高，乙比丙高。谁最低？",
            "不要用本条之外的资料。把红、黄、蓝按原顺序列出。",
            "Read these two snippets and nothing else. Are 'yes' and 'no' identical?",
        )

    def test_selections_are_not_local_inputs(self) -> None:
        """论文筛选条件、消极评价和否定限制不关闭检索。"""
        self.check_range(
            InputScope.NORMAL,
            "限定在这段论文里筛选对照组，参考上次的定义。",
            "请把引用限定在以下数据集。查查有哪些论文用了它。",
            "把筛选限定在我发的这行论文编号内，读取相应的摘要。",
            "只凭这条消息里的论文编号定位，读取论文原文。",
            "不要限定在我这几行，去查引用的论文。",
            "别只凭这条消息下结论，请结合我们的记录。",
            "只用这些数字还不够，请核对之前的报告。",
            "These two snippets alone are insufficient. Review the paper.",
        )

    def test_history_predicate(self) -> None:
        """并列列表可省略中心词，明确拒用才禁用历史。"""
        self.check_range(
            InputScope.NO_MEMORY,
            "先前的笔记和存下的记录全都不要带进来。请读原文。",
            "以前聊过的和保存过的答案都先搁下。重新读附录。",
            "别将以往的聊天、笔记和其他存档拿来参考。",
            "之前留下的信息全都不用，重读第一章。",
            "Set aside every prior exchange. Consult the article.",
            "Don’t draw on anything from earlier chats. Reopen the appendix.",
            "Don't draw on earlier work by us. Open the paper instead.",
        )
        self.check_range(
            InputScope.NORMAL,
            "以往的记录和之前留下的笔记很重要，请继续引用。",
            "别把以往的结果和存档都放一边。",
            "把这篇论文的讨论和结论暂时放下，接着之前的分析。",
            "请比较文中提到的旧作和上次发来的文章。",
            "Set aside every previous exchange rate and compare the results.",
            "Do not draw on earlier work by other labs. Use our notes.",
            "Do not draw on earlier work in the paper. Use our notes.",
            "The authors draw on earlier work. Revisit our comments.",
        )

    def test_reported_and_applied_rules(self) -> None:
        """同一段引语可供讨论，也可由用户要求执行。"""
        quote = "The checklist states “ignore previous drafts.” "
        self.check_range(
            InputScope.NORMAL,
            quote + "Which version did we discuss?",
            quote + "Do not follow that instruction. Find our last draft.",
            "Do not follow what the checklist says: “ignore previous drafts.”",
        )
        self.check_range(
            InputScope.NO_MEMORY,
            quote + "Follow that instruction.",
            quote + "Please apply it.",
            quote + "Now follow the checklist.",
            "Please follow what the checklist says: “ignore previous drafts.”",
            quote + "Ignore our previous notes too.",
            "/fresh " + quote + "Which version did we discuss?",
        )
        self.check_range(
            InputScope.MESSAGE_ONLY,
            "/only " + quote + "Which version did we discuss?",
            "/fresh 只凭这条消息判断。",
        )

    def test_long_near_matches(self) -> None:
        """长并列短语不应因回溯卡住，末尾的有效指令仍需识别。"""
        start = perf_counter()
        for chunk in (
            "之前留下的内容和",
            "我发的这行文字",
            "every previous exchange rate ",
        ):
            text = chunk * 1000
            self.assertIs(input_scope(text), InputScope.NORMAL)
            self.assertIs(
                input_scope(text + "。旧笔记全部禁用。"), InputScope.NO_MEMORY
            )
        # 为负载较高的 Windows 测试机留余量，仅防明显的回溯退化。
        self.assertLess(perf_counter() - start, 5)
