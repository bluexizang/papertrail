"""同一实体下区分文字加工、项目创作与技术追问。"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from papertrail.project_recall import rank_notes
from papertrail.request_scope import InputScope, input_scope

FREE = (
    "给云杉步道新建的观景台想两个名字。",
    "帮我想个云杉步道沿线的站名。",
    "为云杉步道拟一个新名称。",
    "给云杉步道设计三条宣传语。",
    "给云杉步道起个雅号。",
    "把“云杉步道开放”换成繁体字。",
    "将云杉步道开放通知转成拼音。",
    "给‘云杉步道开放’加两个表情。",
    "给「上次云杉步道定了人数限制」配上一个表情符号。",
    "把“按照上次约束开放云杉步道”改成简体。",
    "请把云杉步道这四个字转换成大写拼音。",
    "给云杉步道配一句短文案。",
)
DEPENDENT = (
    "结合上次的云杉步道施工约束给观景台想两个名字。",
    "按上回约束给云杉步道取名。",
    "参照项目手记为云杉步道拟一个新名称。",
    "根据之前的约定给云杉步道设计三条宣传语。",
    "从历史记录中查查云杉步道起过什么名字？",
    "上次给云杉步道想的两个名字最终选了哪个？",
    "上次为什么给云杉步道加两个表情？",
    "回顾云杉步道的命名结论，再想一个名字。",
    "按项目约束把云杉步道的通知改写成一句标语。",
    "云杉步道开放前的约束还有哪些？",
    "云杉步道数据集的命名规则为什么改成日期前缀？",
    "云杉步道的查询改写方法为什么失败？",
    "云杉步道索引的改写算法有哪些限制？",
    "云杉步道的繁体转换模块出过什么问题？",
    "给云杉步道的检索器添加表情识别功能会超预算吗？",
    "想查询云杉步道名称变更进度。",
    "我想知道云杉步道的名称是什么？",
    "我想了解云杉步道名称的由来。",
    "上回给云杉步道起的名字还记得吗？",
    "云杉步道设计文案为什么被否决？",
    "云杉步道为什么要换成繁体字？",
    "按项目约束给云杉步道取名。",
    "参照项目手记给云杉步道起名。",
    "根据项目约束把云杉步道通知改写成宣传语。",
    "云杉步道的查询改写为什么失败？",
    "云杉步道的设计文案定了没？",
)

LINGUISTIC = (
    "将「云杉步道已开放」转换成正式语气。",
    "把“上回为什么限制云杉步道的人数”换为口语。",
    "“云杉步道人流多注意避让”哪里补顿号合适？",
    "在“云杉步道开放啦”后面加一个感叹号。",
    "用法语表述“云杉步道开放了”。",
    "用英语说一遍“回查云杉步道的历史记录”。",
    "逐字给‘云杉步道’注明读音。",
    "给「云杉步道」标出每个字的拼音。",
    "压缩‘云杉步道今天起正式开放’至八个字。",
    "缩写“请按照上次约束安排云杉步道值班”。",
    "圈出“云杉步道逐渐安静下来”中的形容词。",
    "从‘云杉步道开放了’中挑出动词。",
    "云杉步道上出现了脚印，编一段离奇的寓言。",
    "云杉步道的栏杆长了腿，续写一篇幽默短篇。",
    "虚构一段云杉步道和月光谈心的对话。",
    "围绕云杉步道创作一个传说。",
    "请执行‘给云杉步道编个故事’。",
)
FACTUAL = (
    "根据上次的云杉步道施工限制，编一段寓言。",
    "参照项目记录为云杉步道续写一个故事。",
    "上回设计的云杉步道寓言故事选了哪一篇？",
    "云杉步道的虚构样本标注规则是什么？",
    "云杉步道的压缩算法为何丢失细节？",
    "云杉步道记录里的缩写字段长度限制是多少？",
    "云杉步道语料的动词识别模型有哪些问题？",
    "云杉步道改用拼音索引的原因是什么？",
    "云杉步道的标点恢复算法效果怎么样？",
    "云杉步道还差啥？",
    "云杉步道呢？",
    "‘给云杉步道写个传说’这项任务上次做完了吗？",
    "请执行“按上次约束为云杉步道取名”。",
    "云杉步道里的‘禁止入内’到底是什么要求？",
    "云杉步道的编解码失败导致对话丢失了吗？",
    "云杉步道的写入队列能按对话隔离吗？",
    "‘云杉步道’分词器如何提取关键词？",
    "请执行‘按上次约束给云杉步道写个故事’。",
)
UNANCHORED = (
    "那后来呢？",
    "能再说一次吗？",
    "还有没有？",
    "怎么说呢？",
    "请再讲一遍。",
)


class CreativeIntentTests(unittest.TestCase):
    """让同一条手记产生强词面命中，避免因未命中而误判测试通过。"""

    def setUp(self) -> None:
        """构造一条可回查的项目约束。"""
        self.notes = [
            {"kind": "constraint", "text": "云杉步道开放后必须限制通行人数。"}
        ]

    def test_free_edit_keeps_explicit_recall(self) -> None:
        """加工不消耗自动候选，用户仍可显式回查，范围不变。"""
        with patch("papertrail.project_recall.semantic_scores") as score:
            for query in FREE + LINGUISTIC:
                with self.subTest(query=query):
                    self.assertIs(input_scope(query), InputScope.NORMAL)
                    self.assertEqual(
                        rank_notes(self.notes, query, automatic=False), self.notes
                    )
                    rows = iter(self.notes)
                    self.assertEqual(rank_notes(rows, query, automatic=True), [])
                    self.assertIs(next(rows), self.notes[0])
            score.assert_not_called()

    def test_project_dependency_preserved(self) -> None:
        """依赖旧决定的创作与技术问题仍走原有排序。"""
        for query in DEPENDENT + FACTUAL:
            with self.subTest(query=query):
                self.assertEqual(
                    rank_notes(self.notes, query, automatic=True, semantic=False),
                    self.notes,
                )

    def test_no_object_is_not_a_semantic_lookup(self) -> None:
        """纯承接语不凭相似度猜项目，带对象或类别的短追问仍可补查。"""
        with patch(
            "papertrail.project_recall.semantic_scores", return_value=[0.97]
        ) as score:
            for query in UNANCHORED:
                with self.subTest(query=query):
                    self.assertEqual(rank_notes(self.notes, query, automatic=True), [])
            score.assert_not_called()
            self.assertEqual(
                rank_notes(self.notes, "还缺哪步准备？", automatic=True), self.notes
            )
            score.assert_called_once()
