"""本机合成消融和完整配置的分流、授权与逐字回查。"""

from __future__ import annotations

import argparse
import io
import re
import sqlite3
import unittest
from contextlib import closing, redirect_stdout
from unittest.mock import patch

from papertrail.config import Settings
from papertrail.knowledge_bases import KnowledgeBaseRegistry
from papertrail.project_lookup import lookup
from papertrail.terminal import chat_loop
from tests import test_project_challenge as base

_CLAIM = "类别原型在所有数据集上均能公平地提高分类精度。"
_SEEN = "移除门控后，类别原型未能超过基线。"
_SECTION = "消融与对照条件"


def _commands(report: str, category: str) -> list[str]:
    """未知标题不计命中，按独立分类收集可重放的精读命令。"""
    block = report.partition(f"【{category}】")[2].partition("\n【")[0]
    block = block.partition("\n复核条件")[0]
    return re.findall(r"^/project (study .+)$", block, re.M)


class ChallengeConditionsTests(unittest.IsolatedAsyncioTestCase):
    """只用临时项目和本地命令，禁止连接外部服务。"""

    def setUp(self) -> None:
        """建立两篇合成论文，第二篇未授权。"""
        offline = patch("socket.socket.connect", side_effect=AssertionError("禁止联网"))
        offline.start()
        self.addCleanup(offline.stop)
        self.case = base.ChallengeTests()
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)
        with closing(sqlite3.connect(self.case.path)) as db, db:
            db.execute(
                "UPDATE passages SET text=? WHERE paper_id='other'",
                ("私密" + _SEEN,),
            )

    def test_explicit_conditions_and_outcomes(self) -> None:
        """只读该句，移除其他组件后的比较不代表完整配置。"""
        for sentence, condition, direction in (
            (_SEEN, "移除门控", "未获优势或下降"),
            (
                "类别原型在关闭注意力模块后准确率下降。",
                "关闭注意力模块",
                "未获优势或下降",
            ),
            (
                "禁用路由器后，类别原型的准确率低于基线。",
                "禁用路由器",
                "未获优势或下降",
            ),
            ("类别原型去掉门控后与基线持平。", "去掉门控", "持平"),
            ("去掉门控后，类别原型的准确率提升。", "去掉门控", "提升"),
            (
                "移除另一个门控模块后，类别原型精度下降。",
                "移除另一个门控模块",
                "未获优势或下降",
            ),
            (
                "With the router disabled, class centroids underperformed.",
                "With the router disabled",
                "未获优势或下降",
            ),
            (
                "Without the gate, class centroids did not outperform the baseline.",
                "Without the gate",
                "未获优势或下降",
            ),
            (
                "Class centroids performed worse than the baseline "
                "without the gating module.",
                "without the gating module",
                "未获优势或下降",
            ),
            (
                "After removing the adapter, class centroids matched the baseline.",
                "removing the adapter",
                "持平",
            ),
            (
                "Class centroids without the adapter outperformed the baseline.",
                "without the adapter",
                "提升",
            ),
        ):
            with self.subTest(sentence=sentence):
                text = "开头🔦。  " + sentence + "  结尾。"
                report = self.case.ask(text, _CLAIM)
                self.assertFalse(_commands(report, "反例"))
                self.assertFalse(_commands(report, "更简单解释"))
                self.assertNotIn("私密", report)
                commands = _commands(report, _SECTION)
                self.assertEqual(len(commands), 1)
                self.assertIn(condition, report.partition("│")[0])
                self.assertIn(direction, report)
                start, end = map(int, commands[0].split()[-1].split(":"))
                self.assertEqual(text[start:end], sentence)
                reopened = lookup(self.case.store, "a", commands[0], ["p"])
                self.assertIn(sentence, reopened)
                self.assertNotIn("结尾。", reopened)

    def test_not_a_comparison(self) -> None:
        """否定动作、倒置方向、跨句、非性能指标和移除主张自身均不得冒充。"""
        for text in (
            "移除类别原型后，准确率下降。",
            "未移除门控时，类别原型未能超过基线。",
            "如果移除门控，类别原型可能未能超过基线。",
            "移除门控后，类别原型未能超过基线吗？",
            "移除门控后，类别原型的准确率未下降。",
            "移除门控后，类别原型的损失低于基线。",
            "移除门控后，基线未能超过类别原型。",
            "类别原型移除门控后，基线的准确率下降。",
            "移除门控后，类别原型用于训练。",
            "移除门控并关闭适配器后，类别原型未能超过基线。",
            "移除门控后，类别原型训练稳定；另一模型准确率下降。",
            "类别原型在关闭路由器后不能超过基线。",
            "With the router disabled, class centroids did not underperform.",
            "移除门控后结果下降。类别原型用于聚类。",
            "Without class centroids, accuracy dropped.",
            "Without gating, the baseline did not outperform class centroids.",
            "Class centroids without the adapter did not perform worse "
            "than the baseline.",
            "If we disable the adapter, class centroids might fail "
            "to outperform the baseline.",
        ):
            with self.subTest(text=text):
                report = self.case.ask(text, _CLAIM)
                self.assertFalse(_commands(report, _SECTION))
                self.assertFalse(_commands(report, "反例"))

    def test_original_categories(self) -> None:
        """保留真实完整配置失败、标签让步和去掉被检索机制后的持平。"""
        for text, expected in (
            ("类别原型未能超过基线。", "反例"),
            ("类别原型没有使用目标标签，但准确率下降。", "反例"),
            ("去掉类别原型后与完整模型持平。", "更简单解释"),
        ):
            with self.subTest(text=text):
                report = self.case.ask(text, _CLAIM)
                self.assertEqual(len(_commands(report, expected)), 1)
                self.assertFalse(_commands(report, _SECTION))

    def test_independent_limits(self) -> None:
        """新增类别重复和超额时，完整反例仍可取满三项。"""
        conditions = [f"移除门控后，类别原型在划分{i}未能超过基线。" for i in range(4)]
        failures = [f"类别原型在划分{i}未能超过基线。" for i in range(4)]
        text = "".join([conditions[0], *conditions, *failures])
        reply = self.case.ask(text, _CLAIM)
        for name, samples in ((_SECTION, conditions), ("反例", failures)):
            commands = _commands(reply, name)
            self.assertEqual(len(commands), 3)
            for command, sample in zip(commands, samples, strict=False):
                start, end = map(int, command.split()[-1].split(":"))
                self.assertEqual(text[start:end], sample)

    async def test_terminal_reopens_scoped_quote(self) -> None:
        """真实终端复制回读命令，缩窄知识库后同一命令不可继续读取。"""
        self.case.ask("开头。  " + _SEEN, _CLAIM)
        root = self.case.path.parent
        registry = KnowledgeBaseRegistry(root)
        scope = registry.create("仅单篇")["id"]
        registry.add_papers(scope, ["p"])
        other = registry.create("另一篇")["id"]
        registry.add_papers(other, ["other"])
        replies = io.StringIO()
        steps = iter(
            [
                f"/kb use {scope}",
                "/project challenge " + _CLAIM,
                "open",
                f"/kb use {other}",
                "open",
                "/exit",
            ]
        )

        def answer(_: str) -> str:
            value = next(steps)
            if value == "open":
                commands = _commands(replies.getvalue(), _SECTION)
                self.assertEqual(len(commands), 1)
                return "/project " + commands[0]
            return value

        args = argparse.Namespace(
            thread="a", online=False, online_only=False, folder=None
        )
        with (
            patch("builtins.input", side_effect=answer),
            patch("papertrail.runtime.run_question") as model,
            redirect_stdout(replies),
        ):
            await chat_loop(Settings(data_dir=root), args)
        model.assert_not_called()
        output = replies.getvalue()
        self.assertIn("批判精读", output)
        self.assertNotIn("私密", output)
        before, switch, after = output.rpartition("下一条消息使用知识库")
        self.assertTrue(switch)
        self.assertIn(_SEEN, before.split("批判精读")[-1])
        self.assertNotIn(_SEEN, after)
        self.assertIn("论文不在当前资料范围内", after)
