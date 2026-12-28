"""验证终端矩阵栏目映射、定位原文和缺项检查的项目边界。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from papertrail.citations import Citation, Claim
from papertrail.config import ROOT
from papertrail.project_capture import capture_answer
from papertrail.project_commands import project_command
from papertrail.projects import ProjectStore
from papertrail.responses import Response, render_response
from tests.test_project_capture import _answer_state


class MatrixNavigationTests(unittest.TestCase):
    """通过真实命令解析、已验证的合成摘录和临时项目库检查导航。"""

    def setUp(self) -> None:
        """绑定两个独立项目，允许复用相同论文编号。"""
        temp = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "projects.sqlite3"
        self.store = ProjectStore(self.path)
        self.pid = self.store.create("主研究", thread_id="a")["id"]
        self.store.create("独立研究", thread_id="b")

    def command(self, argument: str, thread: str = "a") -> str:
        """按终端传给项目命令的格式执行。"""
        return project_command(self.store, thread, argument)

    def add(self, name: str, section: str, *papers: str, thread: str = "a") -> str:
        """构造每篇都有独立原文的单篇发现或多篇综合。"""
        state = _answer_state()
        state["turn_id"] = name
        evidence = {}
        citations = []
        for paper in papers:
            key = f"{paper}-{name}"
            quote = f"原始实验记录显示采用了{name}。"
            evidence[key] = {
                "title": f"文献{paper}",
                "paper_id": paper,
                "chunk_id": key,
                "text": quote,
            }
            citations.append(Citation(chunk_id=key, quote=quote))
        draft = Response(facts=[Claim(text=name, section=section, citations=citations)])
        state["scope"]["paper_ids"] = list(papers)
        state["evidence"] = evidence
        state["verification"]["draft"] = draft.model_dump()
        state["result"] = render_response(draft, evidence, list(papers))
        return capture_answer(self.store, thread, state, "finding", 1)["id"]

    def test_alias_persists_and_undo_restores_original_columns(self) -> None:
        """别名仅改变显示，重启后可取消且原始快照与历史不变。"""
        key = self.add("条件对齐", "算法", "P01")
        self.add("标签纠正", "方法", "P02")
        before = self.command("matrix")
        source = self.store.snapshot(self.pid, key)
        self.command("alias 算法 方法")
        self.store = ProjectStore(self.path)
        aliases = self.command("aliases")
        self.assertIn("算法", aliases)
        self.assertIn("方法", aliases)
        matrix = self.command("matrix 方法")
        self.assertIn("条件对齐", matrix)
        self.assertIn("标签纠正", matrix)
        self.assertNotIn("算法", self.command("matrix").splitlines()[0])
        self.command("unalias 算法")
        self.assertEqual(self.command("matrix"), before)
        self.assertNotIn("条件对齐", self.command("matrix 方法"))
        self.assertEqual(self.store.snapshot(self.pid, key), source)
        self.assertEqual(len(self.store.history(self.pid, key)), 1)

    def test_single_hop_only(self) -> None:
        """自环、反向成环以及两端延长映射链均须失败。"""
        self.add("对齐", "算法", "P01")
        self.add("采样", "方法", "P02")
        self.add("增强", "策略", "P03")
        self.command("alias 算法 方法")
        before = self.command("aliases")
        for argument in (
            "alias 策略 策略",
            "alias 方法 算法",
            "alias 方法 策略",
            "alias 策略 算法",
        ):
            with self.subTest(argument=argument), self.assertRaises(ValueError):
                self.command(argument)
        self.assertEqual(self.command("aliases"), before)

    def test_gaps_do_not_infer_single_paper_facts(self) -> None:
        """综合结论不能填补单篇缺项，列名归并后应消除对应缺项。"""
        self.add("分层训练", "算法", "P01")
        self.add("普通训练", "对照", "P02")
        self.add("联合观察", "方法", "P01", "P02")
        self.add("完整方法", "方法", "P03")
        self.add("完整基线", "对照", "P03")
        self.command("alias 算法 方法")
        gaps = self.command("gaps 方法 对照")
        self.assertRegex(gaps, r"(?m)^.*P01.*对照")
        self.assertRegex(gaps, r"(?m)^.*P02.*方法")
        self.assertNotIn("P03", gaps)
        self.assertNotIn("P01", self.command("gaps 方法"))
        self.command("unalias 算法")
        self.assertIn("P01", self.command("gaps 方法"))
        missing = self.command("cell P02 方法")
        self.assertIn("未收录", missing)
        self.assertNotIn("联合观察", missing)

    def test_cell_lists_all_sources_with_current_text_and_original_quotes(self) -> None:
        """同一论文同一列展示全部来源，并区分修订正文与首版证据。"""
        first = self.add("固定划分", "算法", "P01")
        second = self.add("类别均衡", "方法", "P01")
        self.add("别篇方案", "方法", "P02")
        self.add("其他字段", "对照", "P01")
        self.store.revise(self.pid, first, 1, "人工重读后修订", "a")
        self.command("alias 算法 方法")
        cell = self.command("cell P01 方法")
        for value in (
            first,
            second,
            "人工重读后修订",
            "原始实验记录显示采用了固定划分。",
            "原始实验记录显示采用了类别均衡。",
        ):
            self.assertIn(value, cell)
        self.assertNotIn("别篇方案", cell)
        self.assertNotIn("其他字段", cell)
        self.assertIn("未收录", self.command("cell P99 方法"))

    def test_alias_and_cell_are_scoped_to_bound_project(self) -> None:
        """两项目使用相同论文与栏目编号时映射、缺项和证据仍独立。"""
        self.add("项目甲方法", "算法", "P01")
        other = self.add("项目乙方法", "算法", "P01", thread="b")
        self.command("alias 算法 方法")
        self.assertNotIn("算法", self.command("aliases", "b"))
        self.assertIn("未收录", self.command("cell P01 方法", "b"))
        self.assertIn("P01", self.command("gaps 方法", "b"))
        self.assertIn(other, self.command("cell P01 算法", "b"))
        cell = self.command("cell P01 方法")
        self.assertIn("项目甲方法", cell)
        self.assertNotIn(other, cell)
        self.assertNotIn("项目乙方法", cell)
