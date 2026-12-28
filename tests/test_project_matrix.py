"""以合成发现检查跨论文对照表的来源和归属边界。"""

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


class MatrixTests(unittest.TestCase):
    """通过真实渲染、证据校验与数据库收录构造输入。"""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.addCleanup(temp.cleanup)
        self.store = ProjectStore(Path(temp.name) / "projects.sqlite3")
        self.pid = self.store.create("矩阵", thread_id="a")["id"]
        self.store.create("独立", thread_id="b")

    def add(self, name: str, section: str, papers: str) -> str:
        """模拟一个携带一至多篇论文引文的发现。"""
        state = _answer_state()
        state["turn_id"] = name
        quote = "实验采用了固定的训练划分"
        evidence = {
            p: {"title": "标题|" + p, "paper_id": p, "chunk_id": p, "text": quote}
            for p in papers
        }
        draft = Response(
            facts=[
                Claim(
                    text=name,
                    section=section,
                    citations=[Citation(chunk_id=p, quote=quote) for p in papers],
                )
            ]
        )
        state["scope"]["paper_ids"] = list(papers)
        state["evidence"] = evidence
        state["verification"]["draft"] = draft.model_dump()
        state["result"] = render_response(draft, evidence, list(papers))
        return capture_answer(self.store, "a", state, "finding", 1)["id"]

    def test_missing_cells_and_multi_paper_claims(self) -> None:
        """单篇缺项不得用跨篇结论填补，标题和正文不能破坏列边界。"""
        key = self.add("训练|设置", "方法", "p")
        self.add("另一方案", "对照", "q")
        self.add("共同点", "方法", "pq")
        text = project_command(self.store, "a", "matrix 方法 对照")
        table, notes = text.split("跨论文综合")
        self.assertNotIn("共同点", table)
        self.assertIn("共同点", notes)
        self.assertIn(key, notes)
        self.assertIn(r"标题\|p", table)
        self.assertIn(r"训练\|设置", table)
        self.assertEqual(table.count("—"), 2)
        self.assertNotIn("另一方案", project_command(self.store, "a", "matrix 方法"))
        self.assertNotIn("共同点", project_command(self.store, "b", "matrix"))

    def test_incremental_edits_are_not_overwritten(self) -> None:
        """同一单元格的不同来源并列，保留人工修订提示。"""
        key = self.add("修订前", "方法", "p")
        self.store.revise(self.pid, key, 1, "人工改写", "a")
        self.add("新增资料", "方法", "p")
        text = project_command(self.store, "a", "matrix")
        self.assertIn("修订待复核 · 人工改写", text)
        self.assertIn("新增资料", text)
        self.assertNotIn("修订前", text)
        self.assertIn(key, text)
        self.assertEqual(len(self.store.history(self.pid, key)), 2)
