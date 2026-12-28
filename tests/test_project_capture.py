"""从实际回答渲染结果验证项目摘录、来源冻结及访问边界。"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from typing import Any

from papertrail.citations import Citation, Claim
from papertrail.config import ROOT
from papertrail.project_capture import capture_answer
from papertrail.project_commands import project_command
from papertrail.projects import ProjectStore
from papertrail.responses import Hypothesis, Response, render_response
from papertrail.sessions import SessionStore


def _answer_state() -> dict[str, Any]:
    """使用真实引用校验生成单条事实和两条假设的已交付状态。"""
    evidence = {
        "p:1": {
            "paper_id": "p",
            "chunk_id": "p:1",
            "title": "合成论文",
            "page": 1,
            "text": "实验记录：模型在验证集上的准确率提高了两个百分点。",
        },
        "p:2": {
            "paper_id": "p",
            "chunk_id": "p:2",
            "title": "合成论文",
            "page": 2,
            "text": "两组模型的训练轮数不同。",
        },
    }
    draft = Response(
        facts=[
            Claim(
                text="文中报告了验证集准确率提升。",
                citations=[
                    Citation(chunk_id="p:1", quote="验证集上的准确率提高了两个百分点")
                ],
            )
        ],
        hypotheses=[
            Hypothesis(
                idea="训练时长可能影响增益。",
                basis=["p:2"],
                experiment="固定训练轮数复测。",
                failure_condition="两组差值保持不变。",
            ),
            Hypothesis(
                idea="优化器可能影响结果。",
                basis=[],
                experiment="换用相同优化器。",
                failure_condition="差值未变。",
            ),
        ],
    )
    scope = {"paper_ids": ["p"], "folder_id": None, "source_mode": "local"}
    result = render_response(draft, evidence, ["p"])
    assert result["valid"]
    return {
        "status": "ready",
        "verification": {
            "status": "delivered",
            "draft": draft.model_dump(),
            "tool_call_id": "respond-1",
            "validation_details": result["validation_details"],
            "validation_errors": result["validation_errors"],
        },
        "scope_id": hashlib.sha256(
            json.dumps(scope, sort_keys=True).encode()
        ).hexdigest(),
        "turn_id": "turn-1",
        "scope": scope,
        "evidence": evidence,
        "result": result,
        "answer_draft": None,
    }


class ProjectCaptureTests(unittest.TestCase):
    """所有摘录使用临时项目库，无需读取真实会话或请求模型。"""

    def test_check_never_rewrites_snapshot_or_creates_a_library(self) -> None:
        """相同片段编号在重建后可能变化，检查只读且不泄露新内容。"""
        item = capture_answer(self.store, "alpha", self.state, "hypothesis", 1)
        original = self.store.snapshot(self.project, item["id"])
        path = self.path.with_name("library.sqlite3")

        def check() -> str:
            return project_command(self.store, "alpha", f"check {item['id']}")

        self.assertIn("未找到", check())
        self.assertFalse(path.exists())
        with closing(sqlite3.connect(path, isolation_level=None)) as db:
            db.execute("CREATE TABLE passages(paper_id TEXT, chunk_id TEXT, text TEXT)")
            db.execute(
                "INSERT INTO passages VALUES ('p','p:2',?)",
                (original["evidence"][0]["text"],),
            )
            self.assertIn("文本一致", check())
            db.execute("UPDATE passages SET text='变更后的正文'")
            self.assertIn("已变化", check())
            report = project_command(self.store, "alpha", "check all")
            self.assertIn(item["id"], report)
            self.assertIn("已变化", report)
            self.store.create("其他项目", thread_id="beta")
            self.assertNotIn(
                item["id"], project_command(self.store, "beta", "check all")
            )
            self.assertNotIn("变更后的正文", check())
            db.execute("UPDATE passages SET paper_id='another'")
            self.assertIn("未找到", check())
        self.assertEqual(self.store.snapshot(self.project, item["id"]), original)

    def test_archive_to_commands_after_restart(self) -> None:
        """省略可选字段的模型草稿和被裁剪的证据仍能在重启后回查。"""
        sessions = SessionStore(self.path.parent)
        state = self.state
        state["verification"]["draft"]["facts"][0].pop("section")
        sessions.save_evidence("alpha", state["scope_id"], state["evidence"])
        state["evidence"] = {}
        sessions.acquire("alpha", "writer")
        sessions.save("alpha", "writer", state, release=True)
        self.assertIn(
            "假设 1", project_command(self.store, "alpha", "candidates", sessions)
        )
        for choice in ("假设 1", "发现 1", "假设 1"):
            project_command(self.store, "alpha", f"save {choice}", sessions)
        reopened = ProjectStore(self.path)
        entries = reopened.items(self.project)
        self.assertEqual(len(entries), 2)
        h = next(item for item in entries if item["kind"] == "hypothesis")
        reopened.bind("other", self.project)
        text = project_command(reopened, "other", f"source {h['id']}")
        self.assertIn("两组模型的训练轮数不同", text)

    def setUp(self) -> None:
        """创建合成研究项目并绑定当前会话。"""
        temp = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "projects.sqlite3"
        self.store = ProjectStore(self.path)
        self.project = self.store.create("合成研究", thread_id="alpha")["id"]
        self.state = _answer_state()

    def test_capture_is_idempotent_and_freezes_evidence(self) -> None:
        """重复摘录不增加版本，原文和回答变化不改变存储的来源。"""
        item = capture_answer(self.store, "alpha", self.state, "finding", 1)
        key = item["id"]
        self.assertEqual(item["kind"], "finding")
        reopened = ProjectStore(self.path)
        repeat = capture_answer(reopened, "alpha", self.state, "finding", 1)
        self.assertEqual(repeat["id"], key)
        self.assertEqual(len(reopened.items(self.project)), 1)
        self.assertEqual(len(reopened.history(self.project, key)), 1)
        original = self.state["evidence"]["p:1"]["text"]
        claim = self.state["result"]["claims"][0]
        original_claim = claim["text"]
        self.state["evidence"]["p:1"]["text"] = "更换后的文字"
        self.state["result"]["references"][0]["text"] = "更换后的引用"
        claim["text"] = "改写后的表述"
        reopened.revise(self.project, key, 1, "人工修订", "alpha")
        source = reopened.snapshot(self.project, key)
        self.assertEqual(source["turn_id"], self.state["turn_id"])
        self.assertEqual(source["scope_id"], self.state["scope_id"])
        self.assertEqual(source["tool_call_id"], "respond-1")
        self.assertEqual(source["index"], 1)
        self.assertEqual(source["payload"]["text"], original_claim)
        self.assertEqual(len(source["evidence"]), 1)
        frozen = source["evidence"][0]
        self.assertEqual(frozen["chunk_id"], "p:1")
        self.assertEqual(frozen["text"], original)
        digest = hashlib.sha256(original.encode()).hexdigest()
        self.assertEqual(frozen["sha256"], digest)

    def test_hypothesis_preserves_basis_and_experiment(self) -> None:
        """相同序号的事实与假设分开保存，无依据假设不借用其他证据。"""
        capture_answer(self.store, "alpha", self.state, "finding", 1)
        for index, expected in ((1, ["p:2"]), (2, [])):
            item = capture_answer(self.store, "alpha", self.state, "hypothesis", index)
            self.assertEqual(item["kind"], "hypothesis")
            source = self.store.snapshot(self.project, item["id"])
            self.assertEqual(source["index"], index)
            expected_payload = self.state["result"]["hypotheses"][index - 1]
            self.assertEqual(source["payload"], expected_payload)
            self.assertEqual([e["chunk_id"] for e in source["evidence"]], expected)
        self.assertEqual(len(self.store.items(self.project)), 3)

    def test_unverified_draft_rejected(self) -> None:
        """即便仍有上次回答，运行中或校验未通过的轮次也不允许摘录。"""
        cases = (("running", "delivered"), ("ready", "needs_revision"))
        for status, verification in cases:
            state = _answer_state()
            state["status"] = status
            state["verification"]["status"] = verification
            with self.subTest(status=status, verification=verification):
                with self.assertRaises(ValueError):
                    capture_answer(self.store, "alpha", state, "finding", 1)
        self.assertEqual(self.store.items(self.project), [])

    def test_missing_out_of_scope_or_mismatched_evidence(self) -> None:
        """保存时再次检查原文存在、资料范围及逐字引文。"""
        state = _answer_state()
        del state["evidence"]["p:2"]
        with self.assertRaises(ValueError):
            capture_answer(self.store, "alpha", state, "hypothesis", 1)
        state = _answer_state()
        state["scope"]["paper_ids"] = []
        with self.assertRaises(ValueError):
            capture_answer(self.store, "alpha", state, "finding", 1)
        state = _answer_state()
        state["result"]["references"][0]["text"] = "替换后的内容不包含原文。"
        state["evidence"]["p:1"]["text"] = "替换后的内容不包含原文。"
        with self.assertRaises(ValueError):
            capture_answer(self.store, "alpha", state, "finding", 1)
        self.assertEqual(self.store.items(self.project), [])

    def test_invalid_selection_and_unbound_thread_rejected(self) -> None:
        """编号从一开始，拒绝未知类型、越界序号和未绑定会话。"""
        for kind, index in (
            ("finding", 0),
            ("finding", 2),
            ("hypothesis", -1),
            ("hypothesis", 3),
            ("question", 1),
        ):
            with self.subTest(kind=kind, index=index), self.assertRaises(ValueError):
                capture_answer(self.store, "alpha", self.state, kind, index)
        with self.assertRaises(ValueError):
            capture_answer(self.store, "unbound", self.state, "finding", 1)
        self.assertEqual(self.store.items(self.project), [])

    def test_snapshot_is_project_scoped(self) -> None:
        """已知条目编号也不能从另一个项目读取原文。"""
        other = self.store.create("另一研究", thread_id="beta")["id"]
        item = capture_answer(self.store, "alpha", self.state, "finding", 1)
        with self.assertRaises(ValueError):
            self.store.snapshot(other, item["id"])
        self.assertEqual(self.store.items(other), [])
