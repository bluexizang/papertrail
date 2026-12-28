"""用临时知识库验证新旧浏览器请求在入队前保留相同的资料范围。"""

from __future__ import annotations

import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from unittest.mock import patch

from starlette.testclient import TestClient

from papertrail.config import Settings
from papertrail.knowledge_bases import KnowledgeBaseRegistry
from papertrail.web import ResearchRequest, create_app


class ResearchScopeCompatibilityTests(unittest.TestCase):
    """运行真实路由与成员校验，在任务入队前截获合成参数。"""

    def setUp(self) -> None:
        """分开存放两篇论文的合成标识，不打开个人文献和模型。"""
        stack = ExitStack()
        self.addCleanup(stack.close)
        directory = stack.enter_context(tempfile.TemporaryDirectory())
        settings = Settings(data_dir=Path(directory) / "data")
        registry = KnowledgeBaseRegistry(settings.data_dir)
        self.identifier = registry.create("独立分组")["id"]
        self.member, self.outside = "a" * 24, "b" * 24
        registry.add_papers(self.identifier, [self.member])
        registry.add_papers("default", [self.outside])
        app = create_app(settings)
        self.client = stack.enter_context(TestClient(app))

        async def capture(kind: str, payload: dict[str, Any]) -> dict[str, Any]:
            """返回入队前的真实参数，阻止后续执行。"""
            return {"kind": kind, "payload": payload}

        self.submit = stack.enter_context(
            patch.object(app.state.jobs, "submit", side_effect=capture)
        )

    def request(self, status: int, **scope: Any) -> dict[str, Any]:
        """同时核对响应码和实际派发次数，拒绝时不能产生任务。"""
        before = self.submit.await_count
        response = self.client.post(
            "/api/research",
            headers={"X-PaperTrail-Client": "1"},
            json={"question": "对照指定论文", **scope},
        )
        self.assertEqual(response.status_code, status, response.text)
        self.assertEqual(self.submit.await_count - before, int(status == 202))
        return response.json().get("payload", {})

    def test_equivalent_selections_preserve_members_and_group(self) -> None:
        """单值、单元素列表和两者相同的请求均应锁定同一篇论文。"""
        for selection in (
            {"knowledge_base_id": self.identifier},
            {"knowledge_base_ids": [self.identifier]},
            {"knowledge_base_id": self.identifier, "knowledge_base_ids": None},
            {"knowledge_base_id": None, "knowledge_base_ids": [self.identifier]},
            {
                "knowledge_base_id": self.identifier,
                "knowledge_base_ids": [self.identifier],
            },
        ):
            with self.subTest(selection=selection):
                payload = self.request(202, **selection)
                self.assertEqual(payload["paper_ids"], [self.member])
                if "knowledge_base_ids" in payload:
                    self.assertEqual(payload["knowledge_base_ids"], [self.identifier])
                else:
                    self.assertEqual(payload["knowledge_base_id"], self.identifier)

    def test_outside_paper_and_unknown_group_are_rejected(self) -> None:
        """两种字段均须经过成员和知识库存在性核验。"""
        for key in ("knowledge_base_id", "knowledge_base_ids"):
            for value, papers in ((self.identifier, [self.outside]), ("f" * 24, None)):
                with self.subTest(key=key, value=value):
                    selected = [value] if key.endswith("ids") else value
                    self.request(400, paper_ids=papers, **{key: selected})

    def test_conflicts_and_invalid_selections_do_not_fall_back(self) -> None:
        """不允许冲突、空集合、错误类型或非法编号回退到不限库。"""
        for values in (["default"], [self.identifier, "default"]):
            with self.subTest(values=values):
                self.request(
                    400, knowledge_base_id=self.identifier, knowledge_base_ids=values
                )
        for malformed in ([], [None], ["not-an-id"], "default", {}, 0):
            with self.subTest(malformed=malformed):
                self.request(400, knowledge_base_ids=malformed)
        for malformed in ("", "not-an-id", [], False):
            with self.subTest(malformed=malformed):
                self.request(400, knowledge_base_id=malformed)

    def test_multiple_groups_are_never_silently_dropped(self) -> None:
        """只能明确拒绝或保留完整并集，不能悄悄截断成单库。"""
        selected = [self.identifier, "default"]
        if "knowledge_base_ids" in ResearchRequest.model_fields:
            payload = self.request(202, knowledge_base_ids=selected)
            self.assertEqual(payload["knowledge_base_ids"], selected)
            self.assertEqual(payload["paper_ids"], [self.member, self.outside])
        else:
            self.request(400, knowledge_base_ids=selected)

    def test_omitted_scope_preserves_explicit_papers(self) -> None:
        """未指定库仍沿用原来按论文选择或自动确定范围的语义。"""
        self.assertIsNone(self.request(202)["paper_ids"])
        payload = self.request(202, knowledge_base_id=None, paper_ids=[self.outside])
        self.assertEqual(payload["paper_ids"], [self.outside])
