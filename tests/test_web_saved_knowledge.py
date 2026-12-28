"""浏览器读取已保存范围、追加预算和删除知识库时均不得静默丢库。"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Any
from unittest.mock import patch

from starlette.testclient import TestClient

from papertrail.config import Settings
from papertrail.jobs import JobStore
from papertrail.knowledge_bases import KnowledgeBaseRegistry
from papertrail.library import PaperLibrary
from papertrail.sessions import SessionStore
from papertrail.web import ResearchRequest, create_app

_HEADERS = {"X-PaperTrail-Client": "1"}
_ONE = "knowledge_base_id"
_MANY = "knowledge_base_ids"
_MULTI = _MANY in ResearchRequest.model_fields


class SavedKnowledgeTests(unittest.TestCase):
    """通过真实 HTTP 路由和 SQLite 观察范围，任务落库后不启动模型。"""

    def setUp(self) -> None:
        """两座可选库和一座干扰库各放一篇独立合成文本。"""
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        settings = Settings(data_dir=root / "data")
        self.sessions = SessionStore(settings.data_dir)
        self.jobs = JobStore(settings.data_dir)
        self.registry = KnowledgeBaseRegistry(settings.data_dir)
        self.a, self.b = [self.registry.create(name)["id"] for name in ("甲库", "乙库")]
        self.members: dict[str, str] = {}
        app = create_app(settings)
        self.client = stack.enter_context(TestClient(app))
        stack.enter_context(
            patch("socket.socket.connect", side_effect=AssertionError("禁止外联"))
        )
        with closing(PaperLibrary(settings)) as library:
            for key in (self.a, self.b, "default"):
                source = root / f"{key}.txt"
                source.write_text(
                    f"Synthetic offline text for library {key}.", encoding="utf-8"
                )
                paper = library.ingest(source, keyword_only=True)["paper_id"]
                self.registry.add_papers(key, [paper])
                self.members[key] = paper
        self.submit = stack.enter_context(
            patch.object(app.state.jobs, "submit", side_effect=self.jobs.create)
        )

    def pause(self, thread: str, scope: dict[str, Any]) -> None:
        """写入暂停轮次，保留原样的单数或复数字段。"""
        stored = {
            "source_mode": "local",
            "paper_ids": [self.members[self.a]],
            **scope,
        }
        key = hashlib.sha256(json.dumps(stored, sort_keys=True).encode()).hexdigest()
        self.sessions.acquire(thread, "writer")
        self.sessions.save(
            thread,
            "writer",
            {
                "turn_id": "turn-" + thread,
                "question": "检查上一轮",
                "status": "paused",
                "result": {"kind": "paused"},
                "scope_id": key,
                "scope": stored,
                "messages": [],
                "limits": {"models": 3, "tools": 10, "searches": 4, "tokens": 1000},
            },
            release=True,
        )

    def check_resume(
        self, thread: str, scope: dict[str, Any], expected: list[str] | None
    ) -> None:
        """检查客户端可读字段、真实预算和入队记录，拒绝时三者不能分叉。"""
        self.pause(thread, scope)
        url = "/api/sessions/" + thread
        before = self.sessions.get(thread)
        detail = self.client.get(url)
        count = self.submit.await_count
        jobs = self.jobs.list()
        response = self.client.post(
            url + "/budget",
            headers=_HEADERS,
            json={"operation": "add", "resource": "models", "amount": 2},
        )
        after = self.sessions.get(thread)
        if expected is None:
            self.assertEqual(
                (
                    response.status_code,
                    after["limits"]["models"],
                    self.submit.await_count - count,
                ),
                (400, 3, 0),
            )
            self.assertEqual(before, after)
            self.assertEqual(self.jobs.list(), jobs)
            self.assertEqual(detail.status_code, 400, detail.text)
            return
        self.assertEqual(detail.status_code, 200, detail.text)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(after["limits"]["models"], 5)
        self.assertEqual(self.submit.await_count - count, 1)
        self.assertEqual(
            self.submit.await_args.kwargs["resume_turn"], before["turn_id"]
        )
        job = response.json()["job"]
        self.assertTrue(job["payload"]["resume"])
        for record in (
            detail.json()["scope"],
            job["payload"],
            self.jobs.get(job["id"])["payload"],
        ):
            with self.subTest(fields=record):
                if _MULTI and record.get(_MANY) is not None:
                    self.assertEqual(record[_MANY], expected)
                else:
                    self.assertEqual([record.get(_ONE)], expected)
                self.assertEqual(record["paper_ids"], [self.members[self.a]])

    def test_saved_single_selection(self) -> None:
        """两种单选和相同的双字段都能恢复原会话选篇。"""
        for i, scope in enumerate(
            ({_ONE: self.a}, {_MANY: [self.a]}, {_ONE: self.a, _MANY: [self.a]})
        ):
            with self.subTest(scope=scope):
                self.check_resume(f"one-{i}", scope, [self.a])

    def test_reject_before_changing_budget(self) -> None:
        """不可完整表示的暂停范围应在追加额度前拒绝。"""
        for i, scope in enumerate(
            (
                {_ONE: self.a, _MANY: [self.b]},
                {_ONE: self.a, _MANY: [self.a, self.b]},
                {_MANY: "default"},
                {_MANY: ["not-an-id"]},
                {_MANY: [self.a], "paper_ids": None},
            )
        ):
            with self.subTest(scope=scope):
                self.check_resume(f"invalid-{i}", scope, None)

    def test_swapped_archive_key_does_not_grant_budget(self) -> None:
        """两个范围各自合法，乙库的归档键不能为甲库申请原轮续跑。"""
        self.pause("alpha", {_MANY: [self.a]})
        self.pause("beta", {_ONE: self.b})
        state = self.sessions.acquire("alpha", "swap")
        state["scope_id"] = self.sessions.get("beta")["scope_id"]
        self.sessions.save("alpha", "swap", state, release=True)
        before = self.sessions.get("alpha")
        response = self.client.post(
            "/api/sessions/alpha/budget",
            headers=_HEADERS,
            json={"operation": "add", "resource": "models", "amount": 1},
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.sessions.get("alpha"), before)
        self.submit.assert_not_awaited()

    def test_saved_multiple_groups(self) -> None:
        """单库客户端拒绝多库，多库客户端保留完整选择和原选篇。"""
        ids = [self.a, self.b]
        self.check_resume("multi", {_MANY: ids}, ids if _MULTI else None)

    def test_delete_checks_all_active_job_groups(self) -> None:
        """即使任务来自多库客户端，也不能删除队列中或执行中的任一库。"""
        job = self.jobs.create("research", {_MANY: [self.a, self.b]})
        for key in (self.b, self.a):
            with self.subTest(key=key):
                resp = self.client.delete(
                    "/api/knowledge-bases/" + key, headers=_HEADERS
                )
                self.assertEqual(resp.status_code, 400, resp.text)
                self.assertEqual(self.registry.paper_ids(key), [self.members[key]])
            if key == self.b:
                self.jobs.update(job["id"], "running")

    def test_delete_after_completion(self) -> None:
        """已完成的历史任务不妨碍用户删除知识库分组。"""
        job = self.jobs.create("research", {_MANY: [self.b]})
        self.jobs.update(job["id"], "running")
        self.jobs.update(job["id"], "completed")
        self.assertEqual(
            self.client.delete(
                "/api/knowledge-bases/" + self.b, headers=_HEADERS
            ).status_code,
            200,
        )

    def test_older_pending_job_guards_both_libraries(self) -> None:
        """最近一百条都是已完成任务，仍应看到更早的排队引用。"""
        old = self.jobs.create("research", {_ONE: self.a, "folder_id": self.b})
        with closing(self.jobs.connect()) as connection, connection:
            connection.executemany(
                "INSERT INTO jobs VALUES (?, 'embed', 'completed', '{}', "
                "NULL, NULL, ?, ?)",
                [(f"done-{i}", old["created"], old["updated"] + 1) for i in range(100)],
            )
        self.assertNotIn(old["id"], [job["id"] for job in self.jobs.list()])
        response = self.client.delete(
            "/api/knowledge-bases/" + self.a, headers=_HEADERS
        )
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("正在被研究", response.json()["error"])
        self.assertTrue(self.jobs.uses_library(folder_id=self.b))
        self.assertFalse(self.jobs.uses_library(folder_id=self.a))
        self.assertTrue(self.jobs.update(old["id"], "cancelled"))
        self.assertFalse(self.jobs.uses_library(folder_id=self.b))

    def test_import_requires_one_known_destination(self) -> None:
        """复数单选可以指定写入目标，多个目标、显式空值和冲突不得回退。"""
        for scope, expected in (
            ({}, "default"),
            ({_ONE: self.a}, self.a),
            ({_MANY: [self.b]}, self.b),
            ({_ONE: self.a, _MANY: [self.b]}, None),
            ({_ONE: None}, None),
            ({_MANY: []}, None),
            ({_MANY: [self.a, self.b]}, None),
        ):
            with self.subTest(scope=scope):
                count = self.submit.await_count
                reply = self.client.post(
                    "/api/import",
                    headers=_HEADERS,
                    json={"arxiv_id": "2401.12345", **scope},
                )
                self.assertEqual(
                    reply.status_code, 202 if expected else 400, reply.text
                )
                self.assertEqual(self.submit.await_count - count, int(bool(expected)))
                if expected:
                    self.assertEqual(reply.json()["payload"][_ONE], expected)

    def test_upload_does_not_guess_which_group_to_write(self) -> None:
        """同名表单不能只取末项，复数单选上传应保留目标组。"""
        for fields, expected in (
            ([(_MANY, self.a)], self.a),
            ([(_ONE, self.a), (_ONE, self.b)], None),
            ([(_ONE, self.a), (_MANY, self.b)], None),
        ):
            with self.subTest(fields=fields):
                count = self.submit.await_count
                reply = self.client.post(
                    "/api/upload",
                    headers=_HEADERS,
                    files=[
                        ("file", ("sample.pdf", b"%PDF-1.0", "application/pdf")),
                        *((name, (None, value)) for name, value in fields),
                    ],
                )
                self.assertEqual(
                    reply.status_code, 202 if expected else 400, reply.text
                )
                self.assertEqual(self.submit.await_count - count, int(bool(expected)))
                if expected:
                    self.assertEqual(reply.json()["payload"][_ONE], expected)

    def papers(self, params: list[tuple[str, str]], expected: list[str] | None) -> None:
        """对照精确成员，避免并集错误回退到包含干扰项的全库。"""
        response = self.client.get("/api/papers", params=params)
        self.assertEqual(
            response.status_code, 400 if expected is None else 200, response.text
        )
        if expected is not None:
            self.assertCountEqual(
                [p["paper_id"] for p in response.json()["papers"]],
                [self.members[k] for k in expected],
            )

    def test_paper_list_single_and_conflicts(self) -> None:
        """新旧字段单选等效，冲突或重复的单数字段不取最后一项。"""
        self.papers([], list(self.members))
        self.papers([(_ONE, "all")], list(self.members))
        for args, expected in (
            ([(_ONE, self.a)], [self.a]),
            ([(_MANY, self.a)], [self.a]),
            ([(_ONE, self.a), (_MANY, self.a)], [self.a]),
            ([(_ONE, self.a), (_MANY, self.b)], None),
            ([(_ONE, "all"), (_MANY, self.a)], None),
            ([(_ONE, self.a), (_ONE, self.b)], None),
            ([(_ONE, self.a), (_ONE, self.a)], None),
            ([(_ONE, self.a), (_ONE, "all")], None),
            ([(_MANY, "")], None),
            ([(_MANY, "f" * 24)], None),
        ):
            with self.subTest(args=args):
                self.papers(args, expected)

    def test_paper_list_multiple_groups(self) -> None:
        """重复复数字段和逗号列表都不能截断或丢失任一成员。"""
        ids = [self.a, self.b]
        for params in (
            [(_MANY, self.a), (_MANY, self.b)],
            [(_MANY, ",".join(ids))],
            [(_ONE, ",".join(ids))],
        ):
            with self.subTest(params=params):
                self.papers(params, ids if _MULTI else None)
