"""验证桌面端按会话只读访问终端研究项目的范围和数据边界。"""

from __future__ import annotations

import hashlib
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from typing import Any

from starlette.testclient import TestClient

from papertrail.config import ROOT, Settings
from papertrail.project_commands import project_command
from papertrail.project_page import page_locator
from papertrail.projects import ProjectStore
from papertrail.web import create_app

_HEADERS = {"X-PaperTrail-Client": "1"}
_THREAD = "private-thread-alpha"
_SECOND = "private-thread-beta"


class DesktopProjectTests(unittest.TestCase):
    """只调用临时应用的 HTTP 路由，不进入后台任务生命周期。"""

    def setUp(self) -> None:
        """创建测试应用，不预先打开项目数据库。"""
        temp = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.addCleanup(temp.cleanup)
        settings = Settings(data_dir=Path(temp.name) / "data")
        self.path = settings.data_dir / "projects.sqlite3"
        self.client = TestClient(create_app(settings))
        self.addCleanup(self.client.close)

    def _get(self, thread: str, **params: str) -> dict[str, Any]:
        """所有成功响应都必须禁止缓存，避免切换会话后残留旧结果。"""
        response = self.client.get(
            f"/api/sessions/{thread}/project", headers=_HEADERS, params=params
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("no-store", response.headers.get("cache-control", ""))
        return response.json()

    def test_missing_database_and_unbound_session(self) -> None:
        """没有项目库时读取不建库，已有库也不替未绑定会话选择项目。"""
        self.assertFalse(self.path.exists())
        self.assertEqual(self._get(_THREAD), {"project": None})
        self.assertFalse(self.path.exists())
        store = ProjectStore(self.path)
        project = store.create("仅供其他会话", thread_id=_SECOND)
        self.assertEqual(
            self._get(_THREAD, project_id=project["id"]), {"project": None}
        )
        self.assertIsNone(store.current(_THREAD))

    def test_terminal_revision_is_visible_only_to_bound_sessions(self) -> None:
        """桌面反映终端最新修订，查询参数不能更换项目或泄露他人记录。"""
        store = ProjectStore(self.path)
        project_command(store, _THREAD, "create 主研究")
        project_command(store, _THREAD, "add 问题 旧问题")
        project = store.current(_THREAD)
        assert project is not None
        pid = project["id"]
        key = store.items(pid)[0]["id"]
        self.assertEqual(self._get(_THREAD)["project"]["items"][0]["text"], "旧问题")
        project_command(store, _SECOND, "create 无关研究")
        project_command(store, _SECOND, "add 决策 仅乙会话可见")
        other = store.current(_SECOND)
        assert other is not None
        project_command(store, "reviewer", f"use {pid}")
        project_command(store, "reviewer", f"revise {key} 1 新问题")
        expected = {
            "project": {
                "id": pid,
                "name": "主研究",
                "total": 1,
                "page": 1,
                "pages": 1,
                "items": [
                    {
                        "id": key,
                        "kind": "question",
                        "text": "新问题",
                        "version": 2,
                        "has_source": False,
                    }
                ],
            }
        }
        self.assertEqual(self._get(_THREAD, project_id=other["id"]), expected)
        self.assertEqual(self._get("reviewer"), expected)
        second = self._get(_SECOND, project_id=pid)["project"]
        self.assertEqual(second["id"], other["id"])
        self.assertEqual(second["total"], 1)
        self.assertEqual(second["items"][0]["text"], "仅乙会话可见")

    def test_snapshot_exposes_only_presence_and_current_text(self) -> None:
        """发现只公开当前正文和来源标记，不额外返回原文、工具载荷或会话号。"""
        store = ProjectStore(self.path)
        project = store.create("摘要", thread_id=_THREAD)
        item = store.save_snapshot(
            project["id"],
            _THREAD,
            "finding",
            "首版发现",
            {
                "scope_id": "private-scope",
                "turn_id": "private-turn",
                "tool_call_id": "private-call",
                "index": 1,
                "evidence": [{"chunk_id": "private-chunk", "text": "未公开的整段原文"}],
                "payload": {"text": "内部结构化载荷"},
            },
        )
        project_command(store, _THREAD, f"revise {item['id']} 1 最新发现")
        response = self._get(_THREAD)
        self.assertEqual(
            response,
            {
                "project": {
                    "id": project["id"],
                    "name": "摘要",
                    "total": 1,
                    "page": 1,
                    "pages": 1,
                    "items": [
                        {
                            "id": item["id"],
                            "kind": "finding",
                            "text": "最新发现",
                            "version": 2,
                            "has_source": True,
                        }
                    ],
                }
            },
        )

    def test_excerpts_are_scoped_and_checked(self) -> None:
        """只展示本项目通过摘要校验的文字，隐藏工具载荷和图片正文。"""
        store = ProjectStore(self.path)
        project = store.create("甲", thread_id=_THREAD)
        store.create("乙", thread_id=_SECOND)
        entry = {
            "chunk_id": "p1",
            "text": "存档文字",
            "sha256": hashlib.sha256("存档文字".encode()).hexdigest(),
        }
        item = store.save_snapshot(
            project["id"],
            _THREAD,
            "finding",
            "研究发现",
            {
                "scope_id": "s",
                "turn_id": "t",
                "tool_call_id": "c",
                "index": 1,
                "payload": {"private": "秘密数据"},
                "evidence": [
                    entry,
                    {**entry, "text": "篡改文字"},
                    {**entry, "locator_only": True},
                ],
            },
        )
        url = f"/api/sessions/{_SECOND}/project?source={item['id']}"
        self.assertEqual(self.client.get(url, headers=_HEADERS).status_code, 404)
        result = self._get(_THREAD, source=item["id"])
        self.assertNotIn("秘密数据", str(result))
        self.assertEqual([r["text"] for r in result["excerpts"]], ["存档文字", "", ""])
        self.assertIn("未通过", result["excerpts"][1]["status"])
        self.assertIn("图片", result["excerpts"][2]["status"])

    def test_compare_uses_only_verified_bound_identifiers(self) -> None:
        """同编号换论文、篡改、图片、网络、越权请求均不能取回原文。"""
        store = ProjectStore(self.path)
        project = store.create("本地", thread_id=_THREAD)
        entry = {
            "paper_id": "p",
            "chunk_id": "c",
            "text": "存档",
            "sha256": hashlib.sha256("存档".encode()).hexdigest(),
        }
        item = store.save_snapshot(
            project["id"],
            _THREAD,
            "finding",
            "摘录",
            {
                "scope_id": "s",
                "turn_id": "t",
                "tool_call_id": "c",
                "index": 1,
                "payload": {"local": True},
                "evidence": [
                    entry,
                    {**entry, "paper_id": "q"},
                    {**entry, "locator_only": True},
                    {**entry, "source_url": "https://example.invalid"},
                    {**entry, "text": "伪造"},
                ],
            },
        )
        key = item["id"]
        url = f"/api/sessions/{_THREAD}/project?source={key}&compare="
        for invalid in ("-1", "", "5", "01", "a"):
            self.assertEqual(
                self.client.get(url + invalid, headers=_HEADERS).status_code, 400
            )
        library = self.path.with_name("library.sqlite3")
        with closing(sqlite3.connect(library)) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS passages(chunk_id,paper_id,page,text)"
            )
            db.execute(
                "INSERT INTO passages(chunk_id,paper_id,page,text) "
                "VALUES ('c','p',4,'新文字')"
            )
            db.commit()
            self.assertNotIn("新文字", str(self._get(_THREAD, source=key)))
            self.assertEqual(
                self.client.get(
                    url.replace(_THREAD, _SECOND) + "0", headers=_HEADERS
                ).status_code,
                404,
            )
            for index in range(1, 5):
                row = self._get(_THREAD, source=key, compare=str(index), paper_id="p")[
                    "excerpts"
                ][0]
                self.assertNotIn("新文字", str(row))
                if index == 1:
                    self.assertIn("未找到", row["comparison"]["state"])
                else:
                    self.assertNotIn("comparison", row)
            changed = self._get(_THREAD, source=key, compare="0")["excerpts"][0][
                "comparison"
            ]
            self.assertEqual(
                changed, {"state": "索引文字已变化", "page": 4, "current": "新文字"}
            )
            db.execute("UPDATE passages SET text='存档',page=7 WHERE chunk_id='c'")
            db.commit()
            same = self._get(_THREAD, source=key, compare="0")["excerpts"][0][
                "comparison"
            ]
            self.assertEqual(same, {"state": "索引文字一致", "page": 7})

    def test_page_locator_never_trusts_paths_or_external_sources(self) -> None:
        """只承认物理页与有序矩形，路径、网址和伪页码不得成为预览来源。"""
        entry = {
            "paper_id": "a" * 64,
            "page": 3,
            "region": [0, 0, 1, 1],
            "file": "secret",
        }
        self.assertEqual(page_locator(entry), {"page": 3, "region": [0, 0, 1, 1]})
        for bad in (
            {"paper_id": "../x"},
            {"source_url": "https://example.invalid"},
            {"page": True},
            {"page": 0},
            {"page": 501},
            {"page": "3"},
        ):
            self.assertIsNone(page_locator({**entry, **bad}))
        for box in ([1, 0, 0, 1], [0, 0, 1, 2], [0, 0, 1], [0, 0, True, 1]):
            self.assertEqual(page_locator({**entry, "region": box}), {"page": 3})

    def test_learning_preserves_legacy_read_and_rejects_stale_updates(self) -> None:
        """老库浏览不建表，显式自评才升级，过期窗口不能覆盖新自评。"""
        store = ProjectStore(self.path)
        project = store.create("学习", thread_id=_THREAD)
        project_command(store, _THREAD, "add 发现 仅有结论")
        key = store.items(project["id"])[0]["id"]
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("DROP TABLE learning_marks")
            route = self._get(_THREAD, view="learn")["project"]
            self.assertIn("缺少首版证据", route["items"][0]["evidence"])
            self.assertFalse(
                db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='learning_marks'"
                ).fetchone()
            )
        url = f"/api/sessions/{_THREAD}/project/learning"
        body = {"id": key, "version": 1, "status": "已掌握", "expected": "待学习"}
        self.assertEqual(self.client.post(url, json=body).status_code, 403)
        foreign = {**_HEADERS, "Origin": "https://invalid.example"}
        self.assertEqual(
            self.client.post(url, json=body, headers=foreign).status_code, 403
        )
        for invalid in ({"version": True}, {"status": "支持"}, {"project_id": "other"}):
            self.assertEqual(
                self.client.post(
                    url, json={**body, **invalid}, headers=_HEADERS
                ).status_code,
                400,
            )
        self.assertEqual(
            self.client.post(url, json=body, headers=_HEADERS).status_code, 200
        )
        body["status"] = "待复习"
        self.assertEqual(
            self.client.post(url, json=body, headers=_HEADERS).status_code, 409
        )
        self.assertEqual(self._get(_THREAD, view="learn")["project"]["mastered"], 1)
        project_command(store, _THREAD, f"revise {key} 1 修订后")
        route = self._get(_THREAD, view="learn")["project"]
        self.assertEqual((route["changed"], route["mastered"]), (1, 0))
        self.assertEqual(
            self.client.post(url, json=body, headers=_HEADERS).status_code, 409
        )

    def test_read_requires_client_and_valid_page(self) -> None:
        """拒绝匿名读取、零页和超长页码。"""
        url = f"/api/sessions/{_THREAD}/project"
        self.assertEqual(self.client.get(url).status_code, 403)
        for page in ("0", "-1", "1.2", "1" * 100):
            result = self.client.get(url, headers=_HEADERS, params={"page": page})
            self.assertEqual(result.status_code, 400)
        self.assertFalse(self.path.exists())

    def test_post_rejected_with_and_without_local_client_headers(self) -> None:
        """写请求先通过本机来源保护，即使头部合法也没有写路由。"""
        url = f"/api/sessions/{_THREAD}/project"
        payload = {"name": "不允许写入"}
        self.assertEqual(self.client.post(url, json=payload).status_code, 403)
        foreign = {**_HEADERS, "Origin": "https://unrelated.example"}
        self.assertEqual(
            self.client.post(url, json=payload, headers=foreign).status_code, 403
        )
        self.assertEqual(
            self.client.post(url, json=payload, headers=_HEADERS).status_code, 405
        )
        self.assertFalse(self.path.exists())
