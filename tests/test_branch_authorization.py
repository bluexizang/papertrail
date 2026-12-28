"""本机历史副本、重分析和分支授权边界的离线回放。"""

from __future__ import annotations

import sqlite3
import unittest
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import patch

from papertrail import project_asof, project_branches
from papertrail.project_branches import fork, merge, resolve
from papertrail.project_commands import prepare_question, project_command
from papertrail.project_display import blocked_versions
from papertrail.project_lookup import lookup
from papertrail.projects import register_snapshot_access
from papertrail.user_memory import memory_command
from tests import test_project_explain as explain
from tests.test_project_capture import _answer_state

_OWNER = "original-session"
_PEER = "other-session"
_HIDDEN = (
    "PT_REASON",
    "PT_DECISION",
    "PT_NEW",
    "验证集准确率提升",
    "两个百分点",
    "p:1",
)


class BranchAuthorizationTests(unittest.TestCase):
    """在独立项目库中核对历史读取、派生及写入事务。"""

    def setUp(self) -> None:
        fixture = explain.ProjectExplainTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.c = fixture
        self.store = fixture.store
        self.c.add("constraint", "PT_PUBLIC")
        self.source, _ = self.c.authorized_finding()

    def assert_hidden(self, text: str) -> None:
        """正文、依据和关系说明均不得展开。"""
        for marker in _HIDDEN:
            self.assertNotIn(marker, text)

    def branch(self, thread: str = "kid") -> str:
        """通过真实分叉流程保留首版和派生关系。"""
        return fork(
            self.store, thread, self.c.pid, len(self.store.timeline(self.c.pid)), thread
        )["id"]

    def test_asof_hides_both_time_frames(self) -> None:
        """固定旧日期，不允许从后续差异或本机分析器的入参恢复受限版本。"""
        with self.store._transaction(write=True) as db:
            db.execute(
                "UPDATE item_revisions SET created_at='2020-01-01 00:00:00' "
                "WHERE project_id=?",
                (self.c.pid,),
            )
        self.c.cmd(f"revise {self.c.decision} 2 PT_NEW")
        args = "asof 2020-01-01 --diff"
        owner = lookup(self.store, _OWNER, args, ["p"])
        self.assertIn("PT_DECISION", owner)
        self.assertIn("v2 → v3", owner)
        self.assertIn("两个百分点", owner)
        with patch.object(
            project_asof, "_analyse", wraps=project_asof._analyse
        ) as probe:
            redacted = lookup(self.store, _PEER, args, ["p"])
            self.assert_hidden(repr(probe.call_args))
        self.assert_hidden(redacted)
        self.assertNotIn(self.c.decision, redacted)
        self.assertNotIn(self.source, redacted)
        self.assertIn("PT_PUBLIC", redacted)
        self.assertIn("已排除", redacted)
        memory_command(self.c.data, _OWNER, "off")
        self.assert_hidden(lookup(self.store, _OWNER, args, ["p"]))

    def test_fork_retains_history_without_transferring_access(self) -> None:
        """本机存储保留副本，分支会话不能重新使用，父库有效对照仍可见。"""
        child = self.branch()
        items = {r["kind"]: r["id"] for r in self.store.items(child)}
        frozen = self.store.snapshot(child, items["finding"])
        self.assertIn("两个百分点", frozen["evidence"][0]["text"])
        self.assertIn("PT_REASON", self.c.cmd("materials"))
        day = datetime.now(timezone(timedelta(hours=8))).date().isoformat()
        for thread in (_PEER, "kid"):
            material = self.c.cmd("materials", thread)
            self.assertIn("PT_PUBLIC", material)
            self.assert_hidden(material)
            self.assert_hidden(lookup(self.store, thread, f"asof {day}", ["p"]))
        with self.assertRaises(ValueError):
            prepare_question(self.store, "kid", f"{items['decision']} 核实")
        self.assertIn(
            "PT_PUBLIC",
            prepare_question(self.store, "kid", f"{items['constraint']} 核实"),
        )
        self.assertEqual(merge(self.store, _PEER, child)["changes"], [])

    def test_access_change_after_preview_and_resolution(self) -> None:
        """父项目在确认前有新限制，旧确认码和人工解冲突均不能绕过。"""
        parent = self.c.add("failure", "独立现象")
        child = self.branch()
        copy = next(r["id"] for r in self.store.items(child) if r["kind"] == "failure")
        self.store.revise(child, copy, 1, "独立改动", "kid")
        token = merge(self.store, _PEER, child)["token"]
        self.c.cmd(f"link {parent} 1 限定 {self.source} 1 PT_REASON")
        before = self.c.dump()
        for confirm in (None, token):
            with self.assertRaisesRegex(ValueError, "授权"):
                merge(self.store, _PEER, child, confirm)
        with self.assertRaisesRegex(ValueError, "授权"):
            resolve(self.store, "kid", copy, 2, 2, "冲突合成")
        self.assertEqual(self.c.dump(), before)

    def _kid_source(self) -> str:
        """在子项目生成依赖本会话授权的发现。"""
        _, preview = memory_command(self.c.data, "kid", "use 偏好")
        memory_command(self.c.data, "kid", "confirm", preview)
        state = _answer_state()
        pins = explain.profile_request(self.c.data, "kid")[1]
        state["messages"] = [
            {"type": "ai", "data": {"response_metadata": {"note_sources": pins}}}
        ]
        return explain.capture_answer(self.store, "kid", state, "finding", 1)["id"]

    def test_private_source_created_after_fork(self) -> None:
        """父会话无权预览分支专属材料，后续撤回不能解除该限制。"""
        child = self.branch()
        key = self._kid_source()
        linked = self.store.add(child, "decision", "PT_NEW", "kid")["id"]
        self.c.cmd(f"link {linked} 1 支持 {key} 1 PT_REASON", "kid")
        for revoked in (False, True):
            if revoked:
                memory_command(self.c.data, "kid", "off")
            before = self.c.dump()
            with self.assertRaisesRegex(ValueError, "授权"):
                self.c.cmd(f"merge {child}")
            self.assertEqual(self.c.dump(), before)

    def _sensitive_merge(self) -> tuple[str, str]:
        """分支新增决策涉及父项目已改用专属材料的上游项。"""
        parent = self.c.add("failure", "已有现象")
        child = self.branch()
        copy = next(r["id"] for r in self.store.items(child) if r["kind"] == "failure")
        self.c.cmd(f"link {parent} 1 限定 {self.source} 1 PT_REASON")
        key = self.store.add(child, "decision", "新决策", "kid")["id"]
        self.c.cmd(f"link {key} 1 限定 {copy} 1 子理由", "kid")
        preview = merge(self.store, _OWNER, child)
        self.assertIn("PT_REASON", str(preview["materials"]))
        self.assertFalse(preview["conflicts"])
        return child, preview["token"]

    def test_revoke_after_merge_writes(self) -> None:
        """另一连接在关系写入后提交撤权，父项目所有改动均须回滚。"""
        child, token = self._sensitive_merge()
        before = self.c.dump()
        copy = project_branches._copy_relations

        def revoke(*args: Any, **kwargs: Any) -> None:
            copy(*args, **kwargs)
            memory_command(self.c.data, _OWNER, "off")

        with patch.object(project_branches, "_copy_relations", side_effect=revoke):
            with self.assertRaisesRegex(ValueError, "授权"):
                merge(self.store, _OWNER, child, token)
        self.assertEqual(before, self.c.dump())

    def test_revoke_after_resolution_writes(self) -> None:
        """分支人工合成的输入依赖专属材料，追加后撤权不能提交。"""
        parent = self.c.add("failure", "已有现象")
        child = self.branch()
        copy = next(r["id"] for r in self.store.items(child) if r["kind"] == "failure")
        self.c.cmd(f"link {copy} 1 限定 {self._kid_source()} 1 PT_REASON", "kid")
        self.store.revise(self.c.pid, parent, 1, "父项目已修订", _OWNER)
        before = self.c.dump()
        append = self.store._append

        def revoke(*args: Any, **kwargs: Any) -> None:
            append(*args, **kwargs)
            memory_command(self.c.data, "kid", "off")

        with patch.object(self.store, "_append", side_effect=revoke):
            with self.assertRaisesRegex(ValueError, "授权"):
                resolve(self.store, "kid", copy, 2, 2, "合成")
        self.assertEqual(before, self.c.dump())

    def test_merge_commit_holds_grants(self) -> None:
        """在实际 COMMIT 回调中用第二连接争取资料库写锁，提交后可撤权。"""
        child, token = self._sensitive_merge()
        transaction = self.store._transaction
        attempts: list[str] = []

        def trace(sql: str) -> None:
            if sql == "COMMIT":
                path = self.c.data / "user_memory.sqlite3"
                with closing(sqlite3.connect(path, timeout=0)) as other:
                    try:
                        other.execute("BEGIN IMMEDIATE")
                    except sqlite3.OperationalError as exc:
                        attempts.append(str(exc))
                    else:
                        attempts.append("取得写锁")

        @contextmanager
        def probe(*, write: bool = False) -> Iterator[sqlite3.Connection]:
            with transaction(write=write) as db:
                db.set_trace_callback(trace)
                yield db

        with patch.object(self.store, "_transaction", probe):
            self.assertTrue(merge(self.store, _OWNER, child, token)["applied"])
        memory_command(self.c.data, _OWNER, "off")
        self.assertEqual(attempts, ["database is locked"])

    def test_public_merge_does_not_lock_unrelated_grants(self) -> None:
        """无关授权正在更新时，普通材料仍可合并。"""
        child = self.branch()
        self.store.add(child, "failure", "普通记录", "kid")
        token = merge(self.store, _OWNER, child)["token"]
        with closing(sqlite3.connect(self.c.data / "user_memory.sqlite3")) as other:
            other.execute("BEGIN IMMEDIATE")
            self.assertTrue(merge(self.store, _OWNER, child, token)["applied"])

    def test_fork_during_revocation_never_inherits_grants(self) -> None:
        """分叉只存历史，父会话提交撤权时也不向新会话放权。"""
        copy = project_branches._copy_relations

        def revoke(*args: Any, **kwargs: Any) -> None:
            copy(*args, **kwargs)
            memory_command(self.c.data, _OWNER, "off")

        with patch.object(project_branches, "_copy_relations", side_effect=revoke):
            self.branch()
        for thread in (_OWNER, "kid"):
            materials = self.c.cmd("materials", thread)
            self.assert_hidden(materials)
            self.assertIn("PT_PUBLIC", materials)

    def test_detached_private_copy_not_mergeable(self) -> None:
        """仅改动已脱钩的副本，不能靠重复原文绕过原始来源。"""
        self.c.cmd(f"link {self.c.decision} 2 移除 {self.source} 1 另行核对")
        child = self.branch()
        copy = next(r["id"] for r in self.store.items(child) if r["kind"] == "decision")
        self.store.revise(child, copy, 1, "PT_DECISION", "kid")
        before = self.c.dump()
        with self.assertRaisesRegex(ValueError, "授权"):
            merge(self.store, _PEER, child)
        self.assertEqual(self.c.dump(), before)

    def test_private_input_of_revised_capture_hides_first_copy(self) -> None:
        """首版仅间接依赖专属手记，分叉复制两版时不能遗漏第一版。"""
        state = _answer_state()
        state["question"] = prepare_question(
            self.store, _OWNER, f"{self.c.decision} 分析"
        )
        key = explain.capture_answer(self.store, _OWNER, state, "hypothesis", 1)["id"]
        self.store.revise(self.c.pid, key, 1, "PT_NEW", _OWNER)
        child = self.branch()
        copy = next(
            r["id"] for r in self.store.items(child) if r["kind"] == "hypothesis"
        )
        with self.store._transaction() as db:
            register_snapshot_access(db, self.c.data, "kid")
            hidden = blocked_versions(db, child)
        self.assertIn((copy, 1), hidden)
        self.assertIn((copy, 2), hidden)

    def test_detached_non_private_history_is_opaque(self) -> None:
        """有权复制的普通待复核记录在合并前后都不展开。"""
        child = self.branch()
        source = explain.capture_answer(
            self.store, "kid", _answer_state(), "finding", 1
        )["id"]
        key = self.store.add(child, "decision", "PT_DETACHED", "kid")["id"]
        self.c.cmd(f"link {key} 1 支持 {source} 1 待确认", "kid")
        self.c.cmd(f"link {key} 2 移除 {source} 1 待修改", "kid")
        preview = merge(self.store, _PEER, child)
        self.assertNotIn("PT_DETACHED", str(preview))
        confirm = merge(self.store, _PEER, child, preview["token"])
        self.assertTrue(confirm["applied"])
        self.assertNotIn("PT_DETACHED", str(confirm))
        self.assertNotIn("PT_DETACHED", project_command(self.store, _PEER, "materials"))
