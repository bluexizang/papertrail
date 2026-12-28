"""在临时项目中验证批量来源核验、旧库只读路径和授权隔离。"""

from __future__ import annotations

import json
import sqlite3
import statistics
import time
import unittest
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

from papertrail import project_visibility as visibility
from papertrail.project_capture import capture_answer
from papertrail.project_claims import claim_command
from papertrail.project_memory import note_prompt
from papertrail.projects import ProjectStore
from papertrail.user_memory import memory_command
from tests.test_project_capture import _answer_state


def measure_visibility(size: int, mixed: bool) -> dict[str, float]:
    """手动复测，耗时不作为回归断言。

    Parameters
    ----------
    size
        合成项目总条目数，取 100、500 或 1000。
    mixed
        是否插入模型来源、依赖关系和失效授权。

    Returns
    -------
    dict
        预热一次后五次耗时的中位数，单位为毫秒。
    """
    if size not in (100, 500, 1000):
        raise ValueError("实验只支持 100、500、1000 条记录。")
    results: dict[str, float] = {}

    def measure(name: str, action: Callable[[], Any]) -> Any:
        """每次执行必须得到一致的内容。"""
        expected = action()
        elapsed = []
        for _ in range(5):
            start = time.perf_counter()
            result = action()
            elapsed.append(1000 * (time.perf_counter() - start))
            assert result == expected
        results[name] = round(statistics.median(elapsed), 2)
        return expected

    with TemporaryDirectory() as temp:
        store = ProjectStore(Path(temp) / "projects.sqlite3")
        with store._transaction(write=True) as db:
            db.execute("INSERT INTO projects VALUES ('p','synthetic')")
            db.execute(
                "INSERT INTO project_threads(thread_id,project_id) VALUES ('t','p')"
            )
            for i in range(size):
                key = f"{i:012x}"
                snapshot = mixed and i % 10 == 0
                db.execute(
                    "INSERT INTO research_items VALUES (?,'p',?)",
                    (key, "finding" if snapshot else "decision"),
                )
                for version in range(1, 2 + int(i % 20 == 1)):
                    db.execute(
                        "INSERT INTO item_revisions"
                        "(project_id,id,version,text,thread_id)"
                        " VALUES ('p',?,?,?,'t')",
                        (key, version, f"note {i}"),
                    )
                    if mixed and i % 10 == 1:
                        db.execute(
                            "INSERT INTO claim_links "
                            "VALUES ('p',?,?,?,1,'支持','test',0,0)",
                            (key, version, f"{i - 1:012x}"),
                        )
                if snapshot:
                    db.execute(
                        "INSERT INTO item_snapshots "
                        "VALUES (?,'p','t','s',?,?,'finding',1,?)",
                        (
                            key,
                            "turn" + key,
                            "call" + key,
                            json.dumps(
                                {"data": key + "A" * 16000}, separators=(",", ":")
                            ),
                        ),
                    )
                    db.execute(
                        "INSERT INTO snapshot_access VALUES (?,?)",
                        (key, "[]" if i % 20 == 0 else '["inactive"]'),
                    )
        with store._transaction() as db:
            sql = "SELECT count(*) FROM pending_claims WHERE project_id='p'"
            count = measure("pending", lambda: db.execute(sql).fetchone()[0])
            assert count == (size // 10 if mixed else 0)
        prompt = measure(
            "prompt", lambda: note_prompt(store, "t", "Q", key=f"{size - 1:012x}")
        )
        refs = {
            f"{visibility._PIN}{size - i:012x}@1"
            for i in range(1, 41)
            if i % 10 not in (0, 9)
        }
        single = measure("one", lambda: visibility._blocked(store.path, "t", {prompt}))
        batch = measure("batch", lambda: visibility._blocked(store.path, "t", refs))
        assert not single and not batch and len(refs) == 32
    return results


class VisibilityBatchTests(unittest.TestCase):
    """真实 SQLite 临时库，禁止模型和网络请求。"""

    def setUp(self) -> None:
        """创建共享项目、两个会话和不依赖任何授权的手记。"""
        offline = patch("socket.socket.connect", side_effect=AssertionError("禁止外联"))
        offline.start()
        self.addCleanup(offline.stop)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "projects.sqlite3"
        self.store = ProjectStore(self.path)
        self.project = self.store.create("合成", thread_id="a")["id"]
        self.store.bind("b", self.project)
        self.safe = self.store.add(self.project, "goal", "合成目标", "a")["id"]
        self.prompt = note_prompt(self.store, "a", "查询", key=self.safe)
        self.pin = f"{visibility._PIN}{self.safe}@1"

    def personal(self) -> str:
        """将一条手写决策关联到使用当前会话资料生成的合成发现。"""
        data = self.path.parent
        memory_command(data, "a", "set 偏好 PT_SYNTHETIC")
        _, preview = memory_command(data, "a", "use 偏好")
        memory_command(data, "a", "confirm", preview)
        state = _answer_state()
        state["messages"] = [
            {
                "type": "ai",
                "data": {
                    "response_metadata": {
                        "note_sources": visibility.profile_request(data, "a")[1]
                    }
                },
            }
        ]
        source = capture_answer(self.store, "a", state, "finding", 1)["id"]
        key = self.store.add(self.project, "decision", "派生判断", "a")["id"]
        claim_command(self.store, "a", "link", f"{key} 1 支持 {source} 1 合成关系")
        return key

    def test_single_expansion_per_read_transaction(self) -> None:
        """一批 32 个版本和一条完整手记只查一次待复核视图。"""
        refs = {self.prompt}
        for i in range(32):
            key = self.store.add(self.project, "decision", f"手记{i}", "a")["id"]
            refs.add(f"{visibility._PIN}{key}@1")
        statements: list[str] = []
        connect = sqlite3.connect

        def observe(database: str, **kwargs: Any) -> sqlite3.Connection:
            self.assertTrue(database.endswith("?mode=ro"))
            db = connect(database, **kwargs)
            db.set_trace_callback(statements.append)
            return db

        with patch.object(sqlite3, "connect", observe):
            self.assertEqual(visibility._blocked(self.path, "a", refs), set())
        queries = [sql for sql in statements if "FROM pending_claims" in sql]
        self.assertEqual(len(queries), 1)
        self.assertIn("BEGIN", statements)
        self.assertIn("PRAGMA temp_store=MEMORY", statements)

    def test_refresh_after_revocation_and_thread_switch(self) -> None:
        """同一批输入在不同会话、授权撤回后均重新判定。"""
        key = self.personal()
        sensitive = {
            f"{visibility._PIN}{key}@2",
            note_prompt(self.store, "a", "查询", key=key),
        }
        refs = {self.prompt, self.pin} | sensitive
        self.assertEqual(visibility._blocked(self.path, "a", refs), set())
        self.assertEqual(visibility._blocked(self.path, "b", refs), sensitive)
        memory_command(self.path.parent, "a", "off")
        self.assertEqual(visibility._blocked(self.path, "a", refs), sensitive)
        with self.assertRaisesRegex(ValueError, "无法核验"):
            visibility.check_dependencies(self.path.parent, "a", sorted(refs))

    def test_writer_between_checks(self) -> None:
        """读取中途另一个连接提交修订，同批读同一快照，下批拒绝旧版本。"""
        current = visibility._current
        calls = 0

        def revise(*args: Any) -> bool:
            nonlocal calls
            calls += 1
            if calls == 2:
                self.store.revise(self.project, self.safe, 1, "新目标", "b")
            return current(*args)

        refs = {self.prompt, self.pin}
        with patch.object(visibility, "_current", revise):
            self.assertEqual(visibility._blocked(self.path, "a", refs), set())
        self.assertEqual(calls, 2)
        self.assertEqual(visibility._blocked(self.path, "a", refs), refs)

    def test_legacy_read_does_not_install_index_or_views(self) -> None:
        """缺少新视图和索引时只在连接内兼容；主动重开项目后才持久化。"""
        key = self.personal()
        pin = f"{visibility._PIN}{key}@2"
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript("""
                DROP INDEX snapshot_copy_lookup;
                DROP VIEW pending_claims;
                DROP VIEW detached_claims;
                DROP VIEW detached_claim_revisions;
                DROP TABLE detached_claim_copies;
                CREATE VIEW pending_claims AS
                WITH RECURSIVE affected(project_id,id) AS (
                    SELECT project_id,target FROM current_claim_links
                        WHERE problem IS NOT NULL
                    UNION SELECT project_id,item_id FROM blocked_snapshots
                    UNION SELECT l.project_id,l.target FROM current_claim_links l
                        JOIN affected a ON a.id=l.source AND a.project_id=l.project_id
                ) SELECT project_id,id FROM affected;
            """)
        before = self.path.read_bytes()
        refs = {pin, self.prompt, self.pin}
        self.assertEqual(visibility._blocked(self.path, "b", refs), {pin})
        self.assertEqual(visibility._blocked(self.path, "a", refs), set())
        self.assertEqual(self.path.read_bytes(), before)
        with ProjectStore(self.path)._transaction() as db:
            columns = [
                r[2] for r in db.execute("PRAGMA index_info(snapshot_copy_lookup)")
            ]
            self.assertEqual(columns, ["tool_call_id", "turn_id", "scope_id"])
        self.assertEqual(visibility._blocked(self.path, "b", refs), {pin})

    def test_bad_reference_does_not_hide_valid_siblings(self) -> None:
        """拒绝含糊的版本号、伪造字段和截断的完整手记。"""
        head, raw, tail = self.prompt.split("\n")
        line = json.loads(raw)
        invalid = {self.pin + suffix for suffix in (".0", "e0", " ", "@1", "0" * 30)}
        invalid.add(head + "\n{\n" + tail)
        for key, value in (("条目", []), ("版本", True), ("正文", "替换"), ("类型", 1)):
            invalid.add("\n".join([head, json.dumps({**line, key: value}), tail]))
        refs = invalid | {self.pin, self.prompt}
        self.assertEqual(visibility._blocked(self.path, "a", refs), invalid)

    def test_failed_expansion_blocks_project_only(self) -> None:
        """视图故障时拒绝项目来源，独立核验成功的用户资料仍可用。"""
        self.personal()
        profile = set(visibility.profile_request(self.path.parent, "a")[1])
        self.assertTrue(profile)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DROP VIEW pending_claims")
        project = {self.prompt, self.pin}
        self.assertEqual(
            visibility._blocked(self.path, "a", project | profile), project
        )
