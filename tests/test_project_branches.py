"""在独立项目库中验证历史分支、预览确认及失败恢复。"""

from __future__ import annotations

import sqlite3
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from papertrail.config import ROOT
from papertrail.project_branches import fork, merge, resolve
from papertrail.project_capture import capture_answer
from papertrail.project_commands import project_command
from papertrail.projects import ProjectStore
from tests.test_project_capture import _answer_state


class ProjectBranchTests(unittest.TestCase):
    """使用两个独立会话探索同一个问题，第三方会话不得代为合并。"""

    def setUp(self) -> None:
        """创建仅包含一条问题的临时父项目。"""
        temp = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "projects.sqlite3"
        self.store = ProjectStore(self.path)
        self.parent = self.store.create("主线", thread_id="main")["id"]
        self.key = self.store.add(self.parent, "question", "初始问题", "main")["id"]

    def _fork(self, through: int = 1) -> str:
        """从指定时点创建绑定独立会话的分支。"""
        return fork(self.store, "child", self.parent, through, "探索")["id"]

    def test_terminal_round_trip(self) -> None:
        """确认码来自预览，双方修改时需先在分支手动解决冲突。"""
        store = self.store
        project_command(store, "child", f"fork {self.parent} 1 独立验证")
        branch = store.current("child")["id"]
        key = store.items(branch)[0]["id"]
        project_command(store, "child", f"revise {key} 1 分支结论")
        project_command(store, "main", f"revise {self.key} 1 主线结论")
        command = f"merge {branch}"
        self.assertIn("冲突", project_command(store, "main", command))
        project_command(store, "child", f"resolve {key} 2 2 修正结论")
        preview = project_command(store, "main", command)
        self.assertIn("修正结论", preview)
        token = preview.split()[-1]
        self.assertIn("已合并", project_command(store, "main", f"{command} {token}"))
        self.assertEqual(store.items(self.parent)[0]["text"], "修正结论")
        self.assertIn("暂无待合并", project_command(store, "main", command))

    def test_historical_fork_copies_visible_versions_and_evidence(self) -> None:
        """历史时点不包含后续修改，条目重新编号但保留原始证据。"""
        store = self.store
        store.revise(self.parent, self.key, 1, "时点内版本", "main")
        captured = capture_answer(store, "main", _answer_state(), "finding", 1)
        store.revise(self.parent, self.key, 2, "之后的修改", "main")
        store.add(self.parent, "decision", "之后的决策", "main")
        branch = self._fork(3)
        self.assertNotEqual(branch, self.parent)
        self.assertEqual(store.current("child")["id"], branch)
        rows = store.items(branch)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["version"] == 1 for row in rows))
        self.assertFalse({self.key, captured["id"]} & {row["id"] for row in rows})
        by_kind = {row["kind"]: row for row in rows}
        self.assertEqual(by_kind["question"]["text"], "时点内版本")
        snapshot = store.snapshot(branch, by_kind["finding"]["id"])
        original = store.snapshot(self.parent, captured["id"])
        self.assertEqual(snapshot["evidence"], original["evidence"])
        self.assertEqual(snapshot["payload"], original["payload"])
        self.assertEqual(len(store.timeline(self.parent)), 5)

    def test_parent_retired_after_preview_rejects_old_token(self) -> None:
        """停用不改变版本号，仍应使合并预览和旧确认失效。"""
        branch = self._fork()
        key = self.store.items(branch)[0]["id"]
        self.store.revise(branch, key, 1, "分支修改", "child")
        token = merge(self.store, "main", branch)["token"]
        project_command(self.store, "main", f"retire {self.key} 1 不再使用")
        reopened = ProjectStore(self.path)
        for code in (None, token):
            with self.subTest(token=code), self.assertRaisesRegex(ValueError, "已停用"):
                merge(reopened, "main", branch, code)
        self.assertEqual(len(reopened.timeline(self.parent)), 1)
        self.assertIn("已停用", project_command(reopened, "main", "status"))

    def test_branch_retirement_prevents_partial_merge(self) -> None:
        """待合并的分支新条目已停用时，其他修改也不得部分写入。"""
        branch = self._fork()
        key = self.store.items(branch)[0]["id"]
        self.store.revise(branch, key, 1, "分支修改", "child")
        extra = self.store.add(branch, "decision", "放弃的方案", "child")
        token = merge(self.store, "main", branch)["token"]
        project_command(self.store, "child", f"retire {extra['id']} 1 方向有误")
        for code in (None, token):
            with self.subTest(token=code), self.assertRaisesRegex(ValueError, "已停用"):
                merge(self.store, "main", branch, code)
        self.assertEqual(len(self.store.timeline(self.parent)), 1)
        self.assertEqual(self.store.items(self.parent)[0]["text"], "初始问题")

    def test_cannot_resolve_retired_revision(self) -> None:
        """分支停用后不能通过冲突解决隐式生成可合并的新版本。"""
        branch = self._fork()
        key = self.store.items(branch)[0]["id"]
        self.store.revise(branch, key, 1, "分支修改", "child")
        self.store.revise(self.parent, self.key, 1, "主线修改", "main")
        project_command(self.store, "child", f"retire {key} 2 内容无效")
        with self.assertRaisesRegex(ValueError, "已停用"):
            resolve(self.store, "child", key, 2, 2, "隐式恢复")
        self.assertEqual(len(self.store.timeline(branch)), 2)

    def test_fork_never_labels_mapped_revision_as_original(self) -> None:
        """派生时只复制了新版来源，旧版判断不能引用新版正文冒充原文。"""
        store = self.store
        decision = store.add(self.parent, "decision", "研究选择", "main")["id"]
        project_command(store, "main", f"link {decision} 1 支持 {self.key} 1 初期依据")
        store.revise(self.parent, self.key, 1, "内容相反的新版", "main")
        branch = self._fork(4)
        mapped = {row["kind"]: row["id"] for row in store.items(branch)}
        key = mapped["decision"]
        source = mapped["question"]
        basis = project_command(store, "child", f"basis {key}")
        self.assertIn("跨分支待确认", basis)
        self.assertIn("原文不可移植", basis)
        self.assertIn(source, basis)
        self.assertNotIn("内容相反的新版", basis)
        self.assertNotIn(self.key, basis)
        self.assertIn(
            "原文：初始问题", project_command(store, "main", f"basis {decision}")
        )
        project_command(store, "child", f"link {key} 1 反驳 {source} 1 已核对新版")
        self.assertIn(
            "原文：内容相反的新版", project_command(store, "child", f"basis {key}")
        )
        history = project_command(store, "child", f"basis {key} 1")
        self.assertIn("原文不可移植", history)
        self.assertNotIn("内容相反的新版", history)

    def test_invalid_fork_never_creates_orphan(self) -> None:
        """非法历史时点、已绑定会话或重名均不改变原归属。"""
        for thread, through, name in (
            ("child", 0, "不存在"),
            ("child", 2, "未来"),
            ("main", 1, "改绑"),
            ("child", 1, "主线"),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                fork(self.store, thread, self.parent, through, name)
        self.assertIsNone(self.store.current("child"))
        self.assertEqual(self.store.current("main")["id"], self.parent)
        self.assertEqual(len(self.store.list_projects()), 1)

    def test_preview_and_confirmation_do_not_duplicate(self) -> None:
        """预览只读，确认后旧条目追加一版，新摘录携带来源且重试不重复。"""
        store = self.store
        branch = self._fork()
        key = store.items(branch)[0]["id"]
        store.revise(branch, key, 1, "分支修改", "child")
        item = capture_answer(store, "child", _answer_state(), "finding", 1)
        preview = merge(store, "main", branch)
        self.assertFalse(preview["applied"])
        self.assertEqual(preview["conflicts"], [])
        self.assertEqual(len(preview["changes"]), 2)
        self.assertEqual(len(store.timeline(self.parent)), 1)
        token = preview["token"]
        self.assertTrue(token)
        result = merge(store, "main", branch, token)
        self.assertTrue(result["applied"])
        self.assertEqual(store.history(self.parent, self.key)[-1]["text"], "分支修改")
        self.assertEqual(len(store.timeline(self.parent)), 3)
        new = next(row for row in store.items(self.parent) if row["kind"] == "finding")
        self.assertEqual(
            store.snapshot(self.parent, new["id"])["evidence"],
            store.snapshot(branch, item["id"])["evidence"],
        )
        before = store.timeline(self.parent)
        try:
            merge(ProjectStore(self.path), "main", branch, token)
        except ValueError:
            pass
        self.assertEqual(store.timeline(self.parent), before)

    def test_conflict_blocks_all_writes(self) -> None:
        """双方修改同一条目时，分支独有的新增项也不能被部分提交。"""
        store = self.store
        branch = self._fork()
        store.revise(branch, store.items(branch)[0]["id"], 1, "方向甲", "child")
        store.add(branch, "decision", "附加决策", "child")
        store.revise(self.parent, self.key, 1, "方向乙", "main")
        before = store.timeline(self.parent)
        preview = merge(store, "main", branch)
        self.assertTrue(preview["conflicts"])
        with self.assertRaises(ValueError):
            merge(store, "main", branch, preview["token"])
        self.assertEqual(store.timeline(self.parent), before)

    def test_stale_or_unauthorized_confirmation(self) -> None:
        """确认令牌不能跨项目使用，也不能确认预览后新增的分支内容。"""
        store = self.store
        branch = self._fork()
        other = store.create("旁观", thread_id="other")["id"]
        store.add(branch, "decision", "原决策", "child")
        token = merge(store, "main", branch)["token"]
        for thread in ("other", "unbound", "child"):
            with self.subTest(thread=thread), self.assertRaises(ValueError):
                merge(store, thread, branch, token)
        store.add(branch, "decision", "后续决策", "child")
        with self.assertRaises(ValueError):
            merge(store, "main", branch, token)
        self.assertEqual(len(store.timeline(self.parent)), 1)
        self.assertEqual(store.items(other), [])

    def test_resolution_checks_both_versions_and_requires_confirmation(self) -> None:
        """仅分支会话可解决当前冲突，人工合成后父项目仍需确认。"""
        store = self.store
        branch = self._fork()
        key = store.items(branch)[0]["id"]
        store.revise(branch, key, 1, "新假设", "child")
        store.revise(self.parent, self.key, 1, "新约束", "main")
        invalid = (("main", 2, 2), ("child", 1, 2), ("child", 2, 1))
        for thread, child, parent in invalid:
            with self.assertRaises(ValueError):
                resolve(store, thread, key, child, parent, "错误合成")
        resolve(store, "child", key, 2, 2, "带约束的假设")
        self.assertEqual(store.items(self.parent)[0]["text"], "新约束")
        preview = merge(store, "main", branch)
        self.assertFalse(preview["conflicts"])
        merge(store, "main", branch, preview["token"])
        self.assertEqual(store.items(self.parent)[0]["text"], "带约束的假设")
        self.assertEqual(merge(store, "main", branch)["changes"], [])

    def test_mid_merge_failure_rolls_back_and_can_retry(self) -> None:
        """在第二次写入时模拟 SQLite 故障，验证事务回滚后可再次合并。"""
        store = self.store
        branch = self._fork()
        for text in ("第一次", "第二次"):
            store.add(branch, "decision", text, "child")
        token = merge(store, "main", branch)["token"]
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript(
                """
                CREATE TRIGGER reject_second BEFORE INSERT ON item_revisions
                WHEN NEW.project_id = (SELECT id FROM projects WHERE name = '主线')
                  AND (SELECT COUNT(*) FROM item_revisions
                       WHERE project_id = NEW.project_id) >= 2
                BEGIN
                    SELECT RAISE(ABORT, 'injected failure');
                END;
                """
            )
            with self.assertRaises((sqlite3.Error, ValueError)):
                merge(store, "main", branch, token)
            self.assertEqual(len(store.timeline(self.parent)), 1)
            count = db.execute(
                "SELECT COUNT(*) FROM research_items WHERE project_id=?",
                (self.parent,),
            ).fetchone()[0]
            self.assertEqual(count, 1)
            db.execute("DROP TRIGGER reject_second")
        reopened = ProjectStore(self.path)
        fresh = merge(reopened, "main", branch)
        merge(reopened, "main", branch, fresh["token"])
        self.assertEqual(len(reopened.timeline(self.parent)), 3)

    def test_concurrent_confirmations_apply_once(self) -> None:
        """两个独立连接同时确认同一预览，主线只增加一条决策。"""
        branch = self._fork()
        self.store.add(branch, "decision", "唯一决策", "child")
        token = merge(self.store, "main", branch)["token"]
        start = threading.Barrier(2, timeout=10)

        def confirm() -> bool:
            store = ProjectStore(self.path)
            start.wait()
            try:
                return merge(store, "main", branch, token)["applied"]
            except ValueError:
                return False

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(confirm) for _ in range(2)]
            applied = [future.result() for future in futures]
        self.assertTrue(any(applied))
        events = ProjectStore(self.path).timeline(self.parent)
        self.assertCountEqual([row["text"] for row in events], ["初始问题", "唯一决策"])
