"""验证版本影响、隔离、失效传播及重新核准的实际边界。"""

from __future__ import annotations

import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from papertrail.config import ROOT
from papertrail.project_branches import fork, merge
from papertrail.project_commands import project_command
from papertrail.project_memory import note_prompt
from papertrail.projects import ProjectStore


class ClaimDependenciesTests(unittest.TestCase):
    """同一项目多会话，另设一个内容相同的独立项目。"""

    def setUp(self) -> None:
        """准备两个支持实验、一个反例、失败记录和下游决策。"""
        temp = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "projects.sqlite3"
        self.store = ProjectStore(self.path)
        self.pid = self.store.create("研究", thread_id="a")["id"]
        self.store.bind("b", self.pid)
        other = self.store.create("外部", thread_id="foreign")["id"]
        self.foreign = self.store.add(other, "experiment", "类别对齐", "foreign")["id"]
        self.first = self.add("experiment", "原划分少数类下降13点")
        self.second = self.add("experiment", "另一划分下降5点")
        self.counter = self.add("experiment", "类别权重打开后提高1点")
        self.failure = self.add("failure", "类别对齐损害尾类 PT_DEP_FAIL")
        self.decision = self.add("decision", "暂停类别对齐 PT_DEP_DECISION")
        self.separate = self.add("decision", "预算调整 PT_INDEPENDENT")

    def add(self, kind: str, text: str) -> str:
        """只用项目接口写入合成记录。"""
        return self.store.add(self.pid, kind, text, "a")["id"]

    def cmd(self, request: str, thread: str = "a") -> str:
        """模拟终端在对应会话执行命令。"""
        return project_command(self.store, thread, request)

    def chain(self) -> None:
        """建立两级依赖，旧版和相反意见均应可查。"""
        self.cmd(f"link {self.failure} 1 支持 {self.first} 1 原划分")
        self.cmd(f"link {self.failure} v2 支持 {self.second} v1 独立重跑")
        self.cmd(f"link {self.failure} 3 反驳 {self.counter} 1 有类别约束的例外")
        self.cmd(f"link {self.decision} 1 限定 {self.failure} 4 无类别约束才适用")

    def test_retired_support_preserves_counterexample_and_blocks_descendants(
        self,
    ) -> None:
        """撤回一个依据，只暂停相关链，不能删掉其他支持、反例或历史。"""
        self.chain()
        self.assertEqual(self.cmd("pending"), "暂无待复核判断。")
        self.assertIn("PT_DEP_FAIL", self.cmd("recall 类别对齐", "b"))
        self.cmd(f"retire {self.first} 1 划分有误", "b")
        self.store = ProjectStore(self.path)
        affected = self.cmd(f"impact {self.first}")
        self.assertEqual(affected.count("[待复核]"), 2)
        self.assertIn(self.decision, affected)
        self.assertNotIn(self.separate, affected)
        self.assertIn("上游待复核", self.cmd(f"basis {self.decision}"))
        body = self.cmd(f"basis {self.failure}")
        self.assertEqual(body.count("[支持]"), 2)
        self.assertIn("来源已停用", body)
        self.assertIn(f"[支持] {self.second} v1 · 版本相符", body)
        self.assertIn(f"[反驳] {self.counter} v1 · 版本相符", body)
        self.assertIn("PT_INDEPENDENT", self.cmd("overview"))
        self.assertNotIn("PT_DEP", self.cmd("overview"))
        self.assertFalse(
            note_prompt(self.store, "b", "想再试试类别对齐", automatic=True)
        )
        with self.assertRaises(ValueError):
            self.cmd(f"ask {self.decision} 为什么")
        self.cmd(f"link {self.failure} 4 移除 {self.first} 1 排除错误划分")
        self.assertNotIn("PT_DEP_FAIL", self.cmd("pending"))
        self.assertIn("PT_DEP_DECISION", self.cmd("pending"))
        self.assertIn("原划分少数类下降13点", self.cmd(f"basis {self.failure} 4"))
        self.cmd(f"link {self.decision} 2 限定 {self.failure} 5 已复核剩余两条")
        self.assertNotIn("PT_DEP", self.cmd("pending"))
        self.assertIn("PT_DEP_DECISION", self.cmd("recall 类别对齐", "b"))

    def test_revision_cannot_silently_discard_dependencies(self) -> None:
        """即使手工修订了判断，仍须重新检查变更的来源，未确认新版不自动进入。"""
        self.chain()
        outcome = self.cmd(f"revise {self.first} 1 PT_CHANGED")
        self.assertIn(self.decision, outcome)
        self.cmd(f"revise {self.failure} 4 PT_EDIT")
        self.assertIn("PT_EDIT", self.cmd("pending"))
        basis = self.cmd(f"basis {self.failure}")
        self.assertIn("原划分少数类下降13点", basis)
        self.assertNotIn("PT_CHANGED", basis)
        with self.assertRaises(ValueError):
            self.cmd(f"link {self.decision} 2 限定 {self.failure} 5 跳过上游")
        self.cmd(f"link {self.failure} 5 支持 {self.first} 2 更正后复查")
        self.assertIn("PT_CHANGED", self.cmd(f"basis {self.failure}"))
        self.assertNotIn("PT_EDIT", self.cmd("pending"))
        self.assertIn("PT_DEP_DECISION", self.cmd("pending"))

    def test_reject_cross_project_cycles_and_obsolete_versions(self) -> None:
        """拒绝过期编号、循环引用、重复写入及越项目读取。"""
        self.chain()
        before = self.store.timeline(self.pid)
        for request in (
            f"link {self.failure} 4 支持 {self.foreign} 1 跨项目",
            f"link {self.failure} 4 支持 {self.failure} 4 自环",
            f"link {self.failure} 4 支持 {self.decision} 2 形成依赖环",
            f"link {self.failure} 3 支持 {self.first} 1 过期",
            f"link {self.failure} 4 支持 {self.first} 1 原划分",
            f"link {self.failure} 4 移除 {self.first} 9 不存在",
            f"link {self.failure} 4 支持 {self.first} 99 未来版本",
            f"impact {self.foreign}",
            f"basis {self.foreign}",
        ):
            with self.subTest(request=request), self.assertRaises(ValueError):
                self.cmd(request)
        self.assertEqual(before, self.store.timeline(self.pid))
        self.assertEqual(self.cmd("pending", "foreign"), "暂无待复核判断。")

    def test_concurrent_link_has_one_winner(self) -> None:
        """两个会话同时以同一判断版本写入，只保留一个胜者。"""

        def write(source: str) -> bool:
            """用独立事务竞争同一目标版本。"""
            try:
                self.cmd(f"link {self.failure} 1 支持 {source} 1 并发")
            except ValueError as error:
                self.assertIn("版本冲突", str(error))
                return False
            return True

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sum(pool.map(write, [self.first, self.second])), 1)
        self.assertEqual(self.cmd(f"basis {self.failure}").count("[支持]"), 1)

    def test_merge_with_removed_link_requires_parent_review(self) -> None:
        """父项目不能因分支移除了旧依据而静默沿用它。"""
        self.cmd(f"link {self.failure} 1 支持 {self.first} 1 原始")
        branch = fork(
            self.store, "new", self.pid, len(self.store.timeline(self.pid)), "分支"
        )
        copied = {row["text"]: row["id"] for row in self.store.items(branch["id"])}
        failure = copied["类别对齐损害尾类 PT_DEP_FAIL"]
        source = copied["原划分少数类下降13点"]
        self.cmd(f"link {failure} 1 移除 {source} 1 放弃这条依据", "new")
        plan = merge(self.store, "a", branch["id"])
        merge(self.store, "a", branch["id"], plan["token"])
        self.assertIn(self.failure, self.cmd("pending"))
        self.assertIn("跨分支待确认", self.cmd(f"basis {self.failure}"))

    def test_cycle_from_independent_branches_rolls_back_merge(self) -> None:
        """两边独立添加相反方向的关联时，合并整体回滚。"""
        branch = fork(
            self.store, "new", self.pid, len(self.store.timeline(self.pid)), "分支"
        )
        copied = {row["text"]: row["id"] for row in self.store.items(branch["id"])}
        failure = copied["类别对齐损害尾类 PT_DEP_FAIL"]
        decision = copied["暂停类别对齐 PT_DEP_DECISION"]
        self.cmd(f"link {self.failure} 1 支持 {self.decision} 1 父判断")
        self.cmd(f"link {decision} 1 支持 {failure} 1 子判断", "new")
        plan = merge(self.store, "a", branch["id"])
        before = self.store.timeline(self.pid)
        with self.assertRaisesRegex(ValueError, "循环"):
            merge(self.store, "a", branch["id"], plan["token"])
        self.assertEqual(before, self.store.timeline(self.pid))

    def test_fork_and_merge_do_not_silently_reapprove(self) -> None:
        """跨分支的编号映射完成后，重新核准前不得复用。"""
        self.cmd(f"link {self.failure} 1 支持 {self.first} 1 原始")
        branch = fork(
            self.store, "new", self.pid, len(self.store.timeline(self.pid)), "分支"
        )
        copied = {row["text"]: row["id"] for row in self.store.items(branch["id"])}
        failure = copied["类别对齐损害尾类 PT_DEP_FAIL"]
        source = copied["原划分少数类下降13点"]
        self.assertIn(failure, self.cmd("pending", "new"))
        self.assertIn(source, self.cmd(f"basis {failure}", "new"))
        self.assertNotIn(self.first, self.cmd(f"basis {failure}", "new"))
        self.cmd(f"link {failure} 1 支持 {source} 1 确认分支", "new")
        self.assertNotIn(failure, self.cmd("pending", "new"))
        plan = merge(self.store, "a", branch["id"])
        merge(self.store, "a", branch["id"], plan["token"])
        self.assertIn(self.failure, self.cmd("pending"))
        self.assertIn("跨分支待确认", self.cmd(f"basis {self.failure}"))
        self.assertIn(self.first, self.cmd(f"basis {self.failure}"))
