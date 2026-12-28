"""在临时项目中检查分支映射、历史切片和旧库只读入口的来源限制。"""

from __future__ import annotations

import json
import sqlite3
import unittest
from contextlib import closing
from unittest.mock import patch

from langchain_core.messages import AIMessage

from papertrail.config import Settings
from papertrail.project_branches import fork
from papertrail.project_lookup import _save
from papertrail.project_memory import NOTE_HEADER
from papertrail.projects import ProjectStore
from papertrail.runtime import run_question
from tests import test_project_detached as detached
from tests import test_project_memory as memory
from tests.test_harness import ScriptedModel

_CHILD = "按旧判断执行 PT_CHILD"
_CLEAN = "独立依据 PT_SAFE"


class CopyLineageTests(unittest.IsolatedAsyncioTestCase):
    """从真实采纳记录出发，不读取个人库或调用外部服务。"""

    def setUp(self) -> None:
        """在甲项目生成原手记、模型发现和绑定该发现的决策。"""
        self.c = detached.DetachedClaimTests()
        with patch.object(self.c, "addCleanup", self.addCleanup):
            self.c.setUp()
        self.store = self.c.store
        self.project = self.c.project
        for guard in (
            patch("socket.socket.connect", side_effect=AssertionError("禁止外联")),
            patch("papertrail.project_recall.semantic_scores", return_value=None),
        ):
            guard.start()
            self.addCleanup(guard.stop)

    def branch(self, through: int | None = None) -> dict[str, str]:
        """以同一时间点创建子分支，按合成正文定位新编号。"""
        end = through or len(self.store.timeline(self.project))
        self.branch_id = fork(self.store, "child", self.project, end, "副本")["id"]
        return {row["text"]: row["id"] for row in self.store.items(self.branch_id)}

    def legacy(self) -> None:
        """仅在测试库复原引入解除标记之前的视图和表，保留分支映射。"""
        with closing(sqlite3.connect(self.c.path)) as db, db:
            db.executescript("""
                DROP VIEW pending_claims;
                DROP VIEW IF EXISTS detached_claims;
                DROP VIEW IF EXISTS detached_claim_revisions;
                DROP TABLE IF EXISTS detached_claim_copies;
                CREATE VIEW pending_claims AS
                WITH RECURSIVE affected(project_id,id) AS (
                    SELECT project_id,target FROM current_claim_links
                        WHERE problem IS NOT NULL
                    UNION SELECT project_id,item_id FROM blocked_snapshots
                    UNION SELECT l.project_id,l.target FROM current_claim_links l
                        JOIN affected a ON a.id=l.source AND a.project_id=l.project_id
                ) SELECT project_id,id FROM affected;
            """)

    def test_fork_before_first_link(self) -> None:
        """后来的关联不应回溯改变初次关联之前的独立正文。"""
        before = next(
            r["sequence"]
            for r in self.store.timeline(self.project)
            if r["id"] == self.c.decision and r["version"] == 1
        )
        key = self.branch(before)[detached._BODY]
        self.assertIn(detached._BODY, self.c.ask(key, "child"))
        self.assertIn("可预览", self.c.cmd("explain " + key, "child"))

    def test_manual_excerpt_survives_copy_and_removal(self) -> None:
        """手工摘录经复制后仍属手工来源，移除它不应产生模型依赖。"""
        text = "手工判断"
        entry = self.store.snapshot(self.project, self.c.source)["evidence"][0]
        _save(self.store, self.project, "a", entry, "结果", entry["text"], "fixture")
        source = next(
            row
            for row in self.store.items(self.project)
            if row["text"].startswith("原文摘录")
        )
        choice = self.c.add(text)
        self.c.cmd(f"link {choice} 1 支持 {source['id']} 1 摘录")
        items = self.branch()
        self.c.cmd(f"link {choice} 2 移除 {source['id']} 1 解除")
        self.c.cmd(f"link {items[text]} 1 移除 {items[source['text']]} 1 解除", "child")
        self.assertIn(text, self.c.ask(choice))
        self.assertIn(text, self.c.ask(items[text], "child"))

    def indirect(self, *, rewrite: bool) -> tuple[str, str]:
        """在来源更正前固定下游依据，再将最新时间点复制到子分支。"""
        target = self.c.add(_CHILD)
        self.c.cmd(f"link {target} 1 支持 {self.c.decision} 2 原判断")
        self.store.revise(self.project, self.c.original, 1, "下降3点", "b")
        self.c.detach()
        if rewrite:
            self.store.revise(self.project, self.c.decision, 3, detached._REVIEWED, "a")
        self.c.add(_CLEAN)
        items = self.branch()
        parent = items[detached._REVIEWED if rewrite else detached._BODY]
        child = items[_CHILD]
        self.c.blocked([child], "child")
        self.c.cmd(f"link {child} 1 移除 {parent} 1 待重做", "child")
        return child, items[_CLEAN]

    def test_detached_upstream_before_fork(self) -> None:
        """移除子分支中的映射边不能丢弃父分支固定版本的模型来源。"""
        child, clean = self.indirect(rewrite=False)
        self.c.blocked([child], "child")
        self.assertIn(_CLEAN, self.c.ask(clean, "child"))

    def test_rewritten_upstream_before_fork(self) -> None:
        """上游已变为独立正文时，仍应追踪下游所依赖的旧版。"""
        child, clean = self.indirect(rewrite=True)
        self.c.blocked([child], "child")
        self.assertIn(_CLEAN, self.c.ask(clean, "child"))
        self.store.revise(self.branch_id, child, 2, "重新独立核对", "child")
        self.assertIn("重新独立核对", self.c.ask(child, "child"))

    def test_legacy_reopen_after_detach_then_fork(self) -> None:
        """旧库缺少复制标记，项目重开仍能从分支映射恢复限制。"""
        self.c.detach()
        self.c.add(_CLEAN)
        items = self.branch()
        self.c.store = self.store = ProjectStore(self.c.path)
        self.c.blocked([items[detached._BODY]], "child")
        self.legacy()
        self.c.store = self.store = ProjectStore(self.c.path)
        self.c.blocked([items[detached._BODY]], "child")
        self.assertIn(_CLEAN, self.c.ask(items[_CLEAN], "child"))

    def test_nested_legacy_branch(self) -> None:
        """旧库的二次分叉没有本地模型关系，仍能沿原始复制链复核。"""
        self.c.detach()
        self.c.add(_CLEAN)
        self.branch()
        end = len(self.store.timeline(self.branch_id))
        last = fork(self.store, "next", self.branch_id, end, "再次分叉")["id"]
        items = {row["text"]: row["id"] for row in self.store.items(last)}
        self.legacy()
        self.c.store = self.store = ProjectStore(self.c.path)
        self.c.blocked([items[detached._BODY]], "next")
        self.assertIn(_CLEAN, self.c.ask(items[_CLEAN], "next"))

    async def dispatch(self, item: str, version: int, body: str, clean: str) -> None:
        """模拟旧版终端已生成的预览，直接提交给真实图并检查实际模型请求。"""
        line = json.dumps(
            {"条目": item, "类型": "决策", "版本": version, "正文": body},
            ensure_ascii=False,
        )
        question = "\n".join((NOTE_HEADER, line, "本次问题：如何继续"))
        case = memory.ProjectMemoryTests()
        case.root = self.c.path.parent
        case.settings = Settings(data_dir=case.root)
        model = ScriptedModel(AIMessage(content="合成回答"))
        async with case._offline(model):
            try:
                await run_question(case.settings, question, thread_id="child")
            except ValueError as error:
                self.assertIn("项目手记", str(error))
            else:
                self.fail(
                    f"过期问题未阻止，模型收到旧正文={body in str(model.requests)}"
                )
            self.assertEqual(model.requests, [])
            await run_question(case.settings, clean, thread_id="child")
        self.assertEqual(len(model.requests), 1)
        self.assertIn(_CLEAN, str(model.requests))
        self.assertNotIn(body, str(model.requests))

    async def test_indirect_dispatch(self) -> None:
        """重放移除后的下游正文，只允许独立问题到达模型。"""
        child, clean = self.indirect(rewrite=False)
        await self.dispatch(child, 2, _CHILD, self.c.ask(clean, "child"))

    async def test_legacy_first_dispatch(self) -> None:
        """没有先运行项目命令时，旧库只读对话直接核验副本及独立手记。"""
        self.c.detach()
        self.c.add(_CLEAN)
        items = self.branch()
        clean = self.c.ask(items[_CLEAN], "child")
        self.legacy()
        await self.dispatch(items[detached._BODY], 1, detached._BODY, clean)
        with closing(sqlite3.connect(self.c.path)) as db:
            self.assertIsNone(
                db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='detached_claim_copies'"
                ).fetchone()
            )

    def merged_twice(self) -> str:
        """先合入解除关联的分支判断，再合入新正文，最后在父库恢复旧文。"""
        self.branch()
        source = detached.capture_answer(
            self.store, "child", detached._answer_state(), "finding", 1
        )["id"]
        child = self.store.add(self.branch_id, "decision", _CHILD, "child")["id"]
        self.c.cmd(f"link {child} 1 支持 {source} 1 初次核对", "child")
        self.c.cmd(f"link {child} 2 移除 {source} 1 待修订", "child")

        def apply_merge() -> None:
            """每次按当轮合并预览确认。"""
            preview = detached.merge(self.store, "a", self.branch_id)
            detached.merge(self.store, "a", self.branch_id, preview["token"])

        apply_merge()
        parent = next(
            i["id"] for i in self.store.items(self.project) if i["text"] == _CHILD
        )
        self.c.blocked([parent])
        self.store.revise(self.branch_id, child, 3, _CLEAN, "child")
        apply_merge()
        self.assertIn(_CLEAN, self.c.ask(parent))
        self.store.revise(self.project, parent, 2, _CHILD, "a")
        self.c.blocked([parent])
        return parent

    def test_legacy_overwritten_merge(self) -> None:
        """最后一次同步不能覆盖先前的来源义务，同文字的其他条目不受影响。"""
        parent = self.merged_twice()
        unrelated = self.c.add(_CHILD)
        self.legacy()
        self.c.store = self.store = ProjectStore(self.c.path)
        self.assertIn(_CHILD, self.c.ask(unrelated))
        self.c.blocked([parent])

    async def test_legacy_overwritten_merge_dispatch(self) -> None:
        """未打开项目终端的旧库也要阻止还原后的原文进入模型。"""
        parent = self.merged_twice()
        clean = self.c.ask(self.c.add(_CLEAN))
        line = json.dumps(
            {"条目": parent, "类型": "决策", "版本": 3, "正文": _CHILD},
            ensure_ascii=False,
        )
        prompt = "\n".join((NOTE_HEADER, line, "本次问题：如何继续"))
        self.legacy()
        case = memory.ProjectMemoryTests()
        case.root = self.c.path.parent
        case.settings = Settings(data_dir=case.root)
        model = ScriptedModel(AIMessage(content="合成回答"))
        async with case._offline(model):
            try:
                await run_question(case.settings, prompt, thread_id="a")
            except ValueError as error:
                self.assertIn("项目手记", str(error))
            self.assertNotIn(_CHILD, str(model.requests))
            self.assertEqual(len(model.requests), 0)
            await run_question(case.settings, clean, thread_id="a")
        self.assertEqual(len(model.requests), 1)
        self.assertIn(_CLEAN, str(model.requests))

    def test_removing_one_of_two_sources(self) -> None:
        """保留另一项有效依据不能抵消原文对被解除来源的依赖。"""
        source = detached.capture_answer(
            self.store, "a", detached._answer_state(), "hypothesis", 1
        )["id"]
        key = self.c.decision
        self.c.cmd(f"link {key} 2 限定 {source} 1 另一条")
        self.assertIn(detached._BODY, self.c.ask(key))
        self.c.cmd(f"link {key} 3 移除 {self.c.source} 1 待核对")
        self.c.blocked([key])
        self.c.cmd(f"link {key} 4 支持 {self.c.source} 1 重新确认")
        self.assertIn(detached._BODY, self.c.ask(key))
        self.c.cmd(f"link {key} 5 移除 {source} 1 复查限定")
        self.c.blocked([key])

    def test_profile_copy_and_same_field_grant(self) -> None:
        """子分支批准相同偏好也无权复用父会话的授权批次。"""
        data = self.c.path.parent
        detached.memory_command(data, "a", "set 偏好 PT_COPY_FIELD")

        def grant(thread: str) -> None:
            """分别在两个会话确认。"""
            _, preview = detached.memory_command(data, thread, "use 偏好")
            detached.memory_command(data, thread, "confirm", preview)

        grant("a")
        state = detached._answer_state()
        state["turn_id"] = "personal"
        grants = detached.profile_request(data, "a")[1]
        state["messages"] = [
            {"type": "ai", "data": {"response_metadata": {"note_sources": grants}}}
        ]
        source = detached.capture_answer(self.store, "a", state, "hypothesis", 1)
        parent = self.c.add(_CHILD)
        self.c.add(_CLEAN)
        self.c.cmd(f"link {parent} 1 限定 {source['id']} 1 仅此会话")
        self.assertIn(_CHILD, self.c.ask(parent))
        items = self.branch()
        grant("child")
        child = items[_CHILD]
        copied = items[source["text"]]
        self.c.blocked([child], "child")
        with self.assertRaises(ValueError):
            self.c.cmd(f"link {child} 1 限定 {copied} 1 同值授权", "child")
        self.c.cmd(f"link {child} 1 移除 {copied} 1 不再关联", "child")
        self.c.blocked([child], "child")
        self.assertIn(_CLEAN, self.c.ask(items[_CLEAN], "child"))
        detached.memory_command(data, "a", "off")
        self.c.blocked([parent])
        self.c.blocked([child], "child")

    def separate_revisions(self) -> tuple[str, str]:
        """子分支单独解除一条模型来源，父版本仍停留在分叉时点。"""
        parent = self.c.add("尚未决定")
        key = self.branch()["尚未决定"]
        source = detached.capture_answer(
            self.store, "child", detached._answer_state(), "finding", 1
        )["id"]
        self.store.revise(self.branch_id, key, 1, _CHILD, "child")
        self.c.cmd(f"link {key} 2 支持 {source} 1 原判断", "child")
        self.c.cmd(f"link {key} 3 移除 {source} 1 需核查", "child")
        self.c.blocked([key], "child")
        return parent, key

    def test_legacy_after_last_sync(self) -> None:
        """分叉后从未合并，子项和父项后来独立写出同文时不能推定复制。"""
        parent, child = self.separate_revisions()
        self.store.revise(self.project, parent, 1, _CHILD, "a")
        self.legacy()
        self.c.store = self.store = ProjectStore(self.c.path)
        self.c.blocked([child], "child")
        self.assertIn(_CHILD, self.c.ask(parent))

    def test_legacy_no_copy_from_superseded_child(self) -> None:
        """写入父项前子项已更正，不能用当时失效的同文版本反推合并。"""
        from papertrail.project_branches import resolve

        parent, child = self.separate_revisions()
        self.store.revise(self.branch_id, child, 4, "另有新文", "child")
        self.store.revise(self.project, parent, 1, _CHILD, "a")
        resolve(self.store, "child", child, 5, 2, "独立核实")
        preview = detached.merge(self.store, "a", self.branch_id)
        detached.merge(self.store, "a", self.branch_id, preview["token"])
        self.store.revise(self.project, parent, 3, _CHILD, "a")
        self.assertIn(_CHILD, self.c.ask(parent))
        self.legacy()
        self.c.store = self.store = ProjectStore(self.c.path)
        self.assertIn(_CHILD, self.c.ask(parent))
