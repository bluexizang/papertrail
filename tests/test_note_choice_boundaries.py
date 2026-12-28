"""真实终端与本地脚本模型核对手记选择后发生的授权和版本变化。"""

from __future__ import annotations

import re
import sqlite3
import unittest
from contextlib import closing
from unittest.mock import patch

from langchain_core.messages import AIMessage

from papertrail.project_commands import project_command
from papertrail.project_note_choice import NoteChoice
from papertrail.project_visibility import hold_dispatch_access, profile_request
from papertrail.sessions import SessionStore
from papertrail.user_memory import memory_command, profile_snapshot
from tests import test_project_note_selection as selection
from tests.test_harness import ScriptedModel

_QUERY = "光谱重采样"
_CHOOSE = "/project choose " + _QUERY
_SEND = "/project send"
_MORE = "/project more"
_PRIVATE = "BOUND_PRIVATE"


class ChoiceBoundaryTests(unittest.IsolatedAsyncioTestCase):
    """复用现有终端夹具，使用临时数据和不可联网的脚本模型。"""

    def setUp(self) -> None:
        """保留原有八条干扰手记，另用独立主题核对受限来源。"""
        fixture = self.fixture = selection.NoteSelectionTests()
        with patch.object(fixture, "addCleanup", self.addCleanup):
            fixture.setUp()
        self.case = fixture.case
        self.path = self.case.settings.data_dir
        self.chat = fixture.chat
        self.sessions = SessionStore(self.path)

    def grant(self, thread: str) -> None:
        """依据真实资料预览确认本会话授权。"""
        _, pending = memory_command(self.path, thread, "use 偏好")
        memory_command(self.path, thread, "confirm", pending)

    def restricted(self) -> str:
        """构造依赖受限发现的手记，其后追加五条独立同主题手记。"""
        c = self.case
        memory_command(self.path, "new", "set 偏好 本机合成资料")
        self.grant("new")
        self.grant("old")
        source = c.store.save_snapshot(
            c.pid,
            "new",
            "finding",
            "受限上游",
            {
                "scope_id": "test",
                "turn_id": "a",
                "tool_call_id": "synthetic",
                "index": 1,
                "payload": {"text": "受限上游"},
                "evidence": [],
            },
            profile_grants=profile_snapshot(self.path, "new")[1],
        )["id"]
        key = c.store.add(c.pid, "failure", f"{_PRIVATE} {_QUERY}", "new")["id"]
        project_command(c.store, "new", f"link {key} 1 支持 {source} 1 实验依据")
        for i in range(5):
            c.store.add(c.pid, "failure", f"BOUND_PUBLIC{i} {_QUERY}", "old")
        return key

    async def test_revoke_hidden_before_more(self) -> None:
        """另一会话修改共享字段后，更多页不能披露之前尚未显示的受限项。"""
        key = self.restricted()
        c = self.case
        owner = NoteChoice.search(c.store, "new", _QUERY)
        self.assertIn(key, str(owner.entries[3:]))
        other = NoteChoice.search(c.store, "old", _QUERY)
        self.assertNotIn(key, str(other.entries))
        self.assertNotIn(_PRIVATE, other.more().display(c.store, "old"))

        def change(screen: str) -> str:
            """同一项目、同一字段、不同授权批次。"""
            self.assertNotIn(_PRIVATE, screen)
            memory_command(self.path, "old", "revise 偏好 1 新版本")
            return _MORE

        model = ScriptedModel()
        async with c._offline(model):
            screens = await self.chat(_CHOOSE, change, "/project pick 1", _SEND)
        self.assertIn("不可用", screens[1])
        self.assertNotIn(_PRIVATE, str(screens))
        self.assertNotIn(key, str(screens))
        self.assertFalse(model.requests)
        self.assertIsNone(self.sessions.get("new"))

    async def test_changed_grant_invalidates_whole_selection(self) -> None:
        """一条上游授权撤回又重授，未变化的同选项也不能单独发送。"""
        self.restricted()

        def pick(screen: str) -> str:
            """根据实际展示的位置选择一条公开和一条受限手记。"""
            labels = re.findall(r"BOUND_(?:PUBLIC\d|PRIVATE)", screen)
            self.assertEqual(len(labels), 6)
            return f"/project pick 1,{labels.index(_PRIVATE) + 1}"

        def revoke(screen: str) -> str:
            """只改变授权批次，字段正文和手记版本均不变。"""
            self.assertIn(_PRIVATE, screen)
            self.assertIn("BOUND_PUBLIC", screen)
            memory_command(self.path, "new", "off")
            self.grant("new")
            return _SEND

        model = ScriptedModel(AIMessage(content="重新选择成功"))
        async with self.case._offline(model):
            screens = await self.chat(_CHOOSE, _MORE, pick, revoke, _SEND)
            self.assertIn("不可用", screens[3])
            self.assertFalse(model.requests)
            self.assertIsNone(self.sessions.get("new"))
            screens = await self.chat(_CHOOSE, _MORE, "/project pick 1", _SEND)
        self.assertNotIn(_PRIVATE, str(screens))
        self.assertEqual(len(model.requests), 1)
        self.assertNotIn(_PRIVATE, str(model.requests))
        self.assertIn("BOUND_PUBLIC", str(model.requests))

    async def test_reorder_then_resume_after_unselected_edit(self) -> None:
        """新记录挤出末项且未选项失效，原轮只重发选中的两个旧编号。"""
        c = self.case
        shown: list[str] = []

        def reorder(screen: str) -> str:
            """让全部原候选在重新查询时落榜，但原选择仍有效。"""
            shown.extend(self.fixture.listed(screen, 6))
            for i in range(6):
                c.store.add(
                    c.pid, "failure", f"PTLATER{i} 类别对齐使少数类召回下降", "old"
                )
            fresh = NoteChoice.search(c.store, "new", selection._QUERY)
            self.assertNotIn("PTSEL", str(fresh.entries))
            return "/project pick 6,2"

        model = ScriptedModel(
            ConnectionError("合成断线"), AIMessage(content="恢复成功")
        )
        async with c._offline(model):
            await self.chat(selection._CHOOSE, _MORE, reorder, _SEND)
            state = self.sessions.get("new")
            self.assertEqual(state["status"], "failed")
            c.store.revise(
                c.pid, self.fixture.keys[shown[0]], 1, "类别对齐 PT_CHANGED", "old"
            )
            await self.chat("/resume")
        self.assertEqual(self.sessions.get("new")["turn_id"], state["turn_id"])
        self.assertEqual(len(model.requests), 2)
        for request in model.requests:
            self.assertEqual(
                selection._MARKER.findall(str(request)), [shown[5], shown[1]]
            )
            self.assertNotIn("PTLATER", str(request))
            self.assertNotIn("PT_CHANGED", str(request))

    async def test_one_replaced_after_failure(self) -> None:
        """选中项经历两次修订恢复原文，旧轮仍必须按版本整体失效。"""
        c = self.case
        model = ScriptedModel(ConnectionError("合成断线"), AIMessage(content="新问题"))
        async with c._offline(model):
            screens = await self.chat(
                selection._CHOOSE, _MORE, "/project pick 6,2", _SEND
            )
            wanted = self.fixture.listed(screens[2], 2)
            state = self.sessions.get("new")
            self.assertEqual(state["status"], "failed")
            self.assertEqual(selection._MARKER.findall(str(model.requests[0])), wanted)
            key = self.fixture.keys[wanted[1]]
            c.store.revise(c.pid, key, 1, "类别对齐 PT_CHANGE", "old")
            c.store.revise(
                c.pid, key, 2, f"{wanted[1]} 类别对齐使少数类召回下降", "old"
            )
            (rejected,) = await self.chat("/resume")
            self.assertIn("重新提问", rejected)
            self.assertEqual(len(model.requests), 1)
            await self.chat("另一个话题，介绍下页边距")
        self.assertEqual(len(model.requests), 2)
        self.assertNotIn("PTSEL", str(model.requests[-1]))
        self.assertNotIn("PT_CHANGE", str(model.requests[-1]))

    def writers(self) -> tuple[bool, bool]:
        """用两个新连接测试能否先拿到项目或资料写锁，连接关闭自动回滚。"""

        def available(filename: str) -> bool:
            with closing(sqlite3.connect(self.path / filename, timeout=0.02)) as db:
                try:
                    db.execute("BEGIN IMMEDIATE")
                except sqlite3.OperationalError as error:
                    if "locked" not in str(error):
                        raise
                    return False
                return True

        return available("projects.sqlite3"), available("user_memory.sqlite3")

    async def dispatch(self, *, fail: bool) -> None:
        """在会话更新和提交边界尝试竞争写入，并可由 SQLite 拒绝该次提交。"""
        key = self.restricted()
        events = []
        connect = SessionStore.connect
        active = False
        finished = False

        def watch(store: SessionStore) -> sqlite3.Connection:
            """只对实际派发计数的事务注入受控交错。"""
            db = connect(store)

            def trace(sql: str) -> None:
                nonlocal active, finished
                if finished:
                    return
                if (
                    sql.startswith("UPDATE sessions SET state=")
                    and '"model_rounds": 1' in sql
                ):
                    active = True
                    events.append(("update", self.writers(), len(model.requests)))
                if active and sql in ("COMMIT", "ROLLBACK"):
                    events.append((sql, self.writers(), len(model.requests)))
                    finished = True

            def permit(code: int, op: str, *_: object) -> int:
                if (
                    fail
                    and active
                    and not finished
                    and code == sqlite3.SQLITE_TRANSACTION
                    and op == "COMMIT"
                ):
                    events.append(("denied", self.writers(), len(model.requests)))
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK

            db.set_authorizer(permit)
            db.set_trace_callback(trace)
            return db

        def delivered(_: list[object]) -> AIMessage:
            """派发后模型调用期间不应持有来源锁。"""
            events.append(("model", self.writers(), len(model.requests)))
            return AIMessage(content="收到")

        model = ScriptedModel(delivered)
        async with self.case._offline(model):
            with patch.object(SessionStore, "connect", watch):
                screens = await self.chat(_CHOOSE, _MORE, "/project pick 6,2", _SEND)
            self.assertIn(key, screens[2])
            self.assertEqual(events[0], ("update", (False, False), 0))
            self.assertEqual(self.writers(), (True, True))
            current = self.sessions.get("new")
            if fail:
                self.assertIn(("denied", (False, False), 0), events)
                self.assertIn(("ROLLBACK", (False, False), 0), events)
                self.assertFalse(model.requests)
                self.assertEqual(current["model_rounds"], 0)
                with closing(self.sessions.connect()) as db:
                    self.assertEqual(
                        db.execute("SELECT count(*) FROM model_requests").fetchone()[0],
                        0,
                    )
                await self.chat("/resume")
                self.assertEqual(
                    self.sessions.get("new")["turn_id"], current["turn_id"]
                )
            else:
                self.assertIn(("COMMIT", (False, False), 0), events)
                self.assertEqual(current["model_rounds"], 1)
            self.assertEqual(events[-1], ("model", (True, True), 1))
            self.assertEqual(len(model.requests), 1)
            self.assertIn(_PRIVATE, str(model.requests[0]))
            memory_command(self.path, "old", "revise 偏好 1 更正资料")
            public = re.search(r"BOUND_PUBLIC\d", screens[2])
            self.assertIsNotNone(public)
            assert public is not None
            chosen = next(
                row
                for row in self.case.store.items(self.case.pid)
                if public[0] in row["text"]
            )
            self.case.store.revise(self.case.pid, chosen["id"], 1, "更正内容", "old")
            await self.chat("/resume")
            self.assertEqual(len(model.requests), 1)

    async def test_dispatch_commit(self) -> None:
        """在派发提交前更正与撤权均不能抢先，调用模型时即可重新写入。"""
        await self.dispatch(fail=False)

    async def test_dispatch_rollback(self) -> None:
        """派发提交失败不发请求、不保留预留，同一轮可重新申请。"""
        await self.dispatch(fail=True)

    def test_direct_and_derived_locks(self) -> None:
        """区分工具侧间接依赖、普通手记、仅授权资料及无来源请求。"""
        key = self.restricted()
        menu = NoteChoice.search(self.case.store, "new", _QUERY).more()
        private = menu.pick("6").preview(self.case.store, "new")
        self.assertIn(key, private)
        public = menu.pick("1").preview(self.case.store, "new")
        _, grants = profile_request(self.path, "new")
        for question, sources, writable in (
            (private, None, (False, False)),
            (public, None, (False, True)),
            ("普通问题", grants, (True, False)),
            ("普通问题", [], (True, True)),
        ):
            with (
                self.subTest(writable=writable),
                hold_dispatch_access(self.path, "new", {"question": question}, sources),
            ):
                self.assertEqual(self.writers(), writable)
            self.assertEqual(self.writers(), (True, True))
