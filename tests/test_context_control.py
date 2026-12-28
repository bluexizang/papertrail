"""验证模型管理工作上下文与原始消息归档。"""

from __future__ import annotations

import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
    messages_to_dict,
)

from papertrail.config import ROOT, Settings
from papertrail.context import build_context
from papertrail.context_control import ContextAction, apply_context_action
from papertrail.sessions import SessionStore


class ContextControlTests(unittest.TestCase):
    """验证视图操作、事件回滚及消息协议保持。"""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.settings = Settings(data_dir=Path(self.temp.name))
        self.store = SessionStore(self.settings.data_dir)
        self.store.acquire("session", "owner")
        messages = [
            HumanMessage(content="只使用这篇论文"),
            AIMessage(
                content="",
                tool_calls=[{"name": "read_paper", "args": {}, "id": "call"}],
            ),
            ToolMessage(
                name="read_paper", tool_call_id="call", content="完整原始文献内容" * 200
            ),
        ]
        self.state = {
            "messages": messages_to_dict(messages),
            "scope_id": "scope",
            "scope": {"paper_ids": ["p"]},
            "question": "只使用这篇论文",
            "turn_id": "turn",
            "status": "running",
            "result": {},
            "evidence": {},
            "notes": {},
            "model_rounds": 0,
            "search_calls": 0,
            "tool_calls": 0,
        }

    def tearDown(self) -> None:
        self.temp.cleanup()

    def apply(self, **kwargs):
        return apply_context_action(
            self.state, ContextAction(**kwargs), self.store, "session"
        )

    def commit(self) -> None:
        self.store.save("session", "owner", self.state)

    def test_edit_archive_history_and_rollback(self) -> None:
        items = self.apply(action="inspect")["items"]
        self.assertEqual(len(items), 1)
        target = items[0]["id"]
        raw = self.state["messages"][2]["data"]["content"]
        self.apply(action="compact", target_ids=[target], text="论文的核心结果")
        self.commit()
        self.assertEqual(self.store.context_original("session", "scope", target), raw)
        visible, _ = build_context(self.state, self.settings, [])
        tool = next(item for item in visible if isinstance(item, ToolMessage))
        self.assertIn("论文的核心结果", tool.content)
        self.assertEqual(self.state["messages"][2]["data"]["content"], raw)
        self.assertEqual(tool.tool_call_id, "call")
        history = self.apply(action="history", target_ids=[target])["events"]
        self.assertEqual(history[0]["action"], "compact")
        self.apply(
            action="rollback", target_ids=[target], event_id=history[0]["event_id"]
        )
        self.commit()
        self.assertNotIn(target, self.state["context_views"])

    def test_select_externalize_recall_and_protected_user(self) -> None:
        target = self.apply(action="inspect")["items"][0]["id"]
        user_id = self.state["messages"][0]["data"].get("id")
        with self.assertRaises(ValueError):
            self.apply(action="discard", target_ids=[user_id or "user"])
        self.apply(action="select", target_ids=[target])
        self.apply(action="externalize", target_ids=[target])
        self.commit()
        self.assertIn(target, self.state["context_pins"])
        self.assertIn(
            "完整原始文献内容", self.apply(action="recall", target_ids=[target])["text"]
        )
        self.apply(action="restore", target_ids=[target])
        self.commit()
        self.assertNotIn(target, self.state["context_views"])

    def test_selected_group_survives_session_compaction(self) -> None:
        target = self.apply(action="inspect")["items"][0]["id"]
        self.apply(action="select", target_ids=[target])
        self.state["messages"].extend(
            messages_to_dict(
                [
                    HumanMessage(content="中间轮"),
                    AIMessage(content="中间回答"),
                    HumanMessage(content="最新轮"),
                    AIMessage(content="最新回答"),
                ]
            )
        )
        self.state["question"] = "最新轮"
        self.store.context_capacity = 10
        self.store.save("session", "owner", self.state, release=True)
        saved = self.store.get("session")["messages"]
        self.assertTrue(any(item["data"].get("id") == target for item in saved))
        self.assertFalse(any(item["data"].get("content") == "中间轮" for item in saved))
        self.assertTrue(any(item["data"].get("content") == "最新轮" for item in saved))

    def test_verified_content_wins_over_unrelated_original(self) -> None:
        """回读同编号消息只采用已核验的内容，避免旧副本替换正文。"""
        target = self.apply(action="inspect")["items"][0]["id"]
        self.state["status"] = "ready"
        self.store.save("session", "owner", self.state, release=True)
        with closing(self.store.connect()) as db, db:
            db.execute(
                "INSERT INTO context_originals VALUES (?,?,?,?)",
                ("session", "scope", target, "PT_UNRELATED"),
            )
        for current in (True, False):
            with self.subTest(current=current):
                if not current:
                    self.state["messages"] = []
                reply = self.apply(action="recall", target_ids=[target])
                self.assertIn("完整原始文献内容", reply["text"])
                self.assertNotIn("PT_UNRELATED", reply["text"])

    def test_archive_requires_unique_turn_and_manageable_target(self) -> None:
        """未完成归档、受保护的人类消息与跨轮同名消息不能回读。"""
        target = self.apply(action="inspect")["items"][0]["id"]
        self.commit()
        human = self.state["messages"][0]["data"]["id"]
        self.state["messages"] = []
        with self.assertRaisesRegex(ValueError, "尚未完成归档"):
            self.apply(action="recall", target_ids=[target])
        with closing(self.store.connect()) as db, db:
            db.execute("UPDATE turns SET status='ready' WHERE id='turn'")
            db.execute(
                "INSERT INTO turns "
                "(id,session_id,scope,question,answer,messages,created,status) "
                "SELECT 'other',session_id,scope,question,answer,messages,"
                "created,status FROM turns WHERE id='turn'"
            )
        for operation in ("recall", "history"):
            with self.assertRaisesRegex(ValueError, "唯一归档轮次"):
                self.apply(action=operation, target_ids=[target])
        with closing(self.store.connect()) as db, db:
            db.execute("UPDATE turns SET scope='other' WHERE id='other'")
        with self.assertRaisesRegex(ValueError, "不可回读"):
            self.apply(action="recall", target_ids=[human])
        self.assertIn(
            "完整原始文献内容", self.apply(action="recall", target_ids=[target])["text"]
        )


if __name__ == "__main__":
    unittest.main()
