"""覆盖预算提交后换轮以及 SSE 查询与终态提交交错的实际入口。"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import AsyncMock, patch

from httpx import ASGITransport, AsyncClient

from papertrail.config import Settings
from papertrail.jobs import JobStore
from papertrail.sessions import SessionStore
from papertrail.terminal import chat_loop
from papertrail.web import create_app


class ResumeDeliveryTests(unittest.IsolatedAsyncioTestCase):
    """使用合成会话、实际 SQLite 和本地 ASGI 服务，不连接模型。"""

    def setUp(self) -> None:
        """每个用例独立建库，禁止写入项目下的运行目录。"""
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.settings = Settings(data_dir=self.root)
        self.sessions = SessionStore(self.root)
        self.jobs = JobStore(self.root)

    def _pause(self, turn: str | None) -> None:
        """保存暂停中的合成轮次，也能模拟没有轮次标识的旧库。"""
        self.sessions.acquire("s", "writer")
        self.sessions.save(
            "s",
            "writer",
            {
                "status": "paused",
                "question": "同名问题",
                "turn_id": turn,
                "scope": {"source_mode": "local", "paper_ids": []},
                "scope_id": "scope",
                "result": {"kind": "paused"},
                "model_rounds": 1,
                "tool_calls": 0,
                "search_calls": 0,
                "notes": {},
                "messages": [{"type": "human", "data": {"content": "同名问题"}}],
                "limits": {"tokens": 100, "models": 60, "searches": 60, "tools": 200},
                "token_usage": {},
            },
            release=True,
        )

    async def _terminal(self, command: str) -> str:
        """在非交互终端顺序执行一条命令，返回屏幕反馈。"""
        args = argparse.Namespace(
            thread="s", online_only=False, online=False, folder=None
        )
        output = io.StringIO()
        with (
            patch("builtins.input", side_effect=[command, "/exit"]),
            patch("papertrail.runtime.ROOT", self.root),
            patch("papertrail.runtime.create_chat_model", None),
            redirect_stdout(output),
        ):
            self.assertEqual(await chat_loop(self.settings, args), 0)
        return "".join(output.getvalue().split())

    async def test_terminal_never_grants_resume_to_replacement(self) -> None:
        """预算已追加给 A，B 在执行前接管并暂停，不得启动 B 的工具。"""
        adjust = SessionStore.adjust_budget

        def switch(store: SessionStore, *args: Any, **kwargs: Any) -> dict[str, Any]:
            snapshot = adjust(store, *args, **kwargs)
            self.assertEqual(snapshot["turn_id"], "A")
            self.assertEqual(snapshot["limits"]["tokens"], 150)
            self._pause("B")
            return snapshot

        for command in ("/budget add tokens 50", "/budget set tokens 150"):
            with (
                self.subTest(command=command),
                patch.object(SessionStore, "adjust_budget", switch),
                patch("papertrail.runtime.connect_research_tools") as tools,
            ):
                self._pause("A")
                output = await self._terminal(command)
                tools.assert_not_called()
                self.assertIn("阻止重放", output)
                state = self.sessions.get("s")
                self.assertEqual(state["turn_id"], "B")
                self.assertEqual(state["status"], "paused")
                self.assertEqual(state["limits"]["tokens"], 100)

    async def test_legacy_id_missing_never_guesses(self) -> None:
        """缺标识不能退化成任意恢复，已成功追加额度的事实要单独提示。"""
        self._pause(None)
        with patch("papertrail.runtime.run_question", new_callable=AsyncMock) as run:
            output = await self._terminal("/budget add tokens 50")
        run.assert_not_awaited()
        self.assertIn("未自动恢复", output)
        self.assertEqual(self.sessions.get("s")["limits"]["tokens"], 150)

    async def test_terminal_passes_turn_only_for_automatic_resume(self) -> None:
        """手动恢复明确指向当前会话，自动恢复必须绑定授权时的轮次。"""
        self._pause("A")
        with patch("papertrail.runtime.run_question", new_callable=AsyncMock) as run:
            run.return_value = {"result": {"markdown": "已完成"}}
            await self._terminal("/budget add tokens 50")
            await self._terminal("/resume")
        self.assertEqual(run.await_count, 2)
        self.assertEqual(run.await_args_list[0].kwargs.get("job_turn_id"), "A")
        self.assertIsNone(run.await_args_list[1].kwargs.get("job_turn_id"))

    async def _stream(
        self,
        identifier: str,
        after: str = "0",
        header: str | None = None,
        *,
        status: int = 200,
    ) -> list[dict[str, Any]]:
        """从 ASGI 路由解码实际事件帧，同时检查 done 位置和事件序号。"""
        async with AsyncClient(
            transport=ASGITransport(app=create_app(self.settings)),
            base_url="http://testserver",
        ) as client:
            response = await asyncio.wait_for(
                client.get(
                    f"/api/jobs/{identifier}/events",
                    params={"after": after},
                    headers={"Last-Event-ID": header} if header is not None else {},
                ),
                timeout=6,
            )
        self.assertEqual(response.status_code, status, response.text)
        if status != 200:
            return []
        frames = [
            frame
            for frame in response.text.strip().split("\n\n")
            if not frame.startswith(":")
        ]
        self.assertEqual(frames.pop(), "event: done\ndata: {}")
        result = []
        for frame in frames:
            seq, data = frame.splitlines()
            event = json.loads(data.removeprefix("data: "))
            self.assertEqual(seq, f"id: {event['sequence']}")
            result.append(event)
        return result

    async def test_terminal_event_committed_just_after_read(self) -> None:
        """首批读完后立即提交最后一条进度与完成事件，两条均应在 done 之前。"""
        identifier = self.jobs.create("evaluate", {})["id"]
        self.jobs.update(identifier, "running")
        events = JobStore.events
        first = True

        def finish(store: JobStore, job: str, after: int) -> list[dict[str, Any]]:
            nonlocal first
            snapshot = events(store, job, after)
            if first:
                first = False
                self.jobs.event(job, {"activity": "last"})
                self.assertTrue(self.jobs.update(job, "completed", {"ok": True}))
            return snapshot

        with patch.object(JobStore, "events", finish):
            rows = await self._stream(identifier)
        self.assertEqual(rows, self.jobs.events(identifier))
        self.assertEqual(rows[-2]["activity"], "last")
        self.assertEqual(rows[-1]["status"], "completed")

    async def test_cursor_uses_database_sequence_and_job_filter(self) -> None:
        """两个任务的全局序号交错，重连头优先，载荷中的同名字段不可信。"""
        job = self.jobs.create("evaluate", {})["id"]
        self.jobs.create("evaluate", {})
        self.jobs.update(job, "running")
        self.jobs.event(job, {"activity": "step", "sequence": 9000, "created": -1})
        self.jobs.update(job, "failed", error="合成失败")
        all_rows = await self._stream(job)
        self.assertEqual([row["sequence"] for row in all_rows], [1, 3, 4, 5])
        self.assertGreater(all_rows[2]["created"], 0)
        self.assertEqual(await self._stream(job, "1", "3"), all_rows[2:])
        self.assertEqual(await self._stream(job, "4"), all_rows[3:])
        self.assertEqual(await self._stream(job, "5"), [])

    async def test_bad_cursor_rejected_before_streaming(self) -> None:
        """异常游标应在发出响应头前拒绝，不让超大整数传入 SQLite。"""
        job = self.jobs.create("evaluate", {})["id"]
        self.jobs.update(job, "cancelled")
        for value in ("-1", "1.0", "invalid", str(2**63), "0" * 100):
            with self.subTest(value=value):
                await self._stream(job, value, status=400)
