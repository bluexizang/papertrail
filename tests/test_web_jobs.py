"""离线验证浏览器 API、任务持久化、原文服务和恢复入口。"""

from __future__ import annotations

import asyncio
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from starlette.testclient import TestClient

from papertrail.config import ROOT, Settings
from papertrail.jobs import JobManager, JobStore
from papertrail.web import create_app
from tests.helpers import write_fixture_pdf

HEADERS = {"X-PaperTrail-Client": "1"}


class FrontendFailureTests(unittest.TestCase):
    """调用真实前端控制函数；需要开发环境已有的 Node。"""

    def test_failed_research_keeps_feedback_visible_and_clears_active_state(
        self,
    ) -> None:
        result = subprocess.run(
            ["node", "--test", str(ROOT / "tests/web_failure_ui.cjs")],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class WebTests(unittest.TestCase):
    """在独立目录执行真实文件与队列代码，不使用用户云端密钥。"""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.root = Path(self.temporary.name)
        self.settings = Settings(
            data_dir=self.root / "data", deepseek_api_key="unit-test-secret"
        )
        self.app = create_app(self.settings)
        self.client = TestClient(self.app)
        self.client.__enter__()

    def tearDown(self) -> None:
        self.client.__exit__(None, None, None)
        self.temporary.cleanup()

    def test_home_and_configuration_do_not_leak_credentials(self) -> None:
        self.assertEqual(self.client.get("/").status_code, 200)
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("unit-test-secret", response.text)
        self.assertEqual(self.client.get("/.env").status_code, 404)
        self.assertEqual(self.client.get("/static/../.env").status_code, 404)

    def test_cross_site_mutations_are_rejected(self) -> None:
        self.assertEqual(
            self.client.post("/api/research", json={"question": "test"}).status_code,
            403,
        )
        response = self.client.post(
            "/api/research",
            json={"question": "test"},
            headers={**HEADERS, "Origin": "https://unrelated.example"},
        )
        self.assertEqual(response.status_code, 403)

    def test_invalid_tasks_and_downloads_return_errors(self) -> None:
        self.assertEqual(
            self.client.post(
                "/api/research", json={"question": ""}, headers=HEADERS
            ).status_code,
            400,
        )
        self.assertEqual(
            self.client.post(
                "/api/import", json={"arxiv_id": "../../.env"}, headers=HEADERS
            ).status_code,
            400,
        )
        self.assertEqual(self.client.get("/api/papers/not-a-hash/pdf").status_code, 404)

    def test_upload_index_pdf_and_replay_progress(self) -> None:
        source = self.root / "fixture.pdf"
        write_fixture_pdf(
            source, ["Synthetic offline upload fixture with original evidence."]
        )
        response = self.client.post(
            "/api/upload",
            files={"file": ("fixture.pdf", source.read_bytes(), "application/pdf")},
            data={"keyword_only": "true"},
            headers=HEADERS,
        )
        self.assertEqual(response.status_code, 202)
        job_id = response.json()["id"]
        self.assertNotIn("path", response.json()["payload"])
        for _ in range(100):
            job = self.client.get("/api/jobs/" + job_id).json()
            if job["status"] in {"completed", "failed"}:
                break
            time.sleep(0.03)
        self.assertEqual(job["status"], "completed", job.get("error"))
        papers = self.client.get("/api/papers").json()["papers"]
        self.assertEqual(len(papers), 1)
        pdf = self.client.get(f"/api/papers/{papers[0]['paper_id']}/pdf")
        self.assertTrue(pdf.content.startswith(b"%PDF"))
        self.assertIn("inline", pdf.headers["content-disposition"])
        preview = self.client.get(f"/api/papers/{papers[0]['paper_id']}/pages/1.png")
        self.assertEqual(preview.status_code, 200)
        self.assertTrue(preview.content.startswith(b"\x89PNG"))
        self.assertEqual(
            self.client.get(
                f"/api/papers/{papers[0]['paper_id']}/pages/2.png"
            ).status_code,
            404,
        )
        stream = self.client.get(f"/api/jobs/{job_id}/events")
        self.assertIn("event: done", stream.text)
        self.assertIn("id:", stream.text)

    def test_fake_pdf_is_rejected_before_enqueue(self) -> None:
        response = self.client.post(
            "/api/upload",
            files={"file": ("fake.pdf", b"not a pdf", "application/pdf")},
            headers=HEADERS,
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.client.get("/api/jobs").json()["jobs"], [])

    def test_library_deletion_is_blocked_while_a_research_job_uses_it(self) -> None:
        knowledge_base = self.client.post(
            "/api/knowledge-bases",
            json={"name": "活动研究库"},
            headers=HEADERS,
        ).json()["knowledge_base"]
        folder = self.client.post(
            "/api/folders", json={"name": "活动 RAG 库"}, headers=HEADERS
        ).json()["folder"]

        store = JobStore(self.settings.data_dir)
        knowledge_job = store.create(
            "research", {"knowledge_base_id": knowledge_base["id"]}
        )
        store.update(knowledge_job["id"], "running")
        rag_job = store.create("research", {"folder_id": folder["id"]})
        store.update(rag_job["id"], "running")

        delete_knowledge_base = self.client.delete(
            f"/api/knowledge-bases/{knowledge_base['id']}", headers=HEADERS
        )
        delete_rag = self.client.delete(f"/api/folders/{folder['id']}", headers=HEADERS)
        self.assertEqual(delete_knowledge_base.status_code, 400)
        self.assertIn("正在被研究", delete_knowledge_base.json()["error"])
        self.assertEqual(delete_rag.status_code, 400)
        self.assertIn("正在被研究", delete_rag.json()["error"])
        jobs = self.client.get("/api/jobs").json()["jobs"]
        self.assertEqual(len(jobs), 2)
        self.assertTrue(all(job["status"] == "running" for job in jobs))

    def test_session_api_shares_history_and_preferences(self) -> None:
        from langchain_core.messages import AIMessage, HumanMessage, messages_to_dict

        from papertrail.sessions import SessionStore

        store = SessionStore(self.settings.data_dir)
        store.acquire("shared-thread", "fixture-owner")
        state = {
            "scope": {"source_mode": "local", "knowledge_base_id": "default"},
            "scope_id": "fixture-scope",
            "turn_id": "fixture-turn",
            "question": "终端和桌面是否共享历史？",
            "status": "ready",
            "result": {"markdown": "两端读取同一会话档案。"},
            "messages": messages_to_dict(
                [
                    HumanMessage(content="终端和桌面是否共享历史？"),
                    AIMessage(
                        content="两端读取同一会话档案。",
                        additional_kwargs={"reasoning_content": "检查同一 SQLite。"},
                    ),
                ]
            ),
            "limits": {"tokens": 2000000},
            "token_usage": {"total_tokens": 100},
            "budget_baseline": 0,
        }
        store.save("shared-thread", "fixture-owner", state, release=True)

        sessions = self.client.get("/api/sessions").json()["sessions"]
        self.assertEqual(sessions[0]["id"], "shared-thread")
        detail = self.client.get("/api/sessions/shared-thread?limit=10")
        self.assertEqual(detail.status_code, 200, detail.text)
        self.assertEqual(detail.json()["history"][0]["question"], state["question"])
        self.assertIn(
            "检查同一 SQLite。",
            str(detail.json()["details"][0]["events"]),
        )
        self.assertIn("deepseek_thinking", detail.json()["preferences"])
        changed = self.client.post(
            "/api/sessions/shared-thread/preferences",
            json={"deepseek_thinking": True},
            headers=HEADERS,
        )
        self.assertEqual(changed.status_code, 200, changed.text)
        refreshed = self.client.get("/api/sessions/shared-thread").json()
        self.assertTrue(refreshed["preferences"]["deepseek_thinking"])


class JobTests(unittest.IsolatedAsyncioTestCase):
    """验证重启、取消和任务恢复的真实状态变化。"""

    async def asyncSetUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.settings = Settings(data_dir=Path(self.temporary.name))

    async def asyncTearDown(self) -> None:
        self.temporary.cleanup()

    async def test_failed_job_has_actionable_feedback_and_queue_continues(self) -> None:
        """一个任务超时不阻塞后续任务，失败提示隐藏全部服务密钥。"""
        from dataclasses import replace

        settings = replace(self.settings, tavily_api_key="synthetic-web-secret")
        manager = JobManager(settings)
        with patch.object(
            manager,
            "_execute",
            side_effect=[TimeoutError("synthetic-web-secret"), {"ok": True}],
        ):
            await manager.start()
            try:
                first = await manager.submit("research", {"thread_id": "first"})
                second = await manager.submit("research", {"thread_id": "second"})
                await asyncio.wait_for(manager.queue.join(), timeout=5)
                failure = manager.store.get(first["id"])
                success = manager.store.get(second["id"])
                self.assertEqual(failure["status"], "failed")
                self.assertIn("超时", failure["error"])
                self.assertIn("重试", failure["error"])
                self.assertNotIn("synthetic-web-secret", str(failure))
                self.assertNotIn(
                    "synthetic-web-secret", str(manager.store.events(first["id"]))
                )
                self.assertEqual(success["status"], "completed")
                self.assertTrue(success["result"]["ok"])
            finally:
                await manager.close()

    async def test_reboot_preserves_interrupted_and_queued_jobs(self) -> None:
        store = JobStore(self.settings.data_dir)
        interrupted = store.create("research", {"thread_id": "fixture"})
        store.update(interrupted["id"], "running")
        manager = JobManager(self.settings)
        await manager.start()
        try:
            self.assertEqual(
                manager.store.get(interrupted["id"])["status"], "interrupted"
            )
            retried = await manager.retry(interrupted["id"])
            self.assertTrue(retried["payload"]["resume"])
            await manager.cancel(retried["id"])
        finally:
            await manager.close()

    async def test_running_research_can_be_interrupted_without_losing_job(self) -> None:
        manager = JobManager(self.settings)
        started = asyncio.Event()

        async def wait_forever(identifier: str) -> dict:
            started.set()
            await asyncio.Event().wait()
            return {}

        with patch.object(manager, "_execute", side_effect=wait_forever):
            await manager.start()
            job = await manager.submit("research", {"thread_id": "fixture"})
            await asyncio.wait_for(started.wait(), timeout=2)
            await manager.cancel(job["id"])
            await asyncio.sleep(0.03)
            self.assertEqual(manager.store.get(job["id"])["status"], "interrupted")
            await manager.close()

    async def test_retry_before_first_checkpoint_restarts_original_question(
        self,
    ) -> None:
        manager = JobManager(self.settings)
        original = manager.store.create(
            "research", {"thread_id": "early-failure", "question": "Original question"}
        )
        manager.store.update(original["id"], "failed", error="Before graph startup")
        retried = await manager.retry(original["id"])
        with patch(
            "papertrail.runtime.run_question", new_callable=AsyncMock
        ) as execute:
            execute.return_value = {"result": {}}
            await manager._execute(retried["id"])
        self.assertEqual(execute.call_args.args[1], "Original question")
