"""持久化后台任务、实时事件与串行资源调度。"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any

from papertrail.config import Settings
from papertrail.errors import failure_feedback
from papertrail.library import PaperLibrary

TERMINAL = {"completed", "failed", "cancelled", "interrupted"}


class JobStore:
    """将任务与事件写入 SQLite，页面刷新不丢失状态。"""

    def __init__(self, data_dir: Path) -> None:
        data_dir.mkdir(parents=True, exist_ok=True)
        self.path = data_dir / "jobs.sqlite3"
        with closing(self.connect()) as connection, connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, kind TEXT NOT NULL, status TEXT NOT NULL,
                    payload TEXT NOT NULL, result TEXT, error TEXT,
                    created REAL NOT NULL, updated REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL, created REAL NOT NULL, payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS events_by_job ON events(job_id, sequence);
            """)

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        return connection

    def create(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        """创建排队任务，数据仅包含操作参数，不保存密钥。"""
        identifier = uuid.uuid4().hex
        now = time.time()
        with closing(self.connect()) as connection, connection:
            connection.execute(
                "INSERT INTO jobs VALUES (?, ?, 'queued', ?, NULL, NULL, ?, ?)",
                (identifier, kind, json.dumps(payload, ensure_ascii=False), now, now),
            )
        self.event(identifier, {"status": "queued", "message": "任务已排队"})
        return self.get(identifier)

    def get(self, identifier: str) -> dict[str, Any]:
        """读取任务及其结构化结果。"""
        with closing(self.connect()) as connection:
            row = connection.execute(
                "SELECT * FROM jobs WHERE id=?", (identifier,)
            ).fetchone()
        if row is None:
            raise ValueError("未找到该任务。")
        result = dict(row)
        result["payload"] = json.loads(result["payload"])
        result["result"] = json.loads(result["result"]) if result["result"] else None
        return result

    def list(self, limit: int = 100) -> list[dict[str, Any]]:
        """按最近更新时间返回任务列表。"""
        with closing(self.connect()) as connection:
            rows = connection.execute(
                "SELECT id FROM jobs ORDER BY updated DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self.get(row[0]) for row in rows]

    def update(
        self, identifier: str, status: str, result: Any = None, error: str | None = None
    ) -> None:
        """提交任务状态变更。"""
        with closing(self.connect()) as connection, connection:
            connection.execute(
                "UPDATE jobs SET status=?, result=?, error=?, updated=? WHERE id=?",
                (
                    status,
                    json.dumps(result, ensure_ascii=False)
                    if result is not None
                    else None,
                    error,
                    time.time(),
                    identifier,
                ),
            )
        self.event(identifier, {"status": status, "error": error})

    def event(self, identifier: str, payload: dict[str, Any]) -> None:
        """追加可通过 SSE 重放的进度事件。"""
        with closing(self.connect()) as connection, connection:
            connection.execute(
                "INSERT INTO events(job_id, created, payload) VALUES (?, ?, ?)",
                (identifier, time.time(), json.dumps(payload, ensure_ascii=False)),
            )

    def events(self, identifier: str, after: int = 0) -> list[dict[str, Any]]:
        """按递增序号查询尚未交付的事件。"""
        with closing(self.connect()) as connection:
            rows = connection.execute(
                "SELECT * FROM events WHERE job_id=? AND sequence>? ORDER BY sequence",
                (identifier, after),
            ).fetchall()
        return [
            {
                "sequence": row["sequence"],
                "created": row["created"],
                **json.loads(row["payload"]),
            }
            for row in rows
        ]


class JobManager:
    """串行调度写入、研究与评测，避免 Qdrant 本地目录竞争。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.store = JobStore(settings.data_dir)
        self.queue: asyncio.Queue[str] = asyncio.Queue()
        self.worker: asyncio.Task | None = None
        self.active: asyncio.Task | None = None
        self.active_id: str | None = None
        self.closing = False

    async def start(self) -> None:
        """标记意外退出的任务并恢复尚未开始的队列。"""
        for job in reversed(self.store.list(1000)):
            if job["status"] == "running":
                self.store.update(
                    job["id"], "interrupted", error="应用重启，任务已保留，可恢复。"
                )
            elif job["status"] == "queued":
                await self.queue.put(job["id"])
        self.worker = asyncio.create_task(self._work())

    async def close(self) -> None:
        """停止工作循环，保留任务及检查点供下次恢复。"""
        self.closing = True
        if self.active and not self.active.done():
            if self.store.get(self.active_id)["kind"] in {
                "ingest",
                "embed",
                "import",
                "folder",
                "collection",
            }:
                # 工作线程不能安全地强制停止，等待当前事务完成。
                await asyncio.gather(self.active, return_exceptions=True)
            else:
                self.active.cancel()
        if self.worker:
            self.worker.cancel()
            await asyncio.gather(self.worker, return_exceptions=True)

    async def submit(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        """保存并排队一个新任务。"""
        job = self.store.create(kind, payload)
        await self.queue.put(job["id"])
        return job

    async def cancel(self, identifier: str) -> dict[str, Any]:
        """取消排队或可中断研究；写入中的入库任务不强制终止。"""
        job = self.store.get(identifier)
        if job["status"] == "queued":
            self.store.update(identifier, "cancelled")
        elif identifier == self.active_id and self.active:
            if job["kind"] in {"ingest", "embed", "import", "folder", "collection"}:
                raise ValueError("入库已经开始，请等待当前文件处理完成。")
            self.active.cancel()
        return self.store.get(identifier)

    async def retry(self, identifier: str) -> dict[str, Any]:
        """重试失败操作，研究任务优先恢复同一会话检查点。"""
        job = self.store.get(identifier)
        if job["status"] not in {"failed", "interrupted", "cancelled"}:
            raise ValueError("只有失败、中断或取消的任务可以重试。")
        payload = dict(job["payload"])
        if job["kind"] == "research":
            payload["resume"] = True
        return await self.submit(job["kind"], payload)

    async def _work(self) -> None:
        while not self.closing:
            identifier = await self.queue.get()
            try:
                if self.store.get(identifier)["status"] != "queued":
                    continue
                self.active_id = identifier
                self.store.update(identifier, "running")
                self.active = asyncio.create_task(self._execute(identifier))
                try:
                    result = await self.active
                except asyncio.CancelledError:
                    self.store.update(
                        identifier, "interrupted", error="任务已暂停，检查点已保留。"
                    )
                    if self.closing:
                        return
                except Exception as error:
                    message = failure_feedback(
                        error,
                        (
                            self.settings.deepseek_api_key,
                            self.settings.embedding_api_key,
                            self.settings.tavily_api_key,
                        ),
                    )[:1600]
                    self.store.update(identifier, "failed", error=message)
                else:
                    self.store.update(identifier, "completed", result=result)
            finally:
                self.active_id, self.active = None, None
                self.queue.task_done()

    async def _execute(self, identifier: str) -> dict[str, Any]:
        job = self.store.get(identifier)
        payload = job["payload"]

        async def event(value: dict[str, Any]) -> None:
            self.store.event(identifier, value)

        if job["kind"] == "research":
            from papertrail.runtime import run_question
            from papertrail.sessions import SessionStore

            question = payload.get("question")
            if payload.get("resume"):
                saved = SessionStore(self.settings.data_dir).get(payload["thread_id"])
                if saved and saved.get("status") in {"failed", "paused", "running"}:
                    question = None
                elif not question:
                    raise ValueError("没有可恢复的检查点或原始问题。")
                else:
                    await event({"message": "尚无已提交检查点，重新执行原始问题。"})
            return await run_question(
                self.settings,
                question,
                thread_id=payload["thread_id"],
                paper_ids=payload.get("paper_ids"),
                source_mode=payload.get("source_mode", "local"),
                task_type=payload.get("task_type", "answer"),
                folder_id=payload.get("folder_id"),
                on_event=event,
                job_id=identifier,
                knowledge_base_id=payload.get("knowledge_base_id"),
            )
        if job["kind"] == "folder":
            from papertrail.folders import FolderLibrary
            from papertrail.knowledge_bases import KnowledgeBaseRegistry

            result = await asyncio.to_thread(
                FolderLibrary(self.settings).sync,
                payload["path"],
                payload.get("keyword_only", False),
                lambda value: self.store.event(identifier, value),
                max_files=payload.get("max_files", 500),
                name=payload.get("collection_name"),
            )
            KnowledgeBaseRegistry(self.settings.data_dir).add_papers(
                payload.get("knowledge_base_id", "default"),
                [item["paper_id"] for item in result["files"] if item["paper_id"]],
            )
            return result
        if job["kind"] == "collection":
            from papertrail.folders import FolderLibrary
            from papertrail.knowledge_bases import KnowledgeBaseRegistry

            result = await asyncio.to_thread(
                FolderLibrary(self.settings).import_files,
                payload["paths"],
                payload["folder_id"],
                payload.get("keyword_only", False),
                lambda value: self.store.event(identifier, value),
            )
            KnowledgeBaseRegistry(self.settings.data_dir).add_papers(
                payload.get("knowledge_base_id", "default"),
                [item["paper_id"] for item in result["files"] if item["paper_id"]],
            )
            return result
        if job["kind"] in {"ingest", "embed", "import"}:
            path = Path(payload["path"]) if payload.get("path") else None
            title = payload.get("title")
            if job["kind"] == "import":
                from papertrail.scholarly import ScholarlySearch

                await event({"node": "download", "status": "running"})
                path, title = await ScholarlySearch(self.settings).download(
                    payload["arxiv_id"]
                )
            await event(
                {
                    "node": "ingest",
                    "status": "running",
                    "message": "正在解析与向量化，重复片段复用缓存",
                }
            )

            def write() -> dict[str, Any]:
                library = PaperLibrary(self.settings)
                try:
                    if job["kind"] == "embed":
                        return {"processed_chunks": library.embed_pending()}
                    return library.ingest(
                        path,
                        payload.get("keyword_only", False),
                        title,
                        fallback_title=Path(payload.get("filename", "paper")).stem,
                    )
                finally:
                    library.close()

            result = await asyncio.to_thread(write)
            if result.get("paper_id") and payload.get("knowledge_base_id"):
                from papertrail.knowledge_bases import KnowledgeBaseRegistry

                KnowledgeBaseRegistry(self.settings.data_dir).add_papers(
                    payload["knowledge_base_id"], [result["paper_id"]]
                )
            return result
        if job["kind"] == "discover":
            from papertrail.mcp_client import connect_scholarly

            await event({"node": "discover", "status": "running"})
            async with connect_scholarly(self.settings) as client:
                return await client.call(
                    "search_papers",
                    {
                        "query": payload["query"],
                        "limit": 8,
                        "provider": payload.get("provider", "both"),
                    },
                )
        if job["kind"] == "evaluate":
            from papertrail.evaluation import evaluate_retrieval

            return await evaluate_retrieval(
                self.settings, payload.get("mode", "all"), on_event=event
            )
        raise ValueError("不支持的后台任务类型。")
