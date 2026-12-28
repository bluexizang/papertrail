"""持久化后台任务、实时事件与串行资源调度。"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any

from papertrail.config import Settings
from papertrail.errors import failure_feedback
from papertrail.knowledge_scope import (
    import_target,
    knowledge_ids,
    single_knowledge_base,
)
from papertrail.library import PaperLibrary
from papertrail.storage import open_sqlite

TERMINAL = {"completed", "failed", "cancelled", "interrupted"}
_LOGGER = logging.getLogger(__name__)


class JobStore:
    """将任务与事件写入 SQLite，页面刷新不丢失状态。"""

    def __init__(self, data_dir: Path) -> None:
        data_dir.mkdir(parents=True, exist_ok=True)
        self.path = data_dir / "jobs.sqlite3"
        with closing(open_sqlite(self.path, wal=True)) as connection, connection:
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
                CREATE TABLE IF NOT EXISTS job_attempts (
                    job_id TEXT PRIMARY KEY, retry_of TEXT UNIQUE,
                    started INTEGER NOT NULL DEFAULT 0, resume_turn TEXT
                );
                CREATE INDEX IF NOT EXISTS jobs_pending ON jobs(status, created);
            """)

    def connect(self) -> sqlite3.Connection:
        return open_sqlite(self.path)

    def create(
        self,
        kind: str,
        payload: dict[str, Any],
        *,
        resume_turn: str | None = None,
    ) -> dict[str, Any]:
        """创建排队任务，数据仅包含操作参数，不保存密钥。"""
        if kind == "research" and payload.get("resume") and not resume_turn:
            raise ValueError("没有可核验的原轮次，请核对会话后重新提交。")
        with closing(self.connect()) as connection, connection:
            identifier = self._enqueue(
                connection, kind, payload, resume_turn=resume_turn
            )
        return self.get(identifier)

    @staticmethod
    def _enqueue(
        connection: sqlite3.Connection,
        kind: str,
        payload: dict[str, Any],
        retry_of: str | None = None,
        resume_turn: str | None = None,
    ) -> str:
        """以同一事务保存任务、服务端生成的重试关系和排队事件。"""
        identifier = uuid.uuid4().hex
        now = time.time()
        connection.execute(
            "INSERT INTO jobs VALUES (?, ?, 'queued', ?, NULL, NULL, ?, ?)",
            (identifier, kind, json.dumps(payload, ensure_ascii=False), now, now),
        )
        connection.execute(
            "INSERT INTO job_attempts(job_id,retry_of,resume_turn) VALUES(?,?,?)",
            (identifier, retry_of, resume_turn),
        )
        JobStore._append_event(
            connection, identifier, {"status": "queued", "message": "任务已排队"}
        )
        return identifier

    def retry_once(self, identifier: str) -> tuple[str, bool]:
        """每次失败只创建一个直接后继。重复请求返回已有任务，不再次排队。"""
        with closing(self.connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT job_id FROM job_attempts WHERE retry_of=?", (identifier,)
            ).fetchone()
            if existing:
                return existing[0], False
            original = connection.execute(
                "SELECT j.kind,j.status,j.payload,a.started,a.resume_turn "
                "FROM jobs j LEFT JOIN job_attempts a ON j.id=a.job_id WHERE j.id=?",
                (identifier,),
            ).fetchone()
            if not original:
                raise ValueError("未找到该任务。")
            if original["status"] not in {"failed", "interrupted", "cancelled"}:
                raise ValueError("只有失败、中断或取消的任务可以重试。")
            if original["started"] is None:
                raise ValueError(
                    "旧任务缺少执行记录，无法确认是否已发送请求。请核对历史后重新提交。"
                )
            payload = json.loads(original["payload"])
            turn = original["resume_turn"]
            if original["kind"] == "research":
                knowledge_ids(payload, multiple=False)
                if original["started"]:
                    turn = turn or identifier
                payload["resume"] = bool(turn)
            child = self._enqueue(
                connection, original["kind"], payload, identifier, turn
            )
        return child, True

    def attempt(self, identifier: str) -> tuple[bool, str | None, str | None]:
        """只读取服务端建立的后继关系，不信任任务参数传入的轮次。"""
        with closing(self.connect()) as connection:
            row = connection.execute(
                "SELECT retry_of,resume_turn,job_id FROM job_attempts WHERE job_id=?",
                (identifier,),
            ).fetchone()
        return (bool(row[0]), row[1], row[2]) if row else (False, None, None)

    def pending(self) -> list[sqlite3.Row]:
        """恢复所有尚未结束的任务，不受界面最近记录数限制。"""
        with closing(self.connect()) as connection:
            return connection.execute(
                "SELECT id,status FROM jobs WHERE status IN ('queued','running') "
                "ORDER BY created,rowid"
            ).fetchall()

    def uses_library(
        self, *, knowledge_base_id: str | None = None, folder_id: str | None = None
    ) -> bool:
        """检查全部排队和执行中任务，避免界面分页遮住旧任务的引用。

        Parameters
        ----------
        knowledge_base_id, folder_id : str | None
            待删除的知识库或引用库编号，只指定一种。

        Returns
        -------
        bool
            查询时是否存在引用目标的活动任务。该检查不锁定后续入队。
        """
        if (knowledge_base_id is None) == (folder_id is None):
            raise ValueError("请指定一个待核对的资料库。")
        with closing(self.connect()) as connection:
            rows = connection.execute(
                "SELECT payload FROM jobs WHERE status IN ('queued','running')"
            )
            for row in rows:
                payload = json.loads(row["payload"])
                if folder_id is not None:
                    if payload.get("folder_id") == folder_id:
                        return True
                elif knowledge_base_id in knowledge_ids(payload, multiple=True):
                    return True
        return False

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
    ) -> bool:
        """原子提交有效状态及对应事件。迟到的完成结果不能覆盖终态。"""
        if status not in TERMINAL | {"running"}:
            raise ValueError("未知任务状态。")
        required = "queued" if status in {"running", "cancelled"} else "running"
        with closing(self.connect()) as connection, connection:
            changed = connection.execute(
                "UPDATE jobs SET status=?, result=?, error=?, updated=? "
                "WHERE id=? AND (status=? OR (status='queued' AND ?='failed'))",
                (
                    status,
                    json.dumps(result, ensure_ascii=False)
                    if result is not None
                    else None,
                    error,
                    time.time(),
                    identifier,
                    required,
                    status,
                ),
            ).rowcount
            if not changed:
                return False
            if status == "running":
                connection.execute(
                    "UPDATE job_attempts SET started=1 WHERE job_id=?", (identifier,)
                )
            self._append_event(
                connection, identifier, {"status": status, "error": error}
            )
        return True

    @staticmethod
    def _append_event(
        connection: sqlite3.Connection, identifier: str, payload: dict[str, Any]
    ) -> None:
        """事件由调用者与状态一起提交。"""
        connection.execute(
            "INSERT INTO events(job_id, created, payload) VALUES (?, ?, ?)",
            (identifier, time.time(), json.dumps(payload, ensure_ascii=False)),
        )

    def event(self, identifier: str, payload: dict[str, Any]) -> None:
        """追加可通过 SSE 重放的进度事件。"""
        with closing(self.connect()) as connection, connection:
            connection.execute(
                "INSERT INTO events(job_id,created,payload) SELECT id,?,? FROM jobs "
                "WHERE id=? AND status IN ('queued','running')",
                (time.time(), json.dumps(payload, ensure_ascii=False), identifier),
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
                **json.loads(row["payload"]),
                "sequence": row["sequence"],
                "created": row["created"],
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
        if self.worker and not self.worker.done():
            return
        self.closing = False
        for job in self.store.pending():
            if job["status"] == "running":
                self._persist_status(
                    job["id"], "interrupted", error="应用重启，重试前请核对执行记录。"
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

    async def submit(
        self,
        kind: str,
        payload: dict[str, Any],
        *,
        resume_turn: str | None = None,
    ) -> dict[str, Any]:
        """仅接受服务端从预算变更后的会话快照取得的恢复编号。"""
        job = self.store.create(kind, payload, resume_turn=resume_turn)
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
        child, created = self.store.retry_once(identifier)
        if created:
            await self.queue.put(child)
        return self.store.get(child)

    def _persist_status(
        self,
        identifier: str,
        status: str,
        *,
        result: Any = None,
        error: str | None = None,
    ) -> bool:
        """隔离单条任务的落库故障，最多补写一次终态，不重复执行任务。

        Returns
        -------
        bool
            仅在条件更新明确成功时返回真。领取结果不明时禁止进入执行器。
        """
        # 领取可能已提交但调用方未收到确认，此时不能根据 running 推断执行权。
        attempts = 1 if status == "running" else 2
        for _ in range(attempts):
            try:
                return self.store.update(identifier, status, result=result, error=error)
            except Exception as exc:
                # SQLite 异常或结果序列化错误可能包含用户数据，仅记录类型。
                _LOGGER.warning(
                    "任务 %s 写入 %s 异常 (%s)", identifier, status, type(exc).__name__
                )

        if status == "running":
            fallback = "failed"
            message = "领取任务时写入失败，本次未进入执行。请检查任务数据库。"
        elif status == "completed":
            fallback = "interrupted"
            message = (
                "操作已返回，但结果保存失败。请先核对实际产物和请求记录，避免重复执行。"
            )
        else:
            # 无法保存原终态时不伪造另一种执行结果，重启按持久状态核对。
            _LOGGER.error("任务 %s 的 %s 状态未获写入确认", identifier, status)
            return False
        try:
            self.store.update(identifier, fallback, error=message)
        except Exception as exc:
            _LOGGER.error(
                "任务 %s 的 %s 状态未获写入确认 (%s)",
                identifier,
                fallback,
                type(exc).__name__,
            )
        return False

    async def _work(self) -> None:
        while not self.closing:
            identifier = await self.queue.get()
            try:
                if not self._persist_status(identifier, "running"):
                    continue
                self.active_id = identifier
                self.active = asyncio.create_task(self._execute(identifier))
                try:
                    result = await self.active
                except asyncio.CancelledError:
                    self._persist_status(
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
                    self._persist_status(identifier, "failed", error=message)
                else:
                    self._persist_status(identifier, "completed", result=result)
            finally:
                self.active_id, self.active = None, None
                self.queue.task_done()

    async def _execute(self, identifier: str) -> dict[str, Any]:
        job = self.store.get(identifier)
        payload = job["payload"]
        if job["kind"] in {"folder", "collection", "ingest", "import"}:
            # 队列可跨版本恢复，先核对唯一写入目标，再下载或解析文件。
            if "knowledge_base_id" in payload or "knowledge_base_ids" in payload:
                payload["knowledge_base_id"] = import_target(payload)

        async def event(value: dict[str, Any]) -> None:
            self.store.event(identifier, value)

        if job["kind"] == "research":
            from papertrail.runtime import run_question

            retry, expected_turn, issued_id = self.store.attempt(identifier)
            question = payload.get("question")
            if expected_turn:
                question = None
            elif payload.get("resume") or not question:
                raise ValueError("没有可核验的原轮次或原始问题，请核对会话后重新提交。")
            return await run_question(
                self.settings,
                question,
                thread_id=payload["thread_id"],
                paper_ids=payload.get("paper_ids"),
                source_mode=payload.get("source_mode", "local"),
                task_type=payload.get("task_type", "answer"),
                folder_id=payload.get("folder_id"),
                on_event=event,
                job_turn_id=expected_turn or issued_id,
                retry_unstarted=retry and not expected_turn,
                job_id=identifier,
                knowledge_base_id=single_knowledge_base(payload),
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
