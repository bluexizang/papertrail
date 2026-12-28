"""本地研究工作台 API、静态界面与实时任务事件。"""

from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import threading
import uuid
import webbrowser
from contextlib import asynccontextmanager
from importlib import metadata
from pathlib import Path
from typing import Any, AsyncIterator, Literal

from pydantic import BaseModel, Field, ValidationError, model_validator
from starlette.applications import Starlette
from starlette.datastructures import FormData, QueryParams
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from papertrail import __version__
from papertrail.config import ROOT, Settings
from papertrail.desktop_project import learning_endpoint, project_endpoint
from papertrail.errors import error_summary
from papertrail.jobs import TERMINAL, JobManager
from papertrail.knowledge_scope import (
    check_resume_scope,
    import_target,
    knowledge_ids,
    normalized_scope,
    single_knowledge_base,
)
from papertrail.library import PaperLibrary
from papertrail.sessions import SessionStore
from papertrail.uploads import clean_collection_name, validated_files


class ResearchRequest(BaseModel):
    """验证浏览器提交的研究任务。"""

    question: str = Field(min_length=1, max_length=8000)
    paper_ids: list[str] | None = Field(default=None, max_length=500)
    source_mode: Literal["local", "combined", "online"] = "local"
    task_type: Literal["answer", "compare", "review"] = "answer"
    thread_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    folder_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{24}$")
    knowledge_base_id: str | None = Field(
        default=None, pattern=r"^(default|[a-f0-9]{24})$"
    )

    @model_validator(mode="before")
    @classmethod
    def preserve_knowledge_scope(cls, data: Any) -> Any:
        """在忽略额外字段前把新旧选库格式转换为当前请求支持的字段。

        Parameters
        ----------
        data : Any
            浏览器提交的原始数据。未选库时沿用按论文确定范围的语义。

        Returns
        -------
        Any
            交给字段校验的请求。无法完整表达的范围必须拒绝。
        """
        if not isinstance(data, dict):
            return data
        return normalized_scope(data, multiple="knowledge_base_ids" in cls.model_fields)


def _requested_libraries(params: QueryParams | FormData, *, upload: bool) -> list[str]:
    """解析查询串或表单，拒绝被同名参数覆盖的单选范围。"""
    single = params.getlist("knowledge_base_id")
    selected = params.getlist("knowledge_base_ids")
    if len(single) > 1 or any(not isinstance(k, str) for k in single + selected):
        raise ValueError("请只指定一个知识库编号，或使用编号列表。")
    if single == ["all"] and not selected and not upload:
        return []
    # 兼容旧桌面发来的逗号分隔范围。复数键还可用多个同名参数表达。
    identifiers = [k for item in selected for k in item.split(",")]
    fields: dict[str, Any] = {}
    if single:
        if "," in single[0] and not selected and not upload:
            identifiers = single[0].split(",")
        else:
            fields["knowledge_base_id"] = single[0]
    if selected or identifiers:
        fields["knowledge_base_ids"] = identifiers
    multiple = not upload and "knowledge_base_ids" in ResearchRequest.model_fields
    return knowledge_ids(fields, multiple=multiple)


class DesktopImportRequest(BaseModel):
    """约束桌面原生选择器提交的文件批次与目标引用库。"""

    paths: list[str] = Field(min_length=1, max_length=50)
    folder_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{24}$")
    collection_name: str = Field(default="", max_length=100)
    keyword_only: bool = False
    knowledge_base_id: str = Field(
        default="default", pattern=r"^(default|[a-f0-9]{24})$"
    )


def safe_job(job: dict[str, Any]) -> dict[str, Any]:
    """只向浏览器暴露任务需要的参数，隐藏上传临时绝对路径。"""
    job["payload"] = {
        key: value
        for key, value in job["payload"].items()
        if key not in {"path", "paths"}
    }
    return job


def create_app(settings: Settings) -> Starlette:
    """构建仅供本机使用的研究应用。

    Parameters
    ----------
    settings : Settings
        服务端持有的 API 配置，不返回密钥给前端。

    Returns
    -------
    Starlette
        提供页面、文件与后台任务 API 的应用。
    """
    manager = JobManager(settings)

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        await manager.start()
        try:
            yield
        finally:
            await manager.close()

    def library() -> PaperLibrary:
        return PaperLibrary(settings)

    def session_store() -> SessionStore:
        """按当前会话窗口与额度配置创建持久化入口。"""

        return SessionStore(
            settings.data_dir,
            settings.max_context_characters,
            settings.session_token_budget,
        )

    async def index(request: Request) -> Response:
        return FileResponse(ROOT / "papertrail" / "static" / "index.html")

    async def health(request: Request) -> Response:
        instance = library()
        try:
            papers = instance.list_papers()
        finally:
            instance.close()
        return JSONResponse(
            {
                "app": "papertrail",
                "version": __version__,
                "ready": True,
                "paper_count": len(papers),
                "chunk_count": sum(item["chunk_count"] for item in papers),
                "chat_model": settings.deepseek_model,
                "embedding_model": settings.embedding_model,
                "embedding_dimensions": settings.embedding_dimensions,
                "chat_configured": bool(settings.deepseek_api_key),
                "embedding_configured": settings.embedding_enabled,
                "versions": {
                    name: metadata.version(name)
                    for name in (
                        "langchain",
                        "langgraph",
                        "langgraph-checkpoint-sqlite",
                        "langchain-core",
                        "langchain-openai",
                        "mcp",
                        "qdrant-client",
                    )
                },
            }
        )

    async def papers(request: Request) -> Response:
        selected = _requested_libraries(request.query_params, upload=False)
        instance = library()
        try:
            result = instance.list_papers()
        finally:
            instance.close()
        if selected:
            from papertrail.knowledge_bases import KnowledgeBaseRegistry

            membership = KnowledgeBaseRegistry(settings.data_dir)
            allowed = {pid for key in selected for pid in membership.paper_ids(key)}
            result = [item for item in result if item["paper_id"] in allowed]
        return JSONResponse({"papers": result})

    async def knowledge_bases(request: Request) -> Response:
        from papertrail.knowledge_bases import KnowledgeBaseRegistry

        registry = KnowledgeBaseRegistry(settings.data_dir)
        instance = library()
        try:
            papers_in_index = [item["paper_id"] for item in instance.list_papers()]
        finally:
            instance.close()
        if request.method == "GET":
            return JSONResponse({"knowledge_bases": registry.list(papers_in_index)})
        body = await request.json()
        return JSONResponse(
            {"knowledge_base": registry.create(str(body.get("name", "")))},
            status_code=201,
        )

    async def knowledge_base(request: Request) -> Response:
        from papertrail.knowledge_bases import KnowledgeBaseRegistry

        identifier = request.path_params["knowledge_base_id"]
        if manager.store.uses_library(knowledge_base_id=identifier):
            raise ValueError("该知识库正在被研究或导入任务使用，请任务结束后再删除。")
        return JSONResponse(KnowledgeBaseRegistry(settings.data_dir).delete(identifier))

    async def sessions(request: Request) -> Response:
        return JSONResponse({"sessions": session_store().list_sessions(100)})

    async def session(request: Request) -> Response:
        store = session_store()
        identifier = request.path_params["session_id"]
        saved = store.get(identifier)
        if saved is None:
            raise ValueError("未找到该研究会话。")
        if saved.get("status") == "paused":
            check_resume_scope(
                saved, multiple="knowledge_base_ids" in ResearchRequest.model_fields
            )
        limit = min(100, max(1, int(request.query_params.get("limit", "30"))))
        return JSONResponse(
            {
                "id": identifier,
                "status": saved.get("status"),
                "scope": normalized_scope(
                    saved.get("scope", {}),
                    multiple="knowledge_base_ids" in ResearchRequest.model_fields,
                ),
                "preferences": {
                    "deepseek_thinking": store.preferences(identifier).get(
                        "deepseek_thinking", settings.deepseek_thinking
                    )
                },
                "context_metrics": saved.get("context_metrics", {}),
                "notes": saved.get("notes", {}),
                "budget": store.budget(identifier, saved),
                "history": store.history(identifier, limit),
                "details": store.history_details(identifier, min(limit, 20)),
            }
        )

    async def session_preferences(request: Request) -> Response:
        store = session_store()
        body = await request.json()
        return JSONResponse(
            {
                "preferences": store.set_preference(
                    request.path_params["session_id"],
                    "deepseek_thinking",
                    body.get("deepseek_thinking"),
                )
            }
        )

    async def session_budget(request: Request) -> Response:
        from papertrail.budgets import default_limits

        store = session_store()
        identifier = request.path_params["session_id"]
        body = await request.json()
        operation, resource = body.get("operation"), body.get("resource")
        if operation not in {"add", "set"}:
            raise ValueError("预算操作应为 add 或 set。")
        saved = store.adjust_budget(
            identifier,
            str(resource),
            int(body.get("amount", 0)),
            replace_value=operation == "set",
            defaults={
                **default_limits(settings),
                "tokens": settings.turn_token_budget,
            },
        )
        job = None
        if (
            saved.get("status") == "paused"
            and saved.get("result", {}).get("kind") == "paused"
        ):
            job = await manager.submit(
                "research",
                {
                    "thread_id": identifier,
                    "question": None,
                    "resume": True,
                    "source_mode": saved.get("scope", {}).get("source_mode", "local"),
                    "folder_id": saved.get("scope", {}).get("folder_id"),
                    "paper_ids": saved.get("scope", {}).get("paper_ids"),
                    "knowledge_base_id": single_knowledge_base(saved.get("scope", {})),
                },
                resume_turn=saved.get("turn_id"),
            )
        return JSONResponse(
            {
                "budget": store.budget(identifier, saved),
                "job": safe_job(job) if job else None,
            }
        )

    async def passage(request: Request) -> Response:
        instance = library()
        try:
            value = instance.read_passage(request.query_params.get("id", ""))
        finally:
            instance.close()
        return JSONResponse(value)

    async def pdf(request: Request) -> Response:
        identifier = request.path_params["paper_id"]
        if not re.fullmatch(r"[a-f0-9]{64}", identifier):
            raise HTTPException(404, "未找到论文。")
        instance = library()
        try:
            record = instance.get_paper(identifier)
        finally:
            instance.close()
        path = (settings.data_dir / "papers" / record["filename"]).resolve()
        if (
            not path.is_relative_to((settings.data_dir / "papers").resolve())
            or not path.is_file()
        ):
            raise HTTPException(404, "原始 PDF 不可用。")
        return FileResponse(
            path,
            media_type="application/pdf" if path.suffix == ".pdf" else "text/plain",
            filename=record["title"] + path.suffix,
            content_disposition_type="inline",
        )

    async def folders(request: Request) -> Response:
        from papertrail.folders import FolderLibrary

        registry = FolderLibrary(settings)
        if request.method == "DELETE":
            identifier = request.path_params["folder_id"]
            if manager.store.uses_library(folder_id=identifier):
                raise ValueError(
                    "该 RAG 库正在被研究或同步任务使用，请任务结束后再删除。"
                )
            return JSONResponse(registry.delete_collection(identifier))
        if request.method == "GET":
            return JSONResponse({"folders": registry.list()})
        body = await request.json()
        if "name" in body and not body.get("path") and not body.get("folder_id"):
            return JSONResponse(
                {"folder": registry.create_collection(str(body["name"]))},
                status_code=201,
            )
        if body.get("folder_id"):
            body["path"] = registry.get(str(body["folder_id"]))["path"]
        from papertrail.knowledge_bases import KnowledgeBaseRegistry

        knowledge_base_id = import_target(body)
        KnowledgeBaseRegistry(settings.data_dir).paper_ids(knowledge_base_id)
        path = str(body.get("path", "")).strip()
        if not path or not Path(path).expanduser().is_dir():
            raise ValueError("请选择存在的本地知识库文件夹。")
        payload = {
            "path": str(Path(path).expanduser().resolve()),
            "folder_name": Path(path).name,
            "keyword_only": bool(body.get("keyword_only", False)),
            "max_files": 50 if body.get("desktop_import") else 500,
            "knowledge_base_id": knowledge_base_id,
        }
        if body.get("collection_name") is not None:
            payload["collection_name"] = clean_collection_name(
                str(body["collection_name"])
            )
            payload["folder_name"] = payload["collection_name"]
        return JSONResponse(
            safe_job(await manager.submit("folder", payload)), status_code=202
        )

    async def import_desktop_files(request: Request) -> Response:
        """将桌面选择的最多 50 份文件加入一个独立引用库的串行任务。"""
        from papertrail.folders import FolderLibrary

        incoming = await request.json()
        if isinstance(incoming, dict):
            incoming["knowledge_base_id"] = import_target(incoming)
        body = DesktopImportRequest.model_validate(incoming)
        from papertrail.knowledge_bases import KnowledgeBaseRegistry

        KnowledgeBaseRegistry(settings.data_dir).paper_ids(body.knowledge_base_id)
        paths = await asyncio.to_thread(validated_files, body.paths)
        registry = FolderLibrary(settings)
        if body.folder_id:
            registry.collection_target(body.folder_id)
            folder = registry.get(body.folder_id)
        else:
            folder = registry.create_collection(body.collection_name)
        job = await manager.submit(
            "collection",
            {
                "paths": [str(path) for path in paths],
                "filenames": [path.name for path in paths],
                "folder_id": folder["id"],
                "folder_name": folder["name"],
                "keyword_only": body.keyword_only,
                "knowledge_base_id": body.knowledge_base_id,
            },
        )
        return JSONResponse(safe_job(job), status_code=202)

    async def upload(request: Request) -> Response:
        length = int(request.headers.get("content-length", "0"))
        if length > 102 * 1024 * 1024:
            raise HTTPException(413, "单个 PDF 不能超过 100 MiB。")
        async with request.form(
            max_files=1, max_fields=5, max_part_size=102 * 1024 * 1024
        ) as form:
            destinations = _requested_libraries(form, upload=True)
            knowledge_base_id = destinations[0] if destinations else "default"
            uploaded = form.get("file")
            if uploaded is None or not hasattr(uploaded, "read"):
                raise ValueError("请选择一个 PDF。")
            filename = (
                str(uploaded.filename or "paper.pdf").replace("\\", "/").split("/")[-1]
            )
            if not filename.lower().endswith(".pdf"):
                raise ValueError("只支持 PDF 文件。")
            directory = settings.data_dir / "uploads"
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / (uuid.uuid4().hex + ".pdf")
            size = 0
            try:
                with path.open("wb") as output:
                    while chunk := await uploaded.read(256 * 1024):
                        size += len(chunk)
                        if size > 100 * 1024 * 1024:
                            raise ValueError("PDF 超过 100 MiB。")
                        output.write(chunk)
                with path.open("rb") as source:
                    if source.read(4) != b"%PDF":
                        raise ValueError("文件内容不是有效 PDF。")
                from papertrail.knowledge_bases import KnowledgeBaseRegistry

                KnowledgeBaseRegistry(settings.data_dir).paper_ids(knowledge_base_id)
                job = await manager.submit(
                    "ingest",
                    {
                        "path": str(path),
                        "filename": filename,
                        "title": str(form["title"])[:300]
                        if form.get("title")
                        else None,
                        "keyword_only": str(form.get("keyword_only", "false"))
                        == "true",
                        "knowledge_base_id": knowledge_base_id,
                    },
                )
            except BaseException:
                path.unlink(missing_ok=True)
                raise
        return JSONResponse(safe_job(job), status_code=202)

    async def preview(request: Request) -> Response:
        from papertrail.pdf_preview import render_page

        identifier = request.path_params["paper_id"]
        page = request.path_params["page"]
        if not re.fullmatch(r"[a-f0-9]{64}", identifier):
            raise HTTPException(404, "未找到论文。")
        instance = library()
        try:
            record = instance.get_paper(identifier)
        finally:
            instance.close()
        if not 1 <= page <= record["page_count"]:
            raise HTTPException(404, "该论文没有此页。")
        source = (settings.data_dir / "papers" / record["filename"]).resolve()
        if not source.is_relative_to((settings.data_dir / "papers").resolve()):
            raise HTTPException(404, "原始 PDF 不可用。")
        destination = settings.data_dir / "previews" / identifier / f"{page}.png"
        rendered = await asyncio.to_thread(render_page, source, destination, page)
        return FileResponse(rendered, media_type="image/png")

    async def jobs(request: Request) -> Response:
        return JSONResponse({"jobs": [safe_job(job) for job in manager.store.list()]})

    async def job_detail(request: Request) -> Response:
        job = manager.store.get(request.path_params["job_id"])
        if job["kind"] == "research":
            job["payload"] = normalized_scope(
                job["payload"],
                multiple="knowledge_base_ids" in ResearchRequest.model_fields,
            )
        return JSONResponse(safe_job(job))

    async def research(request: Request) -> Response:
        from papertrail.knowledge_bases import KnowledgeBaseRegistry

        body = ResearchRequest.model_validate(await request.json())
        if not body.question.strip():
            raise ValueError("请填写研究问题。")
        payload = body.model_dump()
        if body.knowledge_base_id:
            knowledge_base_papers = set(
                KnowledgeBaseRegistry(settings.data_dir).paper_ids(
                    body.knowledge_base_id
                )
            )
            if body.paper_ids is not None and not set(body.paper_ids).issubset(
                knowledge_base_papers
            ):
                raise ValueError("所选论文不属于当前知识库。")
            if body.paper_ids is None:
                payload["paper_ids"] = sorted(knowledge_base_papers)
        payload["thread_id"] = body.thread_id or uuid.uuid4().hex
        return JSONResponse(
            safe_job(await manager.submit("research", payload)), status_code=202
        )

    async def discover(request: Request) -> Response:
        body = await request.json()
        query = str(body.get("query", "")).strip()
        provider = body.get("provider", "both")
        if not 1 <= len(query) <= 500 or provider not in {"arxiv", "crossref", "both"}:
            raise ValueError("请填写有效关键词并选择来源。")
        return JSONResponse(
            safe_job(
                await manager.submit("discover", {"query": query, "provider": provider})
            ),
            status_code=202,
        )

    async def import_paper(request: Request) -> Response:
        from papertrail.knowledge_bases import KnowledgeBaseRegistry
        from papertrail.scholarly import ARXIV_ID

        body = await request.json()
        identifier = str(body.get("arxiv_id", ""))
        if not ARXIV_ID.fullmatch(identifier):
            raise ValueError("请选择 arXiv 文献或填写有效 arXiv ID。")
        knowledge_base_id = import_target(body)
        KnowledgeBaseRegistry(settings.data_dir).paper_ids(knowledge_base_id)
        return JSONResponse(
            safe_job(
                await manager.submit(
                    "import",
                    {
                        "arxiv_id": identifier,
                        "knowledge_base_id": knowledge_base_id,
                    },
                )
            ),
            status_code=202,
        )

    async def evaluate(request: Request) -> Response:
        body = await request.json()
        mode = body.get("mode", "all")
        if mode not in {"keyword", "dense", "hybrid", "all"}:
            raise ValueError("评测模式不合法。")
        return JSONResponse(
            safe_job(await manager.submit("evaluate", {"mode": mode})), status_code=202
        )

    async def embed(request: Request) -> Response:
        return JSONResponse(
            safe_job(await manager.submit("embed", {})), status_code=202
        )

    async def retry(request: Request) -> Response:
        return JSONResponse(
            safe_job(await manager.retry(request.path_params["job_id"])),
            status_code=202,
        )

    async def cancel(request: Request) -> Response:
        return JSONResponse(
            safe_job(await manager.cancel(request.path_params["job_id"]))
        )

    async def events(request: Request) -> Response:
        identifier = request.path_params["job_id"]
        initial = manager.store.get(identifier)
        raw = request.headers.get(
            "last-event-id", request.query_params.get("after", "0")
        )
        if not re.fullmatch(r"[0-9]{1,19}", raw) or int(raw) > 2**63 - 1:
            raise ValueError("事件游标必须是有效的非负整数。")
        after = int(raw)

        async def stream() -> AsyncIterator[str]:
            cursor = after
            status = initial["status"]
            while not await request.is_disconnected():
                # 终态和尾事件原子提交。先看状态，再读取该状态之前的全部事件。
                for event in manager.store.events(identifier, cursor):
                    cursor = event["sequence"]
                    encoded = json.dumps(event, ensure_ascii=False)
                    yield f"id: {cursor}\ndata: {encoded}\n\n"
                if status in TERMINAL:
                    yield "event: done\ndata: {}\n\n"
                    return
                yield ": heartbeat\n\n"
                await asyncio.sleep(0.7)
                status = manager.store.get(identifier)["status"]

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def download_report(request: Request) -> Response:
        job = manager.store.get(request.path_params["job_id"])
        result = job.get("result") or {}
        report = result.get("report")
        if not report:
            raise ValueError("该任务没有可下载报告。")
        path = Path(report).resolve()
        if not path.is_relative_to((ROOT / "outputs").resolve()) or not path.is_file():
            raise HTTPException(404, "报告文件不可用。")
        return FileResponse(path, filename="PaperTrail-" + job["id"][:8] + path.suffix)

    async def exception_handler(request: Request, error: Exception) -> Response:
        message = error_summary(
            error, (settings.deepseek_api_key, settings.embedding_api_key)
        )
        if isinstance(error, HTTPException):
            return JSONResponse(
                {"error": str(error.detail)}, status_code=error.status_code
            )
        return JSONResponse(
            {"error": message[:1200]},
            status_code=400
            if isinstance(error, (ValueError, ValidationError))
            else 500,
        )

    routes = [
        Route("/", index),
        Route("/api/health", health),
        Route("/api/papers", papers),
        Route("/api/knowledge-bases", knowledge_bases, methods=["GET", "POST"]),
        Route(
            "/api/knowledge-bases/{knowledge_base_id}",
            knowledge_base,
            methods=["DELETE"],
        ),
        Route("/api/sessions", sessions),
        Route("/api/sessions/{session_id}", session),
        Route(
            "/api/sessions/{session_id}/project",
            project_endpoint(settings.data_dir / "projects.sqlite3"),
        ),
        Route(
            "/api/sessions/{session_id}/project/learning",
            learning_endpoint(settings.data_dir / "projects.sqlite3"),
            methods=["POST"],
        ),
        Route(
            "/api/sessions/{session_id}/preferences",
            session_preferences,
            methods=["POST"],
        ),
        Route("/api/sessions/{session_id}/budget", session_budget, methods=["POST"]),
        Route("/api/passages", passage),
        Route("/api/papers/{paper_id}/pdf", pdf),
        Route("/api/papers/{paper_id}/source", pdf),
        Route("/api/folders", folders, methods=["GET", "POST"]),
        Route("/api/folders/{folder_id}", folders, methods=["DELETE"]),
        Route("/api/collections/import", import_desktop_files, methods=["POST"]),
        Route("/api/papers/{paper_id}/pages/{page:int}.png", preview),
        Route("/api/upload", upload, methods=["POST"]),
        Route("/api/jobs", jobs),
        Route("/api/jobs/{job_id}", job_detail),
        Route("/api/jobs/{job_id}/events", events),
        Route("/api/jobs/{job_id}/retry", retry, methods=["POST"]),
        Route("/api/jobs/{job_id}/cancel", cancel, methods=["POST"]),
        Route("/api/jobs/{job_id}/report", download_report),
        Route("/api/research", research, methods=["POST"]),
        Route("/api/discover", discover, methods=["POST"]),
        Route("/api/import", import_paper, methods=["POST"]),
        Route("/api/evaluate", evaluate, methods=["POST"]),
        Route("/api/embed", embed, methods=["POST"]),
        Mount("/static", app=StaticFiles(directory=ROOT / "papertrail" / "static")),
    ]
    app = Starlette(
        routes=routes,
        lifespan=lifespan,
        middleware=[
            Middleware(
                TrustedHostMiddleware,
                allowed_hosts=["localhost", "127.0.0.1", "testserver"],
            ),
        ],
        exception_handlers={
            Exception: exception_handler,
            ValueError: exception_handler,
            HTTPException: exception_handler,
        },
    )
    app.state.jobs = manager

    async def local_requests(request: Request, call_next: Any) -> Response:
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            allowed = {
                "http://" + request.headers.get("host", ""),
                "https://" + request.headers.get("host", ""),
            }
            if (origin and origin not in allowed) or request.headers.get(
                "x-papertrail-client"
            ) != "1":
                return JSONResponse(
                    {"error": "请从本机 PaperTrail 页面发起操作。"}, status_code=403
                )
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        return response

    app.add_middleware(BaseHTTPMiddleware, dispatch=local_requests)
    return app


def serve(settings: Settings, port: int = 8765, open_browser: bool = False) -> None:
    """仅监听回环地址，启动完整工作台并可打开浏览器。"""
    import httpx
    import uvicorn

    if not 1024 <= port <= 65535:
        raise ValueError("端口必须为 1024 到 65535。")
    try:
        response = httpx.get(f"http://127.0.0.1:{port}/api/health", timeout=1)
        if response.status_code == 200 and response.json().get("app") == "papertrail":
            if open_browser:
                webbrowser.open(f"http://127.0.0.1:{port}")
            print(f"PaperTrail 已在运行：http://127.0.0.1:{port}")
            return
    except (httpx.HTTPError, ValueError):
        pass
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))
    url = f"http://127.0.0.1:{port}"
    (ROOT / ".runtime").mkdir(exist_ok=True)
    (ROOT / ".runtime" / "app-runtime.json").write_text(
        json.dumps({"url": url, "pid": os.getpid()}), encoding="utf-8"
    )
    print(f"PaperTrail 研究工作台：{url}", flush=True)
    if open_browser:
        timer = threading.Timer(1.5, lambda: webbrowser.open(url))
        timer.daemon = True
        timer.start()
    uvicorn.run(
        create_app(settings),
        host="127.0.0.1",
        port=port,
        log_level="warning",
        timeout_keep_alive=5,
    )
