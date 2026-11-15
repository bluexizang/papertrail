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

from pydantic import BaseModel, Field, ValidationError
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from papertrail.config import ROOT, Settings
from papertrail.errors import error_summary
from papertrail.jobs import TERMINAL, JobManager
from papertrail.library import PaperLibrary


class ResearchRequest(BaseModel):
    """验证浏览器提交的研究任务。"""

    question: str = Field(min_length=1, max_length=2000)
    paper_ids: list[str] | None = Field(default=None, max_length=5)
    source_mode: Literal["local", "combined", "online"] = "local"
    task_type: Literal["answer", "compare", "review"] = "answer"
    thread_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    folder_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{24}$")


def safe_job(job: dict[str, Any]) -> dict[str, Any]:
    """只向浏览器暴露任务需要的参数，隐藏上传临时绝对路径。"""
    job["payload"] = {
        key: value for key, value in job["payload"].items() if key != "path"
    }
    return job


def create_app(settings: Settings, load_history: bool = True) -> Starlette:
    """构建仅供本机使用的研究应用。

    Parameters
    ----------
    settings : Settings
        服务端持有的 API 配置，不返回密钥给前端。
    load_history : bool
        是否导入已有命令行任务的真实结果记录。

    Returns
    -------
    Starlette
        提供页面、文件与后台任务 API 的应用。
    """
    manager = JobManager(settings)

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        if load_history:
            existing = {
                job["payload"].get("thread_id") for job in manager.store.list(1000)
            }
            for path in sorted((ROOT / "outputs").glob("*/trace.json")):
                try:
                    record = json.loads(path.read_text(encoding="utf-8"))
                    thread_id = record.get("thread_id", "")
                    if thread_id in existing or not re.fullmatch(
                        r"[A-Za-z0-9_-]{1,64}", thread_id
                    ):
                        continue
                    job = manager.store.create(
                        "research",
                        {
                            "question": record["question"],
                            "thread_id": thread_id,
                            "source_mode": record.get("source_mode", "local"),
                            "task_type": record.get("task_type", "answer"),
                            "folder_id": record.get("folder_id"),
                            "paper_ids": record.get("paper_ids"),
                            "imported_history": True,
                        },
                    )
                    record["report"] = str(path.with_name("answer.md"))
                    manager.store.update(job["id"], "completed", result=record)
                except (ValueError, KeyError, OSError):
                    continue
        await manager.start()
        try:
            yield
        finally:
            await manager.close()

    def library() -> PaperLibrary:
        return PaperLibrary(settings)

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
                "version": "0.3.0",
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
                    for name in ("langchain", "langgraph", "mcp", "qdrant-client")
                },
            }
        )

    async def papers(request: Request) -> Response:
        instance = library()
        try:
            result = instance.list_papers()
        finally:
            instance.close()
        return JSONResponse({"papers": result})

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

        if request.method == "GET":
            return JSONResponse({"folders": FolderLibrary(settings).list()})
        body = await request.json()
        path = str(body.get("path", "")).strip()
        if not path or not Path(path).expanduser().is_dir():
            raise ValueError("请选择存在的本地知识库文件夹。")
        payload = {
            "path": str(Path(path).expanduser().resolve()),
            "folder_name": Path(path).name,
            "keyword_only": bool(body.get("keyword_only", False)),
        }
        return JSONResponse(
            safe_job(await manager.submit("folder", payload)), status_code=202
        )

    async def upload(request: Request) -> Response:
        length = int(request.headers.get("content-length", "0"))
        if length > 102 * 1024 * 1024:
            raise HTTPException(413, "单个 PDF 不能超过 100 MiB。")
        async with request.form(
            max_files=1, max_fields=5, max_part_size=102 * 1024 * 1024
        ) as form:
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
        return JSONResponse(safe_job(job))

    async def research(request: Request) -> Response:
        body = ResearchRequest.model_validate(await request.json())
        if not body.question.strip():
            raise ValueError("请填写研究问题。")
        payload = body.model_dump()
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
        from papertrail.scholarly import ARXIV_ID

        body = await request.json()
        identifier = str(body.get("arxiv_id", ""))
        if not ARXIV_ID.fullmatch(identifier):
            raise ValueError("请选择 arXiv 文献或填写有效 arXiv ID。")
        return JSONResponse(
            safe_job(await manager.submit("import", {"arxiv_id": identifier})),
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
        manager.store.get(identifier)
        after = int(
            request.headers.get("last-event-id", request.query_params.get("after", "0"))
        )

        async def stream() -> AsyncIterator[str]:
            cursor = after
            while not await request.is_disconnected():
                for event in manager.store.events(identifier, cursor):
                    cursor = event["sequence"]
                    encoded = json.dumps(event, ensure_ascii=False)
                    yield f"id: {cursor}\ndata: {encoded}\n\n"
                if manager.store.get(identifier)["status"] in TERMINAL:
                    yield "event: done\ndata: {}\n\n"
                    return
                yield ": heartbeat\n\n"
                await asyncio.sleep(0.7)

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
        Route("/api/passages", passage),
        Route("/api/papers/{paper_id}/pdf", pdf),
        Route("/api/papers/{paper_id}/source", pdf),
        Route("/api/folders", folders, methods=["GET", "POST"]),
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
