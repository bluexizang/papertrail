"""将本地论文库通过真实 MCP stdio 协议提供给 Agent。"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Annotated, Any, AsyncIterator, Literal

from mcp.server.fastmcp import FastMCP
from pydantic import Field

from papertrail.config import Settings
from papertrail.knowledge_bases import KnowledgeBaseRegistry
from papertrail.library import PaperLibrary
from papertrail.scholarly import ARXIV_ID


def create_server(settings: Settings) -> FastMCP:
    """创建拥有独立资源生命周期的论文检索与导入服务。

    Parameters
    ----------
    settings : Settings
        论文库与云端向量接口配置。

    Returns
    -------
    FastMCP
        使用官方 MCP Python SDK 1.x 的服务实例。
    """
    library = PaperLibrary(settings)

    @asynccontextmanager
    async def lifespan(server: FastMCP) -> AsyncIterator[dict[str, Any]]:
        try:
            yield {}
        finally:
            library.close()

    server = FastMCP("PaperTrail Library", lifespan=lifespan)

    @server.tool()
    async def list_papers(
        paper_ids: list[str] | None = None, start: int = 0, limit: int = 50
    ) -> dict[str, Any]:
        """按当前范围分页浏览论文目录，返回 next_start。"""
        if start < 0 or not 1 <= limit <= 100:
            raise ValueError("start 不得为负，limit 需为 1–100。")
        papers = await asyncio.to_thread(library.list_papers)
        papers = [
            paper
            for paper in papers
            if paper_ids is None or paper["paper_id"] in paper_ids
        ]
        return {
            "papers": papers[start : start + limit],
            "total": len(papers),
            "next_start": start + limit if start + limit < len(papers) else None,
        }

    @server.tool()
    async def list_figures(paper_id: str) -> dict[str, Any]:
        """列出 PDF 中候选图注及物理页码；未识别的图可直接查看页面。"""
        return await asyncio.to_thread(library.list_figures, paper_id)

    @server.tool()
    async def view_pdf_page(
        paper_id: str, page: int, region: list[float] | None = None
    ) -> dict[str, Any]:
        """查看 PDF 物理页；region 可指定 0–1 归一化矩形局部。"""
        return await asyncio.to_thread(library.view_pdf_page, paper_id, page, region)

    @server.tool()
    async def read_figure(
        paper_id: str, page: int, region: list[float] | None = None
    ) -> dict[str, Any]:
        """阅读论文图所在页；已知图的局部时可提供归一化 region。"""
        return await asyncio.to_thread(library.view_pdf_page, paper_id, page, region)

    @server.tool()
    async def read_full_papers(
        paper_ids: Annotated[list[str], Field(min_length=1)],
    ) -> dict[str, Any]:
        """一次读取指定的一篇或多篇论文的全部已入库文字及引用 ID。"""
        return await asyncio.to_thread(library.read_full_papers, paper_ids)

    @server.tool()
    async def read_paper(
        paper_id: str, start: int = 0,
        limit: Annotated[int, Field(ge=1, le=8)] = 5,
        page: int | None = None,
    ) -> dict[str, Any]:
        """按页或顺序阅读论文及文本；start为片段偏移，limit取1—8。"""
        return await asyncio.to_thread(library.read_paper, paper_id, start, limit, page)

    @server.tool()
    async def read_neighbors(
        chunk_id: str, before: int = 1, after: int = 1
    ) -> dict[str, Any]:
        """读取某片段前后相邻原文。"""
        return await asyncio.to_thread(library.read_neighbors, chunk_id, before, after)

    @server.tool()
    async def find_in_paper(
        paper_id: str, query: str,
        limit: Annotated[int, Field(ge=1, le=8)] = 5,
    ) -> dict[str, Any]:
        """在指定论文内定位关键词，limit取1—8；可继续阅读相邻上下文。"""
        return await asyncio.to_thread(
            library.search, query, [paper_id], limit, "keyword"
        )

    @server.tool()
    async def search_passages(
        query: str,
        paper_ids: list[str] | None = None,
        top_k: Annotated[int, Field(ge=1, le=8)] = 5,
        mode: Literal["auto", "keyword", "dense", "hybrid"] = "auto",
    ) -> dict[str, Any]:
        """查找论文原文，top_k取1—8，返回来源ID与原文片段。"""
        return await asyncio.to_thread(library.search, query, paper_ids, top_k, mode)

    @server.tool()
    async def read_passage(chunk_id: str) -> dict[str, Any]:
        """根据真实检索结果中的 chunk_id 读取原文，不接受文件路径。"""
        passage = await asyncio.to_thread(library.read_passage, chunk_id)
        return {"passage": passage}

    @server.tool()
    async def get_paper(paper_id: str) -> dict[str, Any]:
        """读取论文标题、页数和入库元数据。"""
        paper = await asyncio.to_thread(library.get_paper, paper_id)
        return {"paper": paper}

    @server.tool()
    async def import_downloaded_paper(
        arxiv_id: str, knowledge_base_id: str = "default"
    ) -> dict[str, Any]:
        """把固定下载目录中已下载的 arXiv PDF 导入指定知识库并建立索引。"""
        if not ARXIV_ID.fullmatch(arxiv_id):
            raise ValueError("请输入有效的 arXiv ID。")
        registry = KnowledgeBaseRegistry(settings.data_dir)
        registry.paper_ids(knowledge_base_id)
        download_root = (settings.data_dir / "downloads").resolve()
        path = (download_root / (arxiv_id.replace("/", "_") + ".pdf")).resolve()
        if path.parent != download_root or not path.is_file():
            raise ValueError("未找到已下载的 PDF，请先调用 download_arxiv_paper。")
        if path.stat().st_size > 100 * 1024 * 1024:
            raise ValueError("PDF 超过 100 MiB 导入限制。")
        with path.open("rb") as source:
            if source.read(4) != b"%PDF":
                raise ValueError("暂存文件不是有效 PDF，拒绝导入。")

        def ingest() -> dict[str, Any]:
            return library.ingest(path, fallback_title="arXiv " + arxiv_id)

        result = await asyncio.to_thread(ingest)
        already_member = result["paper_id"] in registry.paper_ids(knowledge_base_id)
        registry.add_papers(knowledge_base_id, [result["paper_id"]])
        return {
            **result,
            "knowledge_base_id": knowledge_base_id,
            "membership_status": "already_linked" if already_member else "linked",
            "available_from_next_turn": True,
            "message": (
                "已导入当前知识库；本轮资料范围不会自动改变，"
                "新提问时即可检索该文献。"
            ),
        }

    return server
