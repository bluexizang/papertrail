"""将本地论文库通过真实 MCP stdio 协议提供给 Agent。"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from mcp.server.fastmcp import FastMCP

from papertrail.config import Settings
from papertrail.library import PaperLibrary


def create_server(settings: Settings) -> FastMCP:
    """创建拥有独立资源生命周期的只读论文工具服务。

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
    async def list_papers() -> dict[str, Any]:
        """列出已导入的论文及其 paper_id，最多返回 50 篇。"""
        papers = await asyncio.to_thread(library.list_papers)
        return {"papers": papers[:50], "total": len(papers)}

    @server.tool()
    async def search_passages(
        query: str,
        paper_ids: list[str] | None = None,
        top_k: int = 5,
        mode: str = "auto",
    ) -> dict[str, Any]:
        """查找论文原文，返回 chunk_id、paper_id、PDF 物理页码和片段文本。"""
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

    return server
