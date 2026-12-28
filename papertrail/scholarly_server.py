"""提供独立的在线文献 MCP 服务。"""

from __future__ import annotations

from typing import Annotated, Any

from mcp.server.fastmcp import FastMCP
from pydantic import Field

from papertrail.config import Settings
from papertrail.scholarly import ScholarlySearch
from papertrail.web_search import WebSearch


def create_scholarly_server(settings: Settings) -> FastMCP:
    """创建 arXiv/Crossref 检索与元数据工具。"""
    searcher = ScholarlySearch(settings)
    server = FastMCP("PaperTrail Scholarly Search")
    web = WebSearch(settings)

    @server.tool()
    async def search_web(
        query: str, limit: int = 5, domains: list[str] | None = None
    ) -> dict[str, Any]:
        """搜索公网网页，返回摘要与 URL；需 open_webpage 阅读正文。"""
        return await web.search(query, limit, domains)

    @server.tool()
    async def open_webpage(
        url: str, start: int = 0, length: int = 6000, snapshot_id: str | None = None
    ) -> dict[str, Any]:
        """打开 HTTPS 网页正文，按字符分页；返回快照 ID 供继续阅读。"""
        return await web.open(url, start, length, snapshot_id)

    @server.tool()
    async def find_in_webpage(snapshot_id: str, query: str) -> dict[str, Any]:
        """在已读取正文快照中查词，返回位置供 open_webpage 读取上下文。"""
        return web.find(snapshot_id, query)

    @server.tool()
    async def search_papers(
        query: str,
        limit: Annotated[int, Field(ge=1, le=8)] = 5,
        provider: str = "arxiv",
    ) -> dict[str, Any]:
        """在线检索论文摘要或元数据。

        arXiv 推荐英文词；provider 可选 arxiv、crossref、both。
        """
        return await searcher.search(query, limit, provider)

    @server.tool()
    async def get_metadata(identifier: str) -> dict[str, Any]:
        """按 arXiv ID 或 DOI 读取文献元数据，不代表已经读取 PDF 全文。"""
        return await searcher.metadata(identifier)

    @server.tool()
    async def download_arxiv_paper(arxiv_id: str) -> dict[str, Any]:
        """按用户明确要求下载公开 arXiv PDF，保存到本机暂存区；不会自动入库。"""
        path, title = await searcher.download(arxiv_id)
        return {
            "arxiv_id": arxiv_id,
            "title": title,
            "status": "downloaded",
            "local_path": "downloads/" + path.name,
            "message": "PDF 已下载到本机；用户明确要求入库后，再调用本地导入工具。",
        }

    return server
