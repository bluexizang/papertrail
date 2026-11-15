"""提供独立的在线文献 MCP 服务。"""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from papertrail.config import Settings
from papertrail.scholarly import ScholarlySearch


def create_scholarly_server(settings: Settings) -> FastMCP:
    """创建 arXiv/Crossref 检索与元数据工具。"""
    searcher = ScholarlySearch(settings)
    server = FastMCP("PaperTrail Scholarly Search")

    @server.tool()
    async def search_papers(
        query: str, limit: int = 5, provider: str = "arxiv"
    ) -> dict[str, Any]:
        """在线检索论文摘要或元数据。

        arXiv 推荐英文词；provider 可选 arxiv、crossref、both。
        """
        return await searcher.search(query, limit, provider)

    @server.tool()
    async def get_metadata(identifier: str) -> dict[str, Any]:
        """按 arXiv ID 或 DOI 读取文献元数据，不代表已经读取 PDF 全文。"""
        return await searcher.metadata(identifier)

    return server
