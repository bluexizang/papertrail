"""连接独立 MCP 子进程并适配为 LangChain 工具。"""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any, AsyncIterator, Protocol

from langchain_core.tools import StructuredTool
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from papertrail.config import PYTHON, ROOT, Settings
from papertrail.errors import ToolExecutionError


class ToolClient(Protocol):
    """定义单服务或多服务客户端的共同协议。"""

    async def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]: ...

    async def tools(self) -> list[StructuredTool]: ...


class LibraryClient:
    """持有一个 MCP 会话，所有检索请求均经过协议边界。"""

    def __init__(self, session: ClientSession, timeout: float) -> None:
        self.session = session
        self.timeout = timeout

    async def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """调用工具并显式检查 MCP 错误与返回格式。"""
        try:
            result = await asyncio.wait_for(
                self.session.call_tool(name, arguments),
                timeout=self.timeout,
            )
        except asyncio.TimeoutError as error:
            raise ToolExecutionError(
                f"MCP工具{name}等待{self.timeout:g}秒超时。"
                "请切换其他来源或网页工具，不要原样重试失败批次。"
            ) from error
        if result.isError:
            details = " ".join(
                block.text for block in result.content if block.type == "text"
            )
            raise ToolExecutionError(
                f"MCP工具{name}执行失败：{details[:400]}。"
                "请根据错误更换参数或来源；来源不可用时改用其他文献服务、"
                "search_web或open_webpage，不要继续重放同一批请求。"
            )
        if result.structuredContent is not None:
            if not isinstance(result.structuredContent, dict):
                raise ValueError("MCP 工具结构化返回值必须是对象。")
            return result.structuredContent
        for block in result.content:
            if block.type == "text":
                data = json.loads(block.text)
                if isinstance(data, dict):
                    return data
        raise ValueError("MCP 工具没有返回预期的结构化对象。")

    async def tools(self) -> list[StructuredTool]:
        """从服务端发现真实工具 Schema 并转换为 LangChain 工具。"""
        discovered = await self.session.list_tools()
        result = []
        for spec in discovered.tools:

            def callback_for(tool_name: str) -> Any:
                async def invoke(**arguments: Any) -> dict[str, Any]:
                    return await self.call(tool_name, arguments)

                return invoke

            result.append(
                StructuredTool(
                    name=spec.name,
                    description=spec.description or spec.name,
                    args_schema=spec.inputSchema,
                    coroutine=callback_for(spec.name),
                )
            )
        return result


@asynccontextmanager
async def connect_library(settings: Settings) -> AsyncIterator[LibraryClient]:
    """以指定解释器启动服务，并在退出时关闭会话和子进程。"""
    parameters = StdioServerParameters(
        command=str(PYTHON),
        args=[str(ROOT / "run.py"), "mcp-server"],
        cwd=str(ROOT),
        env={
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "PAPERTRAIL_DATA_DIR": str(settings.data_dir),
            "EMBEDDING_API_KEY": settings.embedding_api_key,
            "EMBEDDING_BASE_URL": settings.embedding_base_url,
            "EMBEDDING_MODEL": settings.embedding_model,
            "EMBEDDING_DIMENSIONS": str(settings.embedding_dimensions),
            "EMBEDDING_TOKEN_BUDGET": str(settings.embedding_token_budget),
        },
    )
    async with stdio_client(parameters) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await asyncio.wait_for(session.initialize(), timeout=30)
            yield LibraryClient(session, timeout=settings.request_timeout + 30)


@asynccontextmanager
async def connect_scholarly(settings: Settings) -> AsyncIterator[LibraryClient]:
    """连接独立在线文献服务，与论文库保持不同的 MCP 进程。"""
    parameters = StdioServerParameters(
        command=str(PYTHON),
        args=[str(ROOT / "run.py"), "scholarly-server"],
        cwd=str(ROOT),
        env={
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "PAPERTRAIL_DATA_DIR": str(settings.data_dir),
            "TAVILY_API_KEY": settings.tavily_api_key,
            **(
                {
                    "PAPERTRAIL_SCHOLARLY_RATE_DIR": os.environ[
                        "PAPERTRAIL_SCHOLARLY_RATE_DIR"
                    ]
                }
                if os.getenv("PAPERTRAIL_SCHOLARLY_RATE_DIR")
                else {}
            ),
        },
    )
    async with stdio_client(parameters) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await asyncio.wait_for(session.initialize(), timeout=30)
            yield LibraryClient(session, timeout=90)


class ToolRouter:
    """根据服务端发现的工具名称路由多个 MCP 服务。"""

    def __init__(self, clients: list[LibraryClient]) -> None:
        self.clients = clients
        self.routes: dict[str, LibraryClient] = {}
        self.available: list[StructuredTool] = []

    async def tools(self) -> list[StructuredTool]:
        """加载并检查跨服务工具名称是否重复。"""
        if not self.available:
            for client in self.clients:
                for tool in await client.tools():
                    if tool.name in self.routes:
                        raise ValueError("MCP 工具名称冲突：" + tool.name)
                    self.routes[tool.name] = client
                    self.available.append(tool)
        return self.available

    async def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """调用实际拥有该工具的服务，不执行未知工具。"""
        await self.tools()
        if name not in self.routes:
            raise ValueError("未发现 MCP 工具：" + name)
        return await self.routes[name].call(name, arguments)


@asynccontextmanager
async def connect_research_tools(
    settings: Settings,
    online: bool = False,
) -> AsyncIterator[ToolRouter]:
    """按任务选择连接本地论文库与在线文献服务。"""
    async with AsyncExitStack() as stack:
        clients = [await stack.enter_async_context(connect_library(settings))]
        if online:
            clients.append(await stack.enter_async_context(connect_scholarly(settings)))
        router = ToolRouter(clients)
        await router.tools()
        yield router
