"""验证真实MCP工具向模型公布的参数边界与运行行为一致。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from jsonschema import ValidationError
from langchain_core.tools import StructuredTool

from papertrail.config import ROOT, Settings
from papertrail.mcp_server import create_server
from papertrail.tools import ToolExecutor


class ToolBoundaryTests(unittest.IsolatedAsyncioTestCase):
    """范围在模型Schema与执行前校验两侧保持一致。"""

    async def test_schema_bounds_and_local_rejection(self) -> None:
        """三个工具均公布1—8；越界请求不应到达MCP或消费搜索额度。"""
        with tempfile.TemporaryDirectory(dir=ROOT / "outputs") as directory:
            settings = Settings(data_dir=Path(directory))
            server = create_server(settings)
            specs = {tool.name: tool for tool in await server.list_tools()}
            schemas = {}
            for name, parameter in (("search_passages", "top_k"),
                                    ("find_in_paper", "limit"),
                                    ("read_paper", "limit")):
                schema = specs[name].inputSchema
                self.assertEqual(schema["properties"][parameter]["minimum"], 1)
                self.assertEqual(schema["properties"][parameter]["maximum"], 8)
                schemas[name] = schema
            callback = Mock()
            tool = StructuredTool(name="search_passages", description="search",
                                  args_schema=schemas["search_passages"], func=callback)
            executor = ToolExecutor(settings, Mock(), [tool], Mock(), "session")
            state = {"scope": {"paper_ids": None}, "search_calls": 0, "limits": {"searches": 60}}
            with self.assertRaises(ValidationError):
                await executor.execute("search_passages", {"query": "q", "top_k": 10}, state)
            self.assertEqual(state["search_calls"], 0)
            callback.assert_not_called()
