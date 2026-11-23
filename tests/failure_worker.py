"""仅供故障回归：在真实工具观察提交后立即终止子进程。"""

from __future__ import annotations

import asyncio
import os
import site
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
site.addsitedir(str(ROOT / ".runtime/site-packages"))
sys.path[:0] = [str(ROOT), str(ROOT / ".runtime/site-packages")]

from papertrail.config import PYTHON, Settings  # noqa: E402
from papertrail.graph import ResearchContext  # noqa: E402
from tests.test_harness import HarnessTests, InProcessClient, ScriptedModel, action  # noqa: E402


async def crash(root: Path, paper_id: str) -> None:
    """写入业务观察后硬退出，跳过异常处理与上下文清理。"""
    fixture = HarnessTests()
    fixture.root = root
    fixture.settings = Settings(data_dir=root / "data")
    fixture.client = InProcessClient(fixture.settings)
    original = ResearchContext.commit

    def commit(context: ResearchContext, state: dict) -> None:
        original(context, state)
        if state["messages"][-1]["type"] == "tool":
            os._exit(73)

    with patch.object(ResearchContext, "commit", commit):
        await fixture.ask(
            ScriptedModel(action("read_paper", paper_id=paper_id)), thread="hard-exit"
        )
    raise AssertionError("未抵达预期的硬退出位置。")


if __name__ == "__main__":
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise RuntimeError(f"必须使用指定解释器：{PYTHON}")
    asyncio.run(crash(Path(sys.argv[1]), sys.argv[2]))
