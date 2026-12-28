"""校验阶段中断后恢复不得交付已经失效的项目草稿。"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from papertrail.sessions import SessionStore
from papertrail.tools import ToolExecutor
from tests import test_project_memory as memory
from tests.test_harness import ScriptedModel, action


class RevokedResumeTests(unittest.IsolatedAsyncioTestCase):
    """使用隔离的终端、项目库和合成响应检查实际恢复路径。"""

    async def test_revised_while_verification_interrupted(self) -> None:
        """更正手记后阻断已暂存的旧草稿，不重做模型请求。"""
        case = memory.ProjectMemoryTests()
        with patch.object(case, "addCleanup", self.addCleanup):
            case.setUp()
        sessions = SessionStore(case.settings.data_dir)
        marker = "PT_REVOKED_DRAFT"
        model = ScriptedModel(action("respond", message=f"完整草稿 {marker}"))
        async with case._offline(model):
            with patch.object(
                ToolExecutor, "verify_response", side_effect=ConnectionError("模拟中断")
            ):
                await case._chat([memory._QUERY, "/project send"])
            before = sessions.get("new")
            self.assertEqual(before["status"], "failed")
            self.assertIn(marker, str(before["answer_draft"]))
            self.assertIn("PT_FAIL_81", str(model.requests[0]))
            case.store.revise(case.pid, case.key, 1, memory._FIXED, "old")
            output = await case._chat(["/resume"])
        after = sessions.get("new")
        self.assertEqual(len(model.requests), 1)
        self.assertEqual(after["turn_id"], before["turn_id"])
        self.assertNotIn(marker, output)
        self.assertNotIn(marker, str(after["result"]))
        self.assertNotEqual(after["status"], "ready")
        self.assertIn("手记", output)
