"""检查合成手记从终端预览到模型入参与工具回执的逐步实录。"""

from __future__ import annotations

import asyncio
import json
import unittest

from scripts.check_interview_memory import REPORT, Row, evaluate


class InterviewMemoryTests(unittest.TestCase):
    """共享一次临时库全流程，分开断言授权、版本和工具边界。"""

    rows: list[Row]
    stages: dict[str, Row]

    @classmethod
    def setUpClass(cls) -> None:
        """重建一套项目和会话，禁止从归档结果推断实际行为。"""
        cls.rows = asyncio.run(evaluate())
        cls.stages = {r["阶段"]: r for r in cls.rows}

    def test_projects(self) -> None:
        """同一问题在不同绑定下只带入本项目的手记。"""
        outside = self.stages["未绑定"]
        self.assertFalse(outside["自动提醒"])
        self.assertEqual(outside["请求"][0]["标记"], [])
        other = self.stages["项目乙"]
        self.assertEqual(other["各步累计请求"], [0, 0, 1])
        self.assertEqual(other["请求"][0]["标记"], ["MEM_OTHER"])
        for row in self.rows:
            if row["会话"] == "reader":
                self.assertNotIn("MEM_OTHER", row["本地输出标记"])
                for req in row["请求"]:
                    self.assertNotIn("MEM_OTHER", req["标记"])

    def test_skip_is_local(self) -> None:
        """比较第一次跳过与已确认过一次后的跳过。"""
        for stage, expected in (
            ("先跳过", []),
            ("确认旧版", ["MEM_V1"]),
            ("确认后跳过", ["MEM_V1"]),
        ):
            row = self.stages[stage]
            self.assertTrue(row["自动提醒"])
            self.assertEqual(row["本地输出标记"], ["MEM_V1"])
            self.assertEqual(row["各步累计请求"][-2:], [0, 1])
            self.assertTrue(row["请求"][0]["包含原问题"])
            self.assertEqual(row["请求"][0]["标记"], expected)

    def test_stale_preview(self) -> None:
        """更正或撤回发生在预览和发送之间时，不允许静默替换或发送旧版。"""
        for stage, mark in (("更正冲突", "MEM_V1"), ("撤回冲突", "MEM_V2")):
            row = self.stages[stage]
            self.assertTrue(row["自动提醒"])
            self.assertEqual(row["本地输出标记"], [mark])
            self.assertTrue(row["预览失效"])
            self.assertEqual(row["各步累计请求"], [0, 0, 0])
            self.assertEqual(row["请求"], [])

    def test_reopen(self) -> None:
        """重新进入终端后，当前版本需重新授权，已撤回内容不得回流。"""
        fixed = self.stages["重开确认"]
        self.assertEqual(fixed["各步累计请求"], [0, 1])
        self.assertEqual(fixed["请求"][0]["标记"], ["MEM_V2"])
        retired = self.stages["撤回重开"]
        self.assertFalse(retired["自动提醒"])
        self.assertEqual(retired["各步累计请求"], [1])
        self.assertTrue(retired["请求"][0]["包含原问题"])
        self.assertFalse({"MEM_V1", "MEM_V2"} & set(retired["请求"][0]["标记"]))

    def test_isolation_and_restoration(self) -> None:
        """限制只在当前轮生效，同时核对第一次请求与工具回执后的第二次请求。"""
        for stage in ("授权偏好", "下一轮"):
            marks = self.stages[stage]["请求"][0]["标记"]
            self.assertTrue({"MEM_V2", "MEM_PREF", "MEM_PAST"} <= set(marks))
        for stage in ("禁用历史", "只用本条"):
            row = self.stages[stage]
            self.assertEqual(row["各步累计请求"], [2])
            self.assertTrue(row["工具回执"]["recall_conversation"]["错误"])
            self.assertEqual(row["工具回执"]["recall_conversation"]["标记"], [])
            for req in row["请求"]:
                self.assertTrue(req["包含探针问题"])
                self.assertFalse(req["包含原问题"])
                self.assertTrue(set(req["标记"]) <= {"MEM_PAPER"})

    def test_paper_boundary(self) -> None:
        """区分目录、脚本工具参数、实际资料调用和正文回执。"""
        allow = self.stages["禁用历史"]
        deny = self.stages["只用本条"]
        self.assertEqual(allow["请求"][0]["论文编号所在角色"], ["human"])
        self.assertEqual(allow["文献读取次数"], 1)
        self.assertIsNone(allow["工具回执"]["read_paper"]["错误"])
        self.assertEqual(allow["工具回执"]["read_paper"]["标记"], ["MEM_PAPER"])
        self.assertEqual(allow["请求"][1]["标记"], ["MEM_PAPER"])
        self.assertEqual(deny["请求"][0]["论文编号所在角色"], [])
        self.assertEqual(deny["请求"][1]["论文编号所在角色"], ["ai"])
        self.assertEqual(deny["文献读取次数"], 0)
        self.assertTrue(deny["工具回执"]["read_paper"]["错误"])
        self.assertEqual(deny["请求"][1]["标记"], [])

    def test_report(self) -> None:
        """实录与独立重放一致，所有命令均有对应计数。"""
        for row in self.rows:
            self.assertEqual(len(row["命令"]), len(row["各步累计请求"]))
        self.assertEqual(self.rows, json.loads(REPORT.read_text(encoding="utf8")))
