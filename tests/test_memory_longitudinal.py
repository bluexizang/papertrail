"""检查跨会话验收的判定边界与真实请求，绝不连接外部模型。"""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from langchain_core.messages import HumanMessage

from scripts import check_memory_longitudinal as longitudinal


class LongitudinalTests(unittest.TestCase):
    """工作区回归重开存储与事件循环，独立进程对照由诊断脚本完成。"""

    def test_no_answer_injection(self) -> None:
        """没有收到手记时不能凭预期结果生成笔记或派生摘要。"""
        for mode in ("save", "opaque"):
            recorder = longitudinal.Recorder(mode)
            with self.assertRaisesRegex(RuntimeError, "没有收到"):
                asyncio.run(recorder.ainvoke([HumanMessage(content="普通问题")]))
            self.assertNotIn(longitudinal.OLD, str(recorder.requests))
        self.assertFalse(longitudinal._check("", ("新条件",), ("旧条件",)))
        self.assertFalse(
            longitudinal._check("新条件，旧条件", ("新条件",), ("旧条件",))
        )

    def test_three_stages(self) -> None:
        """一个临时库的三段实测，要求正负对照和两个历史反例都成立。"""
        with tempfile.TemporaryDirectory() as temp:
            keys = {}
            stages = []
            for phase in (1, 2, 3):
                result = asyncio.run(longitudinal._phase(Path(temp), phase, keys))
                stages.append(result)
                keys = result["keys"]
        cases = [case for stage in stages for case in stage["scenarios"]]
        self.assertEqual(len({row["场景"] for row in cases}), 22)
        self.assertEqual(sum(case["请求数"] for case in cases), 27)
        self.assertEqual(sum(case["探索"] for case in cases), 2)
        for case in cases:
            with self.subTest(scenario=case["场景"]):
                self.assertTrue(case["符合预期"], case)
                self.assertEqual(len(case["请求摘要"]), case["请求数"])
                self.assertFalse(case["实际残留"])
        local = {
            key: value for stage in stages for key, value in stage["local"].items()
        }
        self.assertEqual(len(local), 4)
        self.assertTrue(all(local.values()), local)
