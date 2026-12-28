"""一次真实本机 stdio 执行，逐项核对可见消息、引用反馈和持久状态。"""

from __future__ import annotations

import asyncio
import json
import unittest
from typing import Any

from scripts.check_interview_flow import TEXT, WRONG, run_flow


class InterviewFlowTests(unittest.TestCase):
    """共享一次全新临时库的执行记录，不依赖已生成的教学 JSON。"""

    flow: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.flow = asyncio.run(run_flow())

    def test_real_transport_and_graph_order(self) -> None:
        self.assertEqual(self.flow["transport"], "stdio")
        self.assertEqual(self.flow["mcp_calls"], ["search_passages", "read_passage"])
        self.assertEqual(self.flow["model_api_calls"], 0)
        cycle = ["model", "dispatch", "tools", "dispatch"]
        self.assertEqual(
            self.flow["nodes"],
            ["dispatch"] + cycle * 3 + ["verify"] + cycle + ["verify"],
        )
        self.assertEqual(self.flow["database"]["durability"], "sync")
        self.assertGreaterEqual(
            self.flow["database"]["checkpoints"], len(self.flow["nodes"])
        )
        self.assertEqual(
            [s["node"] for s in self.flow["steps"]],
            [n for n in self.flow["nodes"] if n != "dispatch"],
        )

    def test_rejected_draft_never_delivered(self) -> None:
        steps = self.flow["steps"]
        self.assertIn(WRONG, steps[4]["detail"])
        self.assertTrue(steps[5]["state"]["draft"])
        self.assertEqual(steps[6]["action"], "needs_revision")
        self.assertFalse(steps[6]["state"]["draft"])
        self.assertIn(TEXT, steps[7]["detail"])
        self.assertTrue(steps[8]["state"]["draft"])
        self.assertEqual(steps[9]["action"], "delivered")
        self.assertEqual(self.flow["result"]["feedback"], "quote_mismatch")
        self.assertEqual(self.flow["result"]["quote"], TEXT)
        self.assertEqual(self.flow["result"]["status"], "cited")
        self.assertNotIn("21", self.flow["result"]["text"])

    def test_session_and_turn_release_are_separate(self) -> None:
        states = [s["state"] for s in self.flow["steps"]]
        initial = self.flow["database"]["initial"]
        self.assertEqual(initial["messages"], 1)
        self.assertTrue(initial["lease"])
        self.assertEqual(
            [s["messages"] for s in states], [2, 3, 4, 5, 6, 6, 7, 8, 8, 9]
        )
        self.assertEqual([s["archived_evidence"] for s in states], [0] + [1] * 9)
        self.assertTrue(all(s["lease"] and not s["answer_saved"] for s in states))
        self.assertEqual(states[-1]["status"], "ready")
        self.assertEqual(states[-1]["turn_status"], "running")
        final = self.flow["database"]["final"]
        self.assertTrue(final["answer_saved"])
        self.assertFalse(final["lease"])
        self.assertEqual(final["turn_status"], "ready")
        self.assertEqual(final["verified_facts"], 1)
        self.assertEqual(final["model_rounds"], 4)
        self.assertEqual(final["requests"], 4)
        self.assertEqual(final["usage_unknown"], 4)
        self.assertEqual(final["search_calls"], 1)
        self.assertEqual(final["tool_calls"], 4)

    def test_portable_projection(self) -> None:
        raw = json.dumps(self.flow, ensure_ascii=False, indent=2)
        self.assertLess(len(raw.encode()), 15000)
        self.assertNotRegex(
            raw, r"(?i)(?:[A-Z]:\\|[/\\]|\d{4}-\d\d-\d\d|\d\d:\d\d:\d\d)"
        )
        self.assertNotRegex(raw, r"(?i)(?:[0-9a-f]{24,}|api_key|bearer|password)")
