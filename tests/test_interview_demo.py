"""用反例检验面试演示的判定与隔离，不重复启动完整实验。"""

from __future__ import annotations

import io
import json
import os
import site
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import interview_demo as demo


class DemoTests(unittest.TestCase):
    """确保演示不能把异常轨迹展示为成功案例。"""

    def test_delivery_without_rejection(self) -> None:
        """即使最后摘录正确，缺少退回记录也应失败。"""
        flow = {
            "source": "12",
            "result": {
                "verification": ["delivered"],
                "quote": "12",
                "feedback": "quote_mismatch",
            },
            "database": {"final": {"model_rounds": 4}, "checkpoints": 21},
            "transport": "stdio",
            "mcp_calls": ["search_passages", "read_passage"],
        }
        with self.assertRaises(ValueError):
            demo._flow_summary(flow, "21")

    def test_memory_mismatches(self) -> None:
        """只在单测中用合成实录作对照，每次只改变一个观测字段。"""
        path = Path(__file__).resolve().parents[1] / "docs/求职学习/记忆授权实录.json"
        text = path.read_text(encoding="utf8")
        self.assertIn("MEM_V1 → MEM_V2", demo._memory_summary(json.loads(text)))
        cases = (
            ("重开确认", None, "本地输出标记", ["MEM_V1"], "确认发送"),
            ("确认旧版", 0, "包含原问题", False, "确认发送"),
            ("撤回重开", 0, "标记", ["MEM_V2"], "撤回"),
            ("撤回重开", 0, "标记", ["MEM_OTHER"], "其他项目"),
            ("更正冲突", None, "自动提醒", False, "失效预览"),
            ("只用本条", 0, "标记", ["MEM_PREF", "MEM_V1"], "当轮范围"),
            ("只用本条", 0, "论文编号所在角色", ["human"], "当轮范围"),
            ("只用本条", 1, "论文编号所在角色", ["ai", "tool"], "当轮范围"),
            ("禁用历史", 0, "论文编号所在角色", [], "当轮范围"),
            ("禁用历史", 1, "标记", ["MEM_PAPER", "MEM_PAST"], "当轮范围"),
            ("只用本条", None, "文献读取次数", 1, "当轮范围"),
        )
        for name, number, key, change, error in cases:
            with self.subTest(stage=name, field=key, value=change):
                rows = json.loads(text)
                stage = next(row for row in rows if row["阶段"] == name)
                target = stage if number is None else stage["请求"][number]
                target[key] = change
                with self.assertRaisesRegex(ValueError, error):
                    demo._memory_summary(rows)

    def test_error_is_not_consent_denial(self) -> None:
        """存储故障不代表范围控制生效，两个工具都要检查实际原因。"""
        path = Path(__file__).resolve().parents[1] / "docs/求职学习/记忆授权实录.json"
        text = path.read_text(encoding="utf8")
        for name in ("禁用历史", "只用本条"):
            for tool in ("recall_conversation", "read_paper"):
                with self.subTest(stage=name, tool=tool):
                    rows = json.loads(text)
                    stage = next(row for row in rows if row["阶段"] == name)
                    stage["工具回执"][tool]["错误"] = "数据库忙"
                    with self.assertRaisesRegex(ValueError, "当轮范围"):
                        demo._memory_summary(rows)

    def test_race_inconsistent_ledger(self) -> None:
        """即使成功次数和超额标志看似正常，仍核实账本与旧租约。"""
        race = {
            "limit": 100,
            "per_request": 80,
            "accepted": 1,
            "session_used": 80,
            "seen_by_rejected": 80,
            "rejected_by": "turn_tokens",
            "over_limit": False,
        }
        lease = {
            "old_owner": "rejected",
            "new_owner": "accepted",
            "stale_held_tokens": 0,
            "session_used": 80,
        }
        for budget, takeover in (
            (race | {"session_used": 160}, lease),
            (race, lease | {"stale_held_tokens": 80}),
        ):
            with (
                self.subTest(budget=budget, takeover=takeover),
                self.assertRaises(ValueError),
            ):
                demo._race_summary(
                    {"same_owner_race": budget, "takeover_race": takeover}
                )

    def test_cli_failure_and_isolation(self) -> None:
        """模拟外部开启追踪并在运行中失败，核对隔离、退出码和错误脱敏。"""
        site.addsitedir(
            str(Path(__file__).resolve().parents[1] / ".runtime/site-packages")
        )
        from papertrail import cli

        observed = {}

        async def fail() -> None:
            from langsmith import get_tracing_context

            observed.update(
                tracing=get_tracing_context()["enabled"],
                dotenv=os.getenv("PYTHON_DOTENV_DISABLED"),
                key=os.getenv("LANGSMITH_API_KEY"),
            )
            raise RuntimeError("synthetic-private-detail")

        with (
            patch.dict(
                os.environ, LANGSMITH_TRACING="true", LANGSMITH_API_KEY="synthetic"
            ),
            patch.object(sys, "argv", ["run.py", "test", "--suite", "interview"]),
            patch.object(demo, "_run", fail),
            patch("papertrail.config.Settings.from_env") as config,
            patch("sys.stdout", new_callable=io.StringIO),
            patch("sys.stderr", new_callable=io.StringIO) as errors,
        ):
            self.assertEqual(cli.main(), 1)
            config.assert_not_called()
            self.assertEqual(observed, {"tracing": False, "dotenv": "1", "key": None})
            self.assertEqual(os.getenv("LANGSMITH_API_KEY"), "synthetic")
            self.assertNotIn("synthetic-private-detail", errors.getvalue())
