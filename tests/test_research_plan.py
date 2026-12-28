"""本轮研究计划的依赖边界和恢复验证。"""

import json
import unittest
from typing import Any

from papertrail.research_plan import PlanAction, apply_plan, plan_view, render_plan


class PlanTests(unittest.TestCase):
    """通过公开操作验证原子性与调度状态。"""

    def setUp(self) -> None:
        """构建两路独立阅读和一个汇总任务。"""
        self.state: dict[str, Any] = {}
        self.change(
            action="add",
            tasks=[
                {"id": "c", "title": "汇总", "after": ["a", "b"]},
                {"id": "a", "title": "方法"},
                {"id": "b", "title": "反证"},
            ],
        )

    def change(self, **kwargs: Any) -> None:
        """模拟从工具提议中解析参数。"""
        apply_plan(self.state, PlanAction.model_validate(kwargs))

    def test_empty_inspect(self) -> None:
        """旧会话查看计划不产生写操作。"""
        self.state = {}
        self.change(action="inspect")
        self.assertEqual(self.state, {})
        self.assertIn("尚无", render_plan(self.state))

    def test_cycle_and_invalid_edges(self) -> None:
        """拒绝前向引用成环、悬空和重复依赖。"""
        original = json.dumps(self.state)
        for deps in (["y"], ["x"], ["missing"], ["a", "a"], ["b"]):
            with self.subTest(deps=deps), self.assertRaises(ValueError):
                self.change(
                    action="add",
                    tasks=[
                        {"id": "x", "title": "补查", "after": deps},
                        {
                            "id": "y" if deps != ["b"] else "a",
                            "title": "检查",
                            "after": ["x"],
                        },
                    ],
                )
            self.assertEqual(json.dumps(self.state), original)

    def test_ready_after_restore(self) -> None:
        """部分完成后序列化恢复，禁止提前完成或覆盖结果。"""
        self.assertEqual(render_plan(self.state).count("就绪"), 2)
        self.change(action="complete", task_id="b", summary="未发现")
        self.state = json.loads(json.dumps(self.state))
        self.assertEqual(plan_view(self.state)[0]["waiting"], ["a"])
        for key in ("c", "b", "missing"):
            with self.assertRaises(ValueError):
                self.change(action="complete", task_id=key, summary="提前覆盖")
        self.change(action="complete", task_id="a", summary="已提取")
        self.assertIn("就绪 [c]", render_plan(self.state))
        self.change(action="add", tasks=[{"id": "d", "title": "追查", "after": ["a"]}])
        self.assertIn("就绪 [d]", render_plan(self.state))
        self.assertIn("未发现", render_plan(self.state))

    def test_invalid_payloads(self) -> None:
        """拒绝空目标、无效结果和越界追加。"""
        with self.assertRaises(ValueError):
            self.change(action="complete", task_id="a", summary="  ")
        with self.assertRaises(ValueError):
            self.change(action="add", tasks=[{"id": "d", "title": " "}])
        with self.assertRaises(ValueError):
            self.change(
                action="add", tasks=[{"id": str(i), "title": "补查"} for i in range(22)]
            )
        self.assertEqual(len(plan_view(self.state)), 3)
