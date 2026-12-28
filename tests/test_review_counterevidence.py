"""仅用虚构片段检查角色分区、原文额度、恢复和误报。"""

from __future__ import annotations

import json
import unittest
from typing import Any

from papertrail.review_agents import ReviewBudget, run_review
from papertrail.review_counterevidence import CounterIndex
from scripts.check_review_counterevidence import synthetic

_Q = "Does Cobalt improve precision?"
_PARTS = {
    "a": "Cobalt improved precision in dry weather.",
    "b": "However Cobalt failed to improve precision in wet weather.",
}


async def _run(**options: Any) -> dict[str, Any]:
    """用同一份单篇正文模拟独立启动或恢复。"""
    args = dict(mode="team", search=CounterIndex("p", _PARTS), source_version="v1")
    return await run_review(_Q, ["p"], **{**args, **options})


class CounterTests(unittest.IsolatedAsyncioTestCase):
    """反查角色应实际读到指定片段，不以合并后输出替代。"""

    async def test_positive_negative_and_limits(self) -> None:
        """覆盖原先抢占失败、谓词误匹配和仍无法判别的反例。"""
        results = await synthetic()
        self.assertEqual(results["conflict"]["B"]["counter"], [])
        self.assertEqual(results["conflict"]["team"]["overlap"], 2)
        for name, result in results.items():
            with self.subTest(name=name):
                arm = result["partition"]
                self.assertEqual(arm["overlap"], 0)
                if name in ("misleading", "implicit"):
                    self.assertNotEqual(arm["counter"], result["expected_counter"])
                else:
                    self.assertEqual(arm["independent"], result["expected_counter"])
        self.assertEqual(results["wrong_subject"]["partition"]["verified"], [])
        self.assertEqual(results["conflict"]["partition"]["verified"], ["a", "b"])

    async def test_checkpoint_and_role_isolation(self) -> None:
        """在一个角色已落盘时恢复，不能重新读取同一侧或换回默认策略。"""
        saved = []

        async def save(state: dict[str, Any]) -> None:
            if len(state["receipts"]) == 1:
                saved.append(json.loads(json.dumps(state)))

        first = await _run(save=save)
        restored = await _run(resume=saved[0])
        self.assertEqual(restored["receipts"], first["receipts"])
        self.assertEqual(restored["done"], first["done"])
        self.assertEqual(restored["usage"]["calls"], 3)

        async def plain(query: str, ids: list[str], k: int) -> list[dict[str, str]]:
            raise AssertionError("恢复前应拒绝更换检索分配策略。")

        with self.assertRaisesRegex(ValueError, "断点"):
            await _run(search=plain, resume=saved[0])

    async def test_limits_and_truncation(self) -> None:
        """索引能定位提示词，但回执截短后不能引用隐藏文本。"""
        parts = {"a": _PARTS["a"], "b": "Cobalt precision " + _PARTS["b"]}
        result = await _run(
            search=CounterIndex("p", parts), budget=ReviewBudget(max_chars=16)
        )
        self.assertEqual(result["usage"]["chars"], 16)
        self.assertEqual(result["done"]["counter"], [])
        self.assertIn("仅核对可见摘录", result["result"]["summary"])

    async def test_scope_and_fact(self) -> None:
        """拒绝错篇或串行模式；单角色事实题保留带提示词的材料。"""
        with self.assertRaisesRegex(ValueError, "同一篇"):
            await _run(search=CounterIndex("other", _PARTS))
        with self.assertRaisesRegex(ValueError, "team"):
            await _run(mode="single")
        result = await run_review(
            "How many epochs?",
            ["p"],
            mode="team",
            source_version="v1",
            search=CounterIndex("p", {"x": "However, training took ten epochs."}),
        )
        self.assertEqual(result["roles"], ["reader"])
        self.assertEqual(result["done"]["reader"][0]["chunk_id"], "x")
