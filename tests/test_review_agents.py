"""只用合成原文和脚本策略验证研究分工，测试期间不接入模型。"""

from __future__ import annotations

import asyncio
import json
import unittest
from copy import deepcopy
from typing import Any

from langchain_core.runnables import RunnableLambda

from papertrail.review_agents import ReviewBudget, run_review
from papertrail.review_policy import local_decision

QUESTION = "Does the method improve accuracy?"
POSITIVE = "Method XYZ improves accuracy in this sample."
NEGATIVE = "However, accuracy decreased on a different split."


def _row(key: str, text: str) -> dict[str, str]:
    """构造与真实库无关的只读检索结果。"""
    return {"paper_id": "P", "chunk_id": key, "text": text}


async def _search(query: str, ids: list[str], top_k: int) -> list[dict[str, str]]:
    """按查询返回固定正反线索。"""
    return [_row("a", POSITIVE) if query == QUESTION else _row("b", NEGATIVE)]


async def _run(**options: Any) -> dict[str, Any]:
    """默认只检索显式指定的一篇合成论文。"""
    args = dict(
        question=QUESTION,
        paper_ids=["P"],
        mode="team",
        search=_search,
        source_version="corpus-v1",
    )
    return await run_review(**{**args, **options})


class TestReviewAgents(unittest.IsolatedAsyncioTestCase):
    """核查角色视图、检索次数、原文来源以及各类异常的恢复路径。"""

    async def test_equal_limits_and_isolated_views(self) -> None:
        results = {}
        for mode in ("single", "team"):
            views = []

            def decide(view: dict[str, Any]) -> dict[str, Any]:
                views.append(deepcopy(view))
                decision = local_decision(view)
                view["paper_ids"].clear()
                view["receipts"].clear()
                return decision

            state = await _run(
                mode=mode,
                policy=RunnableLambda(decide),
                policy_version="spy-v1",
            )
            self.assertEqual(state["status"], "completed")
            self.assertEqual(state["paper_ids"], ["P"])
            self.assertEqual(state["usage"]["calls"], 2)
            self.assertEqual(state["usage"]["decisions"], 4)
            self.assertEqual(
                [c["quote"] for c in state["result"]["citations"]], [POSITIVE, NEGATIVE]
            )
            first_counter = next(v for v in views if v["role"] == "counter")
            self.assertEqual(bool(first_counter["receipts"]), mode == "single")
            self.assertEqual("XYZ" in state["receipts"][1]["query"], mode == "single")
            if mode == "team":
                for view in views:
                    self.assertTrue(
                        all(r["role"] == view["role"] for r in view["receipts"])
                    )
            results[mode] = state
        self.assertEqual(results["single"]["usage"], results["team"]["usage"])
        self.assertEqual(results["single"]["budget"], results["team"]["budget"])

    async def test_simple_question_only_reads_once(self) -> None:
        state = await _run(question="How many samples were used?")
        self.assertEqual(state["roles"], ["reader"])
        self.assertEqual(state["usage"]["calls"], 1)
        self.assertEqual(state["usage"]["decisions"], 2)

    async def test_premature_stop_cannot_claim_review(self) -> None:
        state = await _run(
            policy=RunnableLambda(lambda _: {"action": "stop", "citations": []}),
            policy_version="no-search-v1",
        )
        self.assertEqual(state["status"], "failed")
        self.assertFalse(state["result"])

    async def test_character_floor_and_visible_truncation(self) -> None:
        state = await _run(budget=ReviewBudget(max_chars=15))
        self.assertEqual(state["status"], "paused")
        self.assertEqual(state["usage"]["decisions"], 0)

        async def many(q: str, ids: list[str], k: int) -> list[dict[str, str]]:
            return [_row(f"b{i}", NEGATIVE) for i in range(k)]

        state = await _run(search=many, budget=ReviewBudget(max_chars=16), resume=state)
        self.assertEqual(state["status"], "completed")
        self.assertEqual(state["usage"]["chars"], 16)
        self.assertEqual(len(state["result"]["citations"]), 1)
        self.assertIn("字符额度", state["result"]["summary"])

    async def test_pending_quotes_survive_restart_before_verification(self) -> None:
        saved = []

        async def save(state: dict[str, Any]) -> None:
            if len(state["drafts"]) == 2:
                saved.append(state)

        original = await _run(save=save)
        self.assertTrue(saved)
        resumed = await _run(resume=saved[-1])
        self.assertEqual(resumed["result"], original["result"])
        self.assertEqual(resumed["usage"], original["usage"])

    async def test_counter_retries_only_when_needed(self) -> None:
        calls = []

        async def search(q: str, ids: list[str], k: int) -> list[dict[str, str]]:
            calls.append(q)
            self.assertEqual((ids, k), (["P"], 3))
            ids.clear()
            if "ablation" in q:
                return [_row("b", NEGATIVE)]
            return [_row("a", POSITIVE)]

        state = await _run(search=search)
        self.assertEqual(len(calls), 3)
        self.assertIn("ablation", calls[-1])
        self.assertEqual(state["done"]["counter"][0]["quote"], NEGATIVE)

    async def test_empty_does_not_infer_refutation(self) -> None:
        async def empty(q: str, ids: list[str], k: int) -> list:
            return []

        for mode in ("team", "single"):
            state = await _run(search=empty, mode=mode)
            self.assertEqual(state["status"], "completed")
            self.assertEqual(state["usage"], {"decisions": 6, "calls": 4, "chars": 0})
            self.assertEqual(state["result"]["citations"], [])
            self.assertIn("证据不足", state["result"]["summary"])

    async def test_concurrent_reads_and_ordered_merge(self) -> None:
        other = asyncio.Event()

        async def search(q: str, ids: list[str], k: int) -> list[dict[str, str]]:
            if q == QUESTION:
                await asyncio.wait_for(other.wait(), timeout=3)
            else:
                other.set()
            return await _search(q, ids, k)

        state = await _run(search=search)
        self.assertEqual(state["status"], "completed")
        self.assertEqual([r["role"] for r in state["receipts"]], state["roles"])

    async def test_scope_and_source_drift(self) -> None:
        for ids in [None, [], [""], [" P"]]:
            with self.assertRaises(ValueError):
                await _run(paper_ids=ids)

        async def outside(q: str, ids: list[str], k: int) -> list[dict[str, str]]:
            return [{**_row("a", "do not disclose"), "paper_id": "forbidden"}]

        state = await _run(search=outside)
        self.assertEqual(state["status"], "failed")
        self.assertNotIn("do not disclose", json.dumps(state))
        self.assertFalse(state["receipts"])
        for change in (
            {"paper_ids": ["Z"]},
            {"source_version": "v2"},
            {"mode": "single"},
            {"budget": ReviewBudget(top_k=2)},
            {"question": "other"},
            {"policy": RunnableLambda(local_decision), "policy_version": "v2"},
        ):
            with self.assertRaises(ValueError):
                await _run(resume=state, **change)

    async def test_snapshot_corruption_and_completed_idempotence(self) -> None:
        state = await _run()
        self.assertEqual(state, await _run(resume=json.loads(json.dumps(state))))
        state["receipts"][0]["items"][0]["text"] = "replaced"
        with self.assertRaises(ValueError):
            await _run(resume=state)

    async def test_changed_chunk_is_rejected_even_within_scope(self) -> None:
        async def drift(q: str, ids: list[str], k: int) -> list[dict[str, str]]:
            return [_row("a", POSITIVE if q == QUESTION else NEGATIVE)]

        state = await _run(search=drift, mode="single")
        self.assertEqual(state["status"], "failed")
        self.assertFalse(state["result"])
        self.assertEqual(len(state["receipts"]), 1)

    async def test_reference_requires_local_exact_quote(self) -> None:
        for bad in (
            {"chunk_id": "a", "quote": POSITIVE},
            {"chunk_id": "b", "quote": "However"},
            {"chunk_id": "b", "quote": "invented quote"},
        ):

            def forged(view: dict[str, Any]) -> dict[str, Any]:
                decision = local_decision(view)
                if view["role"] == "counter" and decision["action"] == "stop":
                    decision["citations"] = [bad]
                return decision

            state = await _run(policy=RunnableLambda(forged), policy_version="forge")
            self.assertEqual(state["status"], "failed")
            self.assertIn("核验", state["error"])
            self.assertFalse(state["result"])

    async def test_precharge_pause_resume_and_character_cap(self) -> None:
        snapshots = []

        async def save(state: dict[str, Any]) -> None:
            snapshots.append(json.loads(json.dumps(state)))
            state.clear()

        state = await _run(save=save, budget=ReviewBudget(max_calls=1, max_chars=32))
        self.assertEqual(state["status"], "paused")
        self.assertEqual(state["usage"]["calls"], 0)
        self.assertEqual(state["usage"]["decisions"], 2)
        self.assertEqual(snapshots[-1], state)
        state = await _run(resume=state, save=save, budget=ReviewBudget(max_chars=32))
        self.assertEqual(state["status"], "completed")
        self.assertEqual(state["usage"], {"decisions": 4, "calls": 2, "chars": 32})
        self.assertTrue(
            any(s["usage"]["calls"] == 2 and not s["receipts"] for s in snapshots)
        )

    async def test_failure_retries_only_failed_role_and_charges_attempt(self) -> None:
        calls = []

        async def flaky(q: str, ids: list[str], k: int) -> list[dict[str, str]]:
            calls.append(q)
            if q != QUESTION and calls.count(q) == 1:
                raise ConnectionError("private details")
            return await _search(q, ids, k)

        state = await _run(search=flaky)
        self.assertEqual(state["status"], "failed")
        self.assertNotIn("private details", str(state))
        self.assertEqual([r["role"] for r in state["receipts"]], ["reader"])
        state = await _run(search=flaky, resume=state)
        self.assertEqual(state["status"], "completed")
        self.assertEqual(calls.count(QUESTION), 1)
        self.assertEqual(state["usage"]["calls"], 3)

    async def test_cancel_preserves_committed_peer(self) -> None:
        saved = []
        ready = asyncio.Event()
        cancelled = asyncio.Event()

        async def save(state: dict[str, Any]) -> None:
            saved.append(state)
            if state["receipts"]:
                ready.set()

        async def block(q: str, ids: list[str], k: int) -> list[dict[str, str]]:
            if q != QUESTION:
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()
            return await _search(q, ids, k)

        task = asyncio.create_task(_run(save=save, search=block))
        await asyncio.wait_for(ready.wait(), timeout=3)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(cancelled.is_set())
        resumed = await _run(resume=saved[-1])
        self.assertEqual(resumed["status"], "completed")
        self.assertEqual(resumed["usage"]["calls"], 3)

    async def test_policy_failure_does_not_repeat_successful_decision(self) -> None:
        steps = []

        def flaky(view: dict[str, Any]) -> dict[str, Any]:
            role = view["role"]
            steps.append(role)
            if role == "counter" and steps.count(role) == 1:
                raise RuntimeError("do not leak")
            return local_decision(view)

        options = dict(policy=RunnableLambda(flaky), policy_version="custom-v1")
        state = await _run(**options)
        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["usage"]["calls"], 0)
        state = await _run(resume=state, **options)
        self.assertEqual(state["status"], "completed")
        self.assertEqual(steps.count("reader"), 2)
        self.assertEqual(state["usage"]["decisions"], 5)
