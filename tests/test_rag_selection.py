"""只测试技术选型实验的公平性边界，不重新执行历史套件。"""

from __future__ import annotations

import unittest
import asyncio
import json
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from evaluation.rag_selection import (
    SelectionExperiment, budgeted_evidence, nested_pool, pick_sample,
)
from papertrail.config import ROOT
from papertrail.embedding_usage import ObservedEmbeddingClient
from evaluation.live import BudgetedModel


class SelectionProtocolTests(unittest.TestCase):
    """嵌套规模、真实接口和证据预算不能被实验分组偷偷改变。"""

    def test_nested_pool_keeps_targets_and_distractors_fixed(self) -> None:
        """规模增大时只增加文档，目标与原有干扰文档不替换。"""
        pool = nested_pool(["target"], ["target", *map(str, range(100))], 42)
        self.assertEqual(len(pool), len(set(pool)))
        for scale in (1, 5, 20, 50, 100):
            self.assertIn("target", pool[:scale])
            self.assertTrue(set(pool[:scale]).issubset(pool[:100]))

    def test_sampling_is_stratified_without_algorithm_scores(self) -> None:
        """四种题型等量抽取，输入顺序不影响冻结样本。"""
        cases = [{"id": f"{kind}-{i}", "task_type": kind}
                 for kind in ("extractive", "abstractive", "boolean", "unanswerable")
                 for i in range(10)]
        selected = pick_sample(cases)
        self.assertEqual(selected, pick_sample(list(reversed(cases))))
        self.assertEqual(len(selected), 24)
        for kind in ("extractive", "abstractive", "boolean", "unanswerable"):
            self.assertEqual(sum(i.startswith(kind + "-") for i in selected), 6)

    def test_real_search_interface_keeps_same_candidate_limit(self) -> None:
        """三个索引策略都调用生产search，而非替换成模拟排序。"""
        experiment = SelectionExperiment.__new__(SelectionExperiment)
        experiment.mapping = {"target": "local-target", "noise": "local-noise"}
        experiment.library = Mock()
        for group in ("keyword", "dense", "hybrid"):
            experiment.search({"question": "a question"}, group, ["target", "noise"])
            experiment.library.search.assert_called_with(
                "a question", ["local-target", "local-noise"], 8, group)

    def test_evidence_budget_does_not_truncate_documents(self) -> None:
        """超预算片段整条排除，留下的片段原文不变。"""
        matches = [{"text": "first"}, {"text": "second"}]
        with patch("evaluation.rag_selection.estimate_tokens", side_effect=[1, 100]):
            self.assertEqual(budgeted_evidence(matches, 5), [matches[0]])


class EmbeddingUsageTests(unittest.TestCase):
    """只验收新增跨进程用量日志的结算与预算行为。"""

    def test_usage_is_preserved_and_next_request_checks_shared_budget(self) -> None:
        """新客户端从同一日志读已用额度，不把结算事件重复累加。"""
        with tempfile.TemporaryDirectory(dir=ROOT / "outputs") as directory:
            path = Path(directory) / "usage.jsonl"
            inner = Mock()
            inner.create.return_value = {"usage": {"total_tokens": 300}, "data": []}
            first = ObservedEmbeddingClient(inner, path, budget=600)
            first.create(input=["document"], model="model")
            second = ObservedEmbeddingClient(inner, path, budget=600)
            second.create(input=["query"], model="model")
            with self.assertRaises(RuntimeError):
                second.create(input=["over budget"], model="model")
            self.assertEqual(inner.create.call_count, 2)
            events = [json.loads(line) for line in path.read_bytes().split(b"\n") if line]
            self.assertEqual(len(events), 4)
            self.assertEqual(events[-1]["usage"]["total_tokens"], 300)

    def test_unknown_usage_survives_exception_without_automatic_retry(self) -> None:
        """服务异常仍有开始记录，用量未知阻止下一次收费请求。"""
        with tempfile.TemporaryDirectory(dir=ROOT / "outputs") as directory:
            path = Path(directory) / "usage.jsonl"
            inner = Mock()
            inner.create.side_effect = TimeoutError()
            client = ObservedEmbeddingClient(inner, path, budget=10000)
            with self.assertRaises(TimeoutError):
                client.create(input=["text"], model="model")
            with self.assertRaises(RuntimeError):
                client.create(input=["text"], model="model")
            self.assertEqual(inner.create.call_count, 1)


class ModelWindowBudgetTests(unittest.TestCase):
    """真实长上下文请求不因序列化字节上界而被错误当成超过服务硬窗口。"""

    def test_verified_window_caps_reservation_but_preserves_total_budget(self) -> None:
        """服务硬窗口约束单请求，累计预算仍约束后续请求。"""
        with tempfile.TemporaryDirectory(dir=ROOT / "outputs") as directory:
            ledger = {"path": str(Path(directory) / "ledger.json"),
                      "requests": [], "token_budget": 1500000,
                      "cost_budget": 10, "request_token_ceiling": 1000000}
            model = BudgetedModel(Mock(), ledger)
            message = Mock()
            message.model_dump.return_value = {"content": "long text" * 300000}
            row = model.reserve([message])
            self.assertEqual(row["reserved_tokens"], 1000000)
            row.update(usage_status="reported")
            with self.assertRaises(RuntimeError):
                model.reserve([message])


class ConcurrentBudgetTests(unittest.IsolatedAsyncioTestCase):
    """在途额度与异常后用量未知必须有不同语义。"""

    async def test_two_inflight_requests_reserve_and_settle_without_false_failure(self) -> None:
        """两个请求同时到达服务，累计预留仍在预算内。"""
        with tempfile.TemporaryDirectory(dir=ROOT / "outputs") as directory:
            ledger = {"path": str(Path(directory) / "ledger.json"), "requests": [],
                      "token_budget": 100000, "cost_budget": 1, "allow_pending": True}
            reached = asyncio.Event()
            count = 0

            async def invoke(messages: list[Mock]) -> Mock:
                nonlocal count
                count += 1
                if count == 2:
                    reached.set()
                await reached.wait()
                return Mock(usage_metadata={"total_tokens": 10}, response_metadata={})

            inner = Mock(ainvoke=AsyncMock(side_effect=invoke))
            model = BudgetedModel(inner, ledger)
            message = Mock()
            message.model_dump.return_value = {"content": "test"}
            await asyncio.wait_for(asyncio.gather(
                model.ainvoke([message]), model.ainvoke([message])), timeout=2)
            self.assertEqual([r["usage_status"] for r in ledger["requests"]], ["reported", "reported"])
            self.assertEqual(sum(r["charged_tokens"] for r in ledger["requests"]), 20)

    async def test_failed_request_becomes_unknown_and_blocks_new_paid_calls(self) -> None:
        """请求异常不释放预留，后续请求在服务调用前被阻止。"""
        with tempfile.TemporaryDirectory(dir=ROOT / "outputs") as directory:
            ledger = {"path": str(Path(directory) / "ledger.json"), "requests": [],
                      "token_budget": 100000, "cost_budget": 1, "allow_pending": True}
            inner = Mock(ainvoke=AsyncMock(side_effect=TimeoutError()))
            model = BudgetedModel(inner, ledger)
            message = Mock()
            message.model_dump.return_value = {"content": "test"}
            with self.assertRaises(TimeoutError):
                await model.ainvoke([message])
            self.assertEqual(ledger["requests"][0]["usage_status"], "unknown")
            with self.assertRaises(RuntimeError):
                await model.ainvoke([message])
            self.assertEqual(inner.ainvoke.call_count, 1)
