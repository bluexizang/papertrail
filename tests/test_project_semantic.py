"""只用合成正文检查本地语义排序、缓存和可选模型故障降级。"""

from __future__ import annotations

import hashlib
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from papertrail import project_semantic as semantic
from papertrail.project_recall import rank_notes


class SemanticTests(unittest.TestCase):
    """不依赖联网、密钥或研究数据库。"""

    def test_empty_oversized_and_invalid_budget(self) -> None:
        """空输入和超预算请求不加载模型。"""
        with patch.object(semantic, "_Encoder") as encoder:
            self.assertEqual(semantic.semantic_scores("问题", []), [])
            self.assertIsNone(semantic.semantic_scores("问题", ["文本"] * 257))
            self.assertIsNone(semantic.semantic_scores(" ", ["文本"]))
            for budget in (0.0, -1.0, float("nan"), float("inf")):
                self.assertIsNone(
                    semantic.semantic_scores("问题", ["文本"], timeout_s=budget)
                )
            encoder.assert_not_called()

    def test_stable_order(self) -> None:
        """同分保留原始顺序，调用方原记录不被修改。"""
        rows = [{"text": x} for x in ("甲", "乙", "丙")]
        with patch.object(semantic, "semantic_scores", return_value=[0.4, 0.8, 0.8]):
            actual = semantic.rank_semantic(iter(rows), "查询")
        self.assertEqual(actual, [(0.8, rows[1]), (0.8, rows[2]), (0.4, rows[0])])
        assert actual is not None
        self.assertIsNot(actual[0][1], rows[1])

    def test_missing_or_corrupt_files(self) -> None:
        """文件缺失、校验不符时不读取任何模型配置源。"""
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(semantic, "_DIRECTORY", Path(directory)),
            patch.object(semantic, "_encoder", None),
        ):
            self.assertIsNone(semantic.semantic_scores("问题", ["文本"]))
            for name in semantic._FILES:
                (Path(directory) / name).write_bytes(b"corrupt")
            self.assertIsNone(semantic.semantic_scores("问题", ["文本"]))
            self.assertIsNone(semantic._encoder)

    def test_dependency_and_runtime_error(self) -> None:
        """动态库缺失及原生推理失败不得阻断词法路径。"""
        for error in (ImportError("missing"), OSError("broken"), RuntimeError("run")):
            with (
                patch.object(semantic, "_encoder", None),
                patch.object(semantic, "_Encoder", side_effect=error),
            ):
                self.assertIsNone(semantic.rank_semantic([{"text": "文档"}], "查询"))

    def test_hybrid_failure_and_recovery(self) -> None:
        """产品排序只在词法落空时尝试本地模型，故障后下一次可以恢复。"""
        rows = [
            {"kind": "failure", "text": "烘烤过久导致面包焦黑"},
            {"kind": "goal", "text": "开发低糖糕点"},
        ]
        query = "我们上回为什么没做成？"
        lexical = rank_notes(rows, query, automatic=True, semantic=False)
        self.assertEqual(lexical, [])
        encoder = Mock(signature=())
        encoder.score.side_effect = [
            RuntimeError("推理失败"),
            [0.9, 0.2],
            [0.9, 0.89],
        ]
        with (
            patch.object(semantic, "_signature", return_value=()),
            patch.object(semantic, "_encoder", encoder),
        ):
            self.assertEqual(rank_notes(rows, "烘烤过久", automatic=True), rows[:1])
            encoder.score.assert_not_called()
            self.assertEqual(rank_notes(rows, query, automatic=True), lexical)
            self.assertEqual(rank_notes(rows, query, automatic=True), rows[:1])
            self.assertEqual(rank_notes(rows, query, automatic=True), [])
            self.assertEqual(encoder.score.call_count, 3)

    def test_thread_start_failure_releases_slot(self) -> None:
        """资源不足导致线程启动失败时，不得永久占用唯一的语义执行位。"""
        with patch.object(threading.Thread, "start", side_effect=RuntimeError):
            self.assertIsNone(semantic.semantic_scores("查询", ["候选"]))
        self.assertFalse(semantic._BUSY.locked())

    def test_timeout_does_not_queue_more_work(self) -> None:
        """超时返回后，同一原生调用结束前拒绝积压其他正文。"""
        entered = threading.Event()
        release = threading.Event()

        def delayed(*args: object) -> list[float]:
            """模拟原生阻塞。"""
            entered.set()
            release.wait(3)
            return [1.0]

        encoder = Mock(signature=(), score=Mock(side_effect=delayed))
        with (
            patch.object(semantic, "_signature", return_value=()),
            patch.object(semantic, "_encoder", encoder),
        ):
            try:
                self.assertIsNone(
                    semantic.semantic_scores("问题", ["文档"], timeout_s=0.02)
                )
                self.assertTrue(entered.wait(1))
                self.assertIsNone(semantic.semantic_scores("新问题", ["文档"]))
                encoder.score.assert_called_once()
            finally:
                release.set()
                self.assertTrue(semantic._BUSY.acquire(timeout=2))
                semantic._BUSY.release()

    @unittest.skipUnless(
        all((semantic._DIRECTORY / file).is_file() for file in semantic._FILES),
        "未安装可选的本地语义模型",
    )
    def test_real_cpu_cache_and_revisions(self) -> None:
        """真实 CLS 推理、按正文复用、修订失效及摘要缓存上界。"""
        query = "海边的灯塔"
        first, second, revised = "海边的灯塔", "办公楼的电梯", "海边的码头"
        with (
            patch.object(semantic, "_encoder", None),
            patch.object(semantic, "_CACHE_SIZE", 2),
        ):
            scores = semantic.semantic_scores(query, [second, first], timeout_s=10)
            self.assertIsNotNone(scores)
            assert scores is not None
            self.assertAlmostEqual(scores[1], 1.0, places=5)
            self.assertLess(scores[0], scores[1])
            encoder = semantic._encoder
            assert encoder is not None
            with patch.object(encoder, "_vector", wraps=encoder._vector) as vector:
                actual = semantic.semantic_scores("看海", [first, revised])
                self.assertIsNotNone(actual)
                self.assertEqual(vector.call_count, 2)
            expected = [hashlib.sha256(x.encode()).digest() for x in [first, revised]]
            self.assertEqual(list(encoder.cache), expected)
            for embedding in encoder.cache.values():
                self.assertEqual(embedding.shape, (512,))
                self.assertIsNone(embedding.base)
