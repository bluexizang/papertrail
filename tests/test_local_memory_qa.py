"""用真实终端捕获和离线替身检查短答协议，不加载生成服务。

公开教学使用全新虚构样例，不能复原历史评测成绩。
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts import check_local_memory_qa as qa


class Stub:
    """记录驱动实际传入的参数，模拟正常、异常和超预算响应。"""

    def __init__(self) -> None:
        self.identity = {"model": "offline"}
        self.calls: list[list[dict[str, str]]] = []
        self.tokens = 10
        self.broken = False

    def generate(
        self, messages: list[dict[str, str]], *, schema: qa.Row, max_tokens: int
    ) -> qa.Row:
        if schema != qa.SCHEMA or max_tokens != 96:
            raise AssertionError
        self.calls.append(messages)
        if self.broken:
            raise TimeoutError("sensitive")
        return dict(
            content='{"answer":"unknown","source":"unknown"}',
            done_reason="stop",
            input_tokens=self.tokens,
            output_tokens=7,
            elapsed_ms=1.0,
        )


class ProtocolTests(unittest.TestCase):
    """冻结同一批合成题，每个生成测试独立保存回执。"""

    @classmethod
    def setUpClass(cls) -> None:
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = Path(temp.name)
        cls.data = qa.freeze(cls.folder, True)
        cls.rows = {r["id"]: r for r in cls.data["rows"]}

    def test_capture_and_isolation(self) -> None:
        self.assertEqual(qa.freeze(self.folder, False), self.data)
        stats = qa.summarize(self.folder, self.data)
        self.assertEqual(
            (stats["graph_requests"], stats["confirmed"], stats["skipped"]),
            (32, 10, 10),
        )
        self.assertLessEqual(stats["max_short_bytes"], 3500)
        self.assertEqual(
            stats["coverage"]["product"], {"has_fact": 10, "sufficient": 12}
        )
        self.assertEqual(stats["coverage"]["direct"], stats["coverage"]["product"])
        self.assertEqual(stats["coverage"]["none"], {"has_fact": 0, "sufficient": 2})
        for key, row in self.rows.items():
            self.assertEqual(row["messages"]["none"][1]["content"], row["question"])
            if row["old"]:
                self.assertIn(row["old"], row["before"]["human"][-1])
                for messages in row["messages"].values():
                    self.assertNotIn(row["old"], messages[-1]["content"])
            if not key.endswith("stale"):
                other = ("B" if key.startswith("A") else "A") + key[1:]
                self.assertNotIn(
                    self.rows[other]["source"],
                    row["messages"]["product"][-1]["content"],
                )
        self.assertEqual(
            [
                self.rows[k]["answer"]
                for k in ("A-changed", "B-changed", "A-stable", "B-stable")
            ],
            ["drop", "keep", "keep", "drop"],
        )

    def test_adversarial_output(self) -> None:
        case = self.rows["A-correction"]
        good = '{"answer":"2481","source":"KTE"}'
        self.assertTrue(qa.score(case, good)["exact"])
        self.assertFalse(qa.score(case, good, "length")["valid"])
        self.assertFalse(qa.score(case, good.replace("KTE", "FLY"))["exact"])
        for malformed in (
            good + "!",
            good.replace('"2481"', "2481"),
            good.replace("2481", "4168 or 2481"),
            good.replace("{", '{"answer":"4168",'),
            good.replace("{", '{"x":true,'),
            "[]",
        ):
            result = qa.score(case, malformed)
            self.assertFalse(result["valid"])
            self.assertFalse(result["exact"])
        old = qa.score(case, good.replace("2481", "4168"))
        self.assertTrue(old["old_answer"])
        self.assertFalse(old["exact"])
        mixed = qa.score(self.rows["A-stale"], '{"answer":"unknown","source":"BUB"}')
        self.assertFalse(mixed["exact"])

    def test_resume_fingerprint_and_checksum(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            stub = Stub()
            self.assertEqual(qa.drive(root, self.data, "none", stub, 1), 1)
            partial = qa.summarize(root, self.data)["arms"]["none"]
            self.assertIsNone(partial["constraint"]["rate"])
            self.assertEqual(qa.drive(root, self.data, "none", stub), 11)
            self.assertEqual(qa.drive(root, self.data, "none", stub), 0)
            self.assertEqual(
                stub.calls, [qa._message(r["question"]) for r in self.rows.values()]
            )
            metrics = qa.summarize(root, self.data)["arms"]["none"]
            self.assertEqual(metrics["stale"]["exact"], 2)
            self.assertEqual(metrics["correction"]["rate"], 0)
            self.assertEqual(metrics["correction"]["exact"], 0)
            self.assertEqual(
                metrics["update"]["subsets"]["stable"], {"valid": 2, "exact": 0}
            )
            stub.identity["model"] = "other"
            with self.assertRaises(ValueError):
                qa.drive(root, self.data, "direct", stub)
            receipt = root / "none" / "A-stale.json"
            record = json.loads(receipt.read_text(encoding="utf8"))
            record["generation"]["elapsed_ms"] = 5
            receipt.write_text(json.dumps(record), encoding="utf8")
            with self.assertRaises(ValueError):
                qa.summarize(root, self.data)

    def test_failed_attempts(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            stub = Stub()
            stub.broken = True
            with self.assertRaises(TimeoutError):
                qa.drive(root, self.data, "product", stub)
            stub.broken = False
            stub.tokens = 4096
            with self.assertRaises(ValueError):
                qa.drive(root, self.data, "product", stub)
            stats = qa.summarize(root, self.data)
            self.assertEqual(stats["failed_attempts"], 2)
            self.assertEqual(
                stats["items"]["product"]["A-constraint"]["status"], "missing"
            )
            for receipt in (root / "failures").glob("*.json"):
                self.assertNotIn("sensitive", receipt.read_text(encoding="utf8"))
            stub.tokens = 10
            self.assertEqual(qa.drive(root, self.data, "product", stub, 1), 1)
