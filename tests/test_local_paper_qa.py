"""离线验证公开短答试点，使用固定合成响应，不导入真实模型。"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock

from scripts import check_local_paper_qa as qa
from scripts.check_qasper_evidence import SOURCE


def _fixture(qid: str) -> qa.Row:
    """模拟两个证据位置及一条重复答案的干扰段。"""
    case: qa.Row = dict(
        qid=qid,
        pid="p" + qid,
        title="Language",
        question="What value?",
        answer="7.5%",
        official=["p1"],
        arms={},
    )
    for arm in qa.ARMS:
        ids = [] if arm == "bare" else ["p2", "p1", "p3"]
        texts = [] if arm == "bare" else ["None.", "Score: 7.5%.", "Other: 7.5%."]
        prompt = qa.messages(case["title"], case["question"], texts)
        case["arms"][arm] = dict(ids=ids, texts=texts, prompt_sha256=qa.digest(prompt))
    return case


def _response(answer: str, index: int) -> qa.Row:
    """合成接口结果。"""
    return dict(
        content=json.dumps(dict(answer=answer, passage=index)),
        input_tokens=40,
        output_tokens=12,
        elapsed_ms=4.5,
        done_reason="stop",
    )


class LocalPaperQATests(unittest.TestCase):
    """同时校验答案归一化、判据、增量和断点。"""

    def test_scores(self) -> None:
        """分开检查答案正确、确有原句和官方位置。"""
        case = _fixture("1")
        good = qa.score(case, "papertrail", _response("7.5%", 2)["content"])
        self.assertTrue(good["grounded_joint"])
        self.assertEqual(good["f1"], 1)
        distractor = qa.score(case, "papertrail", _response("7.5%", 3)["content"])
        self.assertFalse(distractor["joint"])
        self.assertFalse(distractor["unsupported"])
        missing = qa.score(case, "bare", _response("7.5%", 0)["content"])
        self.assertTrue(missing["unsupported"])
        self.assertTrue(missing["em"])
        empty = qa.score(case, "bare", _response("", 0)["content"])
        self.assertTrue(empty["abstained"])
        self.assertFalse(empty["unsupported"])
        self.assertFalse(qa.score(case, "oracle", _response("75%", 2)["content"])["em"])
        self.assertAlmostEqual(
            qa.score(case, "oracle", _response("7.5", 2)["content"])["f1"], 2 / 3
        )
        self.assertFalse(qa._contains("75.2", "75"))
        self.assertFalse(qa._contains("75.2", "2"))

    def test_invalid_format(self) -> None:
        """布尔值、重复键、解释文字和多余字段不能静默通过。"""
        case = _fixture("1")
        for content in (
            "not json",
            "[]",
            '{"answer":"7.5%","passage":true}',
            '{"answer":"7.5%","passage":2,"reason":"ok"}',
            '{"answer":"7.5%","passage":1,"passage":2}',
            '{"answer":"7.5%","passage":6}',
        ):
            result = qa.score(case, "oracle", content)
            self.assertTrue(result["format_error"])
            self.assertEqual(result["f1"], 0)
        self.assertTrue(
            qa.score(case, "bare", _response("7.5%", 2)["content"])["invalid_position"]
        )

    def test_prompt(self) -> None:
        """禁止隐藏标签、额外段落或预算溢出。"""
        text = "a" * (qa.LIMIT - 1) + "中"
        self.assertEqual(qa.clip(text), "a" * (qa.LIMIT - 1))
        bare = qa.messages("paper", "example", [])
        self.assertNotIn("7.5%", str(bare))
        with self.assertRaises(ValueError):
            qa.messages("paper", "example", ["a"] * 6)
        with self.assertRaises(ValueError):
            qa.messages("paper", "example", ["a" * 4096])
        for change in (
            {"input_tokens": 4001},
            {"output_tokens": 97},
            {"elapsed_ms": float("nan")},
        ):
            with self.assertRaises(ValueError):
                qa._result(_response("a", 1) | change)

    def test_resume_and_deltas(self) -> None:
        """中断保留第一条，复跑只补缺项，变更模型不复用。"""
        cases = [_fixture("1"), _fixture("2")]
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp) / "model-A"
            model = Mock()
            model.generate.side_effect = [_response("7.5%", 2), RuntimeError("paused")]
            with self.assertRaisesRegex(RuntimeError, "paused"):
                qa.drive(root, cases, "bm25", model)
            partial = qa.summarize(root, cases)
            self.assertEqual(partial["arms"]["bm25"]["completed"], 1)
            self.assertFalse(partial["arms"]["bm25"]["complete"])
            self.assertEqual(partial["deltas"]["papertrail_minus_bm25"]["n"], 0)
            model.generate.reset_mock()
            model.generate.side_effect = [_response("", 0)]
            qa.drive(root, cases, "bm25", model)
            qa.drive(root, cases, "bm25", model)
            model.generate.assert_called_once()
            self.assertEqual(
                model.generate.call_args.kwargs, dict(schema=qa.SCHEMA, max_tokens=96)
            )
            model.generate.side_effect = [_response("", 0), _response("7.5%", 2)]
            qa.drive(root, cases, "papertrail", model)
            report = qa.summarize(root, cases)
            delta = report["deltas"]["papertrail_minus_bm25"]
            self.assertEqual(delta["gains"]["joint"], 1)
            self.assertEqual(delta["losses"]["joint"], 1)
            self.assertEqual(report["arms"]["bm25"]["totals"]["input_tokens"], 80)
            self.assertEqual(
                qa.summarize(Path(temp) / "model-B", cases)["arms"]["bm25"][
                    "completed"
                ],
                0,
            )
            path, _ = qa._record(root, cases[0], "bm25")
            data = json.loads(path.read_text("utf8"))
            data["result"]["content"] = "tampered"
            path.write_text(json.dumps(data), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "指纹"):
                qa.drive(root, cases, "bm25", model)

    @unittest.skipUnless(SOURCE.is_file(), "未配置本地公开 QASPER 数据")
    def test_frozen_sample(self) -> None:
        """重建公开题单，必须有 64 篇不同论文及 64 条可逐字核实的正对照。"""
        data = qa.prepare()
        cases = data["cases"]
        self.assertEqual(qa.digest(data), qa.MANIFEST)
        self.assertEqual(len({c["pid"] for c in cases}), 64)
        self.assertEqual(len({c["qid"] for c in cases}), 64)
        self.assertEqual(sum(c["strict"] for c in cases[:16]), 16)
        self.assertEqual(sum(c["numeric"] for c in cases[:16]), 8)
        self.assertEqual(sum(data["excluded"].values()) + data["eligible"], 546)
        for c in cases:
            target = c["arms"]["oracle"]
            self.assertEqual(len(target["ids"]), 5)
            gold = [i for i, k in enumerate(target["ids"], 1) if k in c["official"]]
            self.assertEqual(len(gold), 1)
            result = qa.score(c, "oracle", _response(c["answer"], gold[0])["content"])
            self.assertTrue(result["grounded_joint"])
            for arm, d in c["arms"].items():
                self.assertLessEqual(len(d["texts"]), 5)
                self.assertLessEqual(d["input_bytes"], qa.MAX_BYTES)
                self.assertTrue(all(n <= qa.LIMIT for n in d["shown_bytes"]))
                self.assertEqual(
                    d["prompt_sha256"],
                    qa.digest(qa.messages(c["title"], c["question"], d["texts"])),
                )
                if arm == "bare":
                    self.assertFalse(d["texts"])
