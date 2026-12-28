"""用独立合成材料核对单篇检索、定位、基线和分组边界。"""

from __future__ import annotations

import hashlib
import json
import unittest
from unittest.mock import patch

from papertrail import evidence_ranking as ranking
from scripts import check_evidence_ranking as experiment
from scripts.check_qasper_evidence import FIXTURE, FIXTURE_HASH, retrieve


class RankingTests(unittest.TestCase):
    """不在测试收集和常规回归中运行保留组。"""

    def test_locations_and_limit(self) -> None:
        """保留首个可回读位置，不重复、不补入不相关片段。"""
        parts = {
            "first": "Feature selection",
            "duplicate": "Feature   selection",
            "none": "Other term",
        }
        before = dict(parts)
        self.assertEqual(ranking.rank_evidence("Which features?", parts), ["first"])
        self.assertEqual(ranking.rank_evidence("unknown", parts), [])
        self.assertEqual(parts, before)
        many = {str(i): f"features item {i}" for i in range(12)}
        self.assertEqual(ranking.rank_evidence("features", many), list(many)[:5])

    def test_reuse_and_scopes(self) -> None:
        """不同论文复用相同本地片段编号时不串文。"""
        one = ranking.EvidenceRanker({"a": "重建误差", "b": "训练时间"})
        two = ranking.EvidenceRanker({"a": "训练时间", "b": "重建误差"})
        self.assertEqual(one.rank("重建"), ["a"])
        self.assertEqual(two.rank("重建"), ["b"])
        self.assertEqual(one.rank("训练"), ["b"])

    def test_empty_and_invalid(self) -> None:
        """空集合、无关键词和无效上限不产生伪定位。"""
        self.assertEqual(ranking.rank_evidence("rain", {}), [])
        self.assertEqual(ranking.rank_evidence("what is the", {"a": "the value"}), [])
        for query, k in [("", 5), ("a" * 2001, 5), ("ok", 0), ("ok", 9)]:
            with self.assertRaises(ValueError):
                ranking.rank_evidence(query, {"a": "ok"}, k)

    def test_select(self) -> None:
        """任一或完整命中退化时不能用段命中总数弥补。"""
        cases = {
            "base": dict(any=2, all=1, hits=3),
            "drop_any": dict(any=1, all=1, hits=8),
            "drop_all": dict(any=2, all=0, hits=9),
            "first": dict(any=3, all=1, hits=5),
            "tie": dict(any=3, all=1, hits=5),
        }
        self.assertEqual(experiment.select(cases), "first")

    @unittest.skipUnless(FIXTURE.exists(), "未提供 QASPER 冻结清单，无法核对原始分组")
    def test_fixed_split(self) -> None:
        """只比较清单中的 ID，不读取或检索保留论文。"""
        raw = FIXTURE.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), FIXTURE_HASH)
        ids = json.loads(raw)["questions_by_paper"]
        for name, digest in experiment.SPLITS.items():
            selected = sorted(pid for pid in ids if experiment.split(pid) == name)
            self.assertEqual(
                hashlib.sha256(("\n".join(selected) + "\n").encode()).hexdigest(),
                digest,
            )

    def test_reference_and_no_labels(self) -> None:
        """复核原始检索一致性，检查排序只接收正文和问题。"""
        paper = {
            "abstract": "Test statement.",
            "full_text": [{"paragraphs": ["Cats can run fast.", "Dogs are loyal."]}],
            "qas": [
                {
                    "question_id": "id",
                    "question": "Can cats run?",
                    "answers": [
                        {
                            "answer": {
                                "unanswerable": False,
                                "extractive_spans": ["LABEL_ONLY"],
                                "evidence": ["Cats can run fast."],
                            }
                        }
                    ],
                }
            ],
        }
        with patch(
            "papertrail.evidence_ranking.EvidenceRanker", wraps=ranking.EvidenceRanker
        ) as spy:
            result = experiment.compare({"p": paper}, ["B"])
        parts = spy.call_args.args[0]
        self.assertNotIn("LABEL_ONLY", str(parts))
        self.assertNotIn("Can cats run?", str(parts))
        self.assertEqual(
            result["details"][0]["rows"]["base"]["ids"],
            retrieve("p", parts, ["Can cats run?"])[0],
        )
        self.assertEqual(result["summary"]["B"]["hits"], 1)
