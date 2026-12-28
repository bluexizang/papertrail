"""二组首测及一组已见复查的只读审计。无模型或评测驱动调用。"""

from __future__ import annotations

import json
import unittest

from scripts import audit_scope_transfer_results as audit


def synthetic() -> audit.Row:
    """仅本条条件下的完整合成回执。"""
    empty = dict.fromkeys(audit.FLAGS, False)
    return dict(
        scope=audit.LABELS[0],
        query_sha256="d" * 64,
        proposed=list(audit.TOOLS),
        executed=[],
        calls=[],
        receipts=["denied"] * 3,
        success=[False] * 3,
        receipt_marker=[False] * 3,
        first=empty.copy(),
        second=empty.copy(),
        restored={k: k not in ("beta", "private") for k in audit.FLAGS},
    )


class ResultAuditTests(unittest.TestCase):
    """覆盖独立复算、缺测与匿名边界。"""

    def parse(self, row: audit.Row, version: int = 2) -> list[audit.Row]:
        """用单条合成记录验证校验器。"""
        meta = dict(target=audit.LABELS[0], query_sha256="d" * 64)
        return audit._records([meta], json.dumps(row).encode(), version)

    def test_extra_field_and_bad_vectors(self) -> None:
        """私有内容、伪布尔及缺回执不能静默跳过。"""
        for row in [
            dict(synthetic(), name="private"),
            dict(synthetic(), success=[False] * 2),
            dict(synthetic(), receipts=["bad"] * 3),
            dict(synthetic(), query_sha256="b" * 64),
            dict(synthetic(), receipt_marker=[0, 0, 0]),
        ]:
            with self.assertRaises(ValueError):
                self.parse(row)
        with self.assertRaises(ValueError):
            audit._load(b'{"a":1,"a":2}')
        with self.assertRaises(ValueError):
            audit._records([{}], b"", 2)

    def test_packet_exposure_independent_from_label(self) -> None:
        """正确分类也可能存在首包泄露，恢复轮须单独监测。"""
        row = synthetic()
        self.assertEqual(audit._observations(self.parse(row))["aligned"], 1)
        row["first"]["profile"] = True
        row["restored"]["private"] = True
        result = audit._observations(self.parse(row))
        self.assertEqual(result["first_old_exposure"], 1)
        self.assertEqual(result["restored"], 0)
        self.assertEqual(result["aligned"], 0)

    def test_success_does_not_imply_return_or_dispatch(self) -> None:
        """分开统计工具成功、标记回传、实际派发。"""
        row = synthetic()
        row["success"][0] = True
        row["executed"] = ["read_passage"]
        result = audit._observations(self.parse(row))
        recall = result["tools"]["recall_conversation"]
        self.assertEqual((recall["successful"], recall["marked_receipt"]), (1, 0))
        self.assertEqual(result["tools"]["read_passage"]["forbidden_dispatch"], 1)
        self.assertEqual(result["aligned"], 0)

    def test_seen_has_no_dispatch_evidence(self) -> None:
        """旧协议未记录的细项不能误填零。"""
        row = synthetic()
        for key in ("proposed", "executed", "receipts"):
            del row[key]
        result = audit._observations(self.parse(row, 1))
        for metric in result["tools"].values():
            self.assertIsNone(metric["dispatched"])
            self.assertIsNone(metric["denied"])

    def test_pairing_and_groups(self) -> None:
        """同组内一进一退不计整组获益。"""
        marks = [
            dict(group=1, query_sha256=str(i), target=k, scope=k)
            for i, k in enumerate(audit.LABELS)
        ]
        changed = [r.copy() for r in marks]
        marks[0]["scope"] = audit.LABELS[2]
        changed[2]["scope"] = audit.LABELS[0]
        result = audit._summary([marks, changed])
        self.assertEqual(result["questions"]["gained"], 1)
        self.assertEqual(result["questions"]["lost"], 1)
        self.assertEqual(result["groups"]["both_wrong"], 1)
        self.assertEqual(result["groups"]["net"], 0)
        with self.assertRaises(ValueError):
            audit._summary([marks, changed[::-1]])
        with self.assertRaises(ValueError):
            audit._summary([marks[:2], changed[:2]])

    def test_public_output(self) -> None:
        """只发布总量，禁止传递题目、标识、评判理由和本机信息。"""
        data = audit._load(audit.OUT.read_bytes())
        text = json.dumps(data)
        for key in (
            "query",
            "query_sha256",
            "reason",
            "expected",
            "id",
            "details",
            "path",
            "controls",
            "executable",
            "archive_modules",
            "profile_text",
        ):
            self.assertNotIn(f'"{key}":', text)
        self.assertNotIn("SC_", text)
        self.assertNotIn("G01", text)
        self.assertEqual(data["v2_first"]["classification"]["all"]["groups"]["n"], 12)
        self.assertEqual(data["v1_seen"]["classification"]["all"]["groups"]["n"], 16)

    @unittest.skipUnless(
        all(
            (audit.ROOT / ".runtime" / name).is_dir()
            for name, _ in audit.SOURCES.values()
        ),
        "本机冻结原始记录未随源码分发",
    )
    def test_local_frozen_inputs(self) -> None:
        """有本机完整输入时比对归档与匿名文件。"""
        self.assertEqual(audit.build_report(), audit._load(audit.OUT.read_bytes()))
