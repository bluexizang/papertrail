"""临时合成日志验证文件边界、字段白名单和诊断信息。"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from decimal import Decimal
from pathlib import Path

from papertrail.experiment_log import Run, read_log

_HEADER = "method,dataset,split,seed,epochs,metric,value"
_ROW = "A,B,test,7,10,AA,0.002"
_JSON = dict(method="A", dataset="B", split="test", seed=7, epochs=10, metric="AA")


class ExperimentLogTests(unittest.TestCase):
    """读取独立临时目录中的日志，不访问研究数据。"""

    def setUp(self) -> None:
        """准备临时文件目录。"""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def _file(self, data: bytes, suffix: str = ".csv") -> Path:
        """写入本测试使用的合成文件。"""
        path = self.root / ("PRIVATE" + suffix)
        path.write_bytes(data)
        return path

    def _reject(self, path: Path, line: int) -> None:
        """检查失败行号，确保不回显文件名及内容。"""
        with self.assertRaises(ValueError) as raised:
            read_log(path)
        self.assertIn(f"第 {line} 行", str(raised.exception))
        self.assertNotIn("PRIVATE", str(raised.exception))

    def test_csv_bom_and_metadata(self) -> None:
        """原始字节决定摘要，额外字段不进入结果。"""
        raw = (
            f"{_HEADER},commit,config_hash,secret\r\n"
            '"A,甲",B,test,7,10,AA,2e-3,ff00,sha256:123,PRIVATE\r\n'
        ).encode("utf-8-sig")
        path = self._file(raw, ".CSV")
        runs, digest = read_log(path)
        self.assertEqual(path.read_bytes(), raw)
        self.assertEqual(digest, hashlib.sha256(raw).hexdigest())
        expected = Run(
            "A,甲", "B", "test", 7, 10, "AA", Decimal(".002"), 2, "ff00", "sha256:123"
        )
        self.assertEqual(runs, [expected])
        self.assertNotIn("PRIVATE", repr(runs))
        with self.assertRaises(FrozenInstanceError):
            setattr(runs[0], "seed", 3)

    def test_jsonl_precision(self) -> None:
        """JSON 数值直接转为 Decimal，支持无末尾换行。"""
        precise = "1.000000000000000000000000000000000000001"
        first = json.dumps(_JSON)[:-1] + ',"value":' + precise + "}"
        second = json.dumps(dict(_JSON, value=5, extra="PRIVATE"))
        raw = (first + "\n" + second).encode("utf-8-sig")
        runs, digest = read_log(self._file(raw, ".jsonl"))
        self.assertEqual(digest, hashlib.sha256(raw).hexdigest())
        self.assertEqual([r.line for r in runs], [1, 2])
        self.assertEqual(runs[0].value, Decimal(precise))
        self.assertEqual(runs[1].value, Decimal(5))
        self.assertEqual(runs[1].config_hash, "")
        self.assertNotIn("PRIVATE", repr(runs))

    def test_bad_csv(self) -> None:
        """拒绝空记录、重复表头、非法数字、控制字符与跨行字段。"""
        for header in ("", _HEADER, _HEADER + ",seed", "method,value"):
            with self.subTest(header=header):
                self._reject(self._file(header.encode()), 1)
        for row in (
            b"",
            b"\xff",
            b'"PRIVATE',
            b"PRIVATE\x00",
            b"PRIVATE\nnext",
            _ROW.replace("test", "test\t").encode(),
            _ROW.replace("7,10", "7.1,10").encode(),
            _ROW.replace("7,10", "7,0").encode(),
            _ROW.replace("7,10", "7,10,PRIVATE").encode(),
        ):
            with self.subTest(row=row):
                self._reject(self._file((_HEADER + "\n").encode() + row + b"\n"), 2)

    def test_bad_numbers(self) -> None:
        """拒绝非有限数、超长有效数字或极端调整指数。"""
        for value in ("NaN", "Infinity", "-Infinity", "1e101", "1e-101", "9" * 41):
            with self.subTest(value=value):
                bad = _ROW.replace("0.002", value)
                self._reject(self._file(f"{_HEADER}\n{_ROW}\n{bad}".encode()), 3)
                text = json.dumps(_JSON)[:-1] + ',"value":' + value + "}"
                self._reject(self._file(text.encode(), ".jsonl"), 1)

    def test_bad_jsonl(self) -> None:
        """拒绝类型混淆、转义控制字符、重复字段及空行。"""
        valid = json.dumps(dict(_JSON, value=1))
        for wrong in (
            {"method": 5},
            {"split": "  "},
            {"seed": True},
            {"epochs": 1.5},
            {"commit": "a" * 129},
            {"config_hash": []},
            {"dataset": "PRIVATE\n"},
            {"value": "1.5"},
            {"value": False},
            {"metric": None},
        ):
            with self.subTest(wrong=wrong):
                text = valid + "\n" + json.dumps({**_JSON, "value": 1, **wrong})
                self._reject(self._file(text.encode(), ".jsonl"), 2)
        for invalid in ("[]", "{}", valid[:-1] + ',"seed":2}', "\n" + valid):
            self._reject(self._file(invalid.encode(), ".jsonl"), 1)

    def test_file_boundary(self) -> None:
        """拒绝目录、不支持的格式、缺失文件和过大文件。"""
        folder = self.root / "PRIVATE.csv"
        folder.mkdir()
        self._reject(folder, 1)
        self._reject(self.root / "PRIVATE.jsonl", 1)
        self._reject(self._file(b"PRIVATE", ".txt"), 1)
        self._reject(self._file(b"x" * (8 * 1024 * 1024 + 1), ".jsonl"), 1)
