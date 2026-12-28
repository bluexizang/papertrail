"""覆盖真实论文文本的Unicode分隔符与中断末尾，不调用外部服务。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from evaluation.runner import append_row, read_rows
from evaluation.scholarqa_batch import complete_rows
from evaluation.scholarqa_run import frozen_generations
from papertrail.config import ROOT


class EvaluationRecordTests(unittest.TestCase):
    """只验收此次新增的记录读取缺口。"""

    def test_unicode_separators_and_interrupted_utf8_tail(self) -> None:
        """正文分隔符不拆记录，未提交的半个UTF-8字符完整留档。"""
        with tempfile.TemporaryDirectory(dir=ROOT / "outputs") as directory:
            path = Path(directory) / "results.jsonl"
            row = {"id": "one", "text": "原文\u2028换行\u2029分段\u0085继续", "status": "failed"}
            append_row(path, row)
            committed = path.read_bytes()
            tail = b'{"unfinished":"\xe4\xb8'
            with path.open("ab") as stream:
                stream.write(tail)
            self.assertEqual(complete_rows(path), [row])
            self.assertEqual(path.read_bytes(), committed + tail)
            self.assertEqual(read_rows(path), [row])
            archived = list(path.parent.glob("interrupted-tail-*.bin"))
            self.assertEqual(archived[0].read_bytes(), tail)
            append_row(path, {"id": "two", "status": "completed"})
            self.assertEqual([r["id"] for r in read_rows(path)], ["one", "two"])

    def test_frozen_generation_import_preserves_unicode_and_source(self) -> None:
        """重新评分的导入路径读同一份原文，不改写源文件。"""
        with tempfile.TemporaryDirectory(dir=ROOT / "outputs") as directory:
            root = Path(directory)
            (root / "config.json").write_text(
                json.dumps({"dataset": {}, "source_sha256": {}}), encoding="utf-8"
            )
            path = root / "generations.jsonl"
            row = {"id": "one", "text": "paper\u2028paragraph\u2029next\u0085line"}
            append_row(path, row)
            original = path.read_bytes()
            imported, _, _ = frozen_generations(root, {}, {"one"})
            self.assertEqual(imported["one"], row)
            self.assertEqual(path.read_bytes(), original)
