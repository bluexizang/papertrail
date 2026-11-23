"""验证完整运行轨迹、实际搜索上限及实时事件。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from papertrail.config import ROOT, Settings
from papertrail.tracing import RunTrace, replace_snapshot


class TraceStorageTests(unittest.TestCase):
    """检查逐步持久化、脱敏与历史不覆盖。"""

    def test_atomic_snapshot_retries_transient_windows_sharing_error(self) -> None:
        error = PermissionError("temporary sharing lock")
        error.winerror = 32
        with (
            patch.object(Path, "replace", side_effect=[error, None]) as replace,
            patch("papertrail.tracing.time.sleep") as sleep,
        ):
            replace_snapshot(Path("snapshot.tmp"), Path("snapshot.json"))
        self.assertEqual(replace.call_count, 2)
        sleep.assert_called_once()
        with patch.object(Path, "replace", side_effect=PermissionError("denied")):
            with self.assertRaises(PermissionError):
                replace_snapshot(Path("snapshot.tmp"), Path("snapshot.json"))

    def test_coverage_distinguishes_run_observations_from_active_evidence(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as directory:
            trace = RunTrace(Path(directory), Settings(), "coverage", {})
            trace.data["corpus"] = {
                "papers": [{"paper_id": name} for name in ("first", "second", "third")]
            }
            trace.data["last_state"] = {"evidence": {"chunk": {"paper_id": "second"}}}
            trace.record(
                "tool.finished",
                status="ok",
                response={"matches": [{"chunk_id": "old", "paper_id": "first"}]},
            )
            trace.finish("completed")
            coverage = trace.data["coverage"]
            self.assertEqual(coverage["active_evidence_paper_ids"], ["second"])
            self.assertEqual(coverage["observed_source_ids_this_run"], ["first"])
            self.assertEqual(
                coverage["corpus_without_observation_this_run"], ["second", "third"]
            )

    def test_redaction_journal_and_distinct_runs(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as directory:
            root = Path(directory)
            settings = Settings(deepseek_api_key="configured-secret")
            first = RunTrace(root, settings, "same-thread", {"question": "test"})
            first.record(
                "test",
                api_key="unknown",
                nested={"text": "configured-secret", "authorization": "Bearer abc"},
            )
            first.finish("failed", error=ValueError("configured-secret"))
            original = (first.directory / "trace.json").read_text(encoding="utf-8")
            self.assertNotIn("configured-secret", original)
            self.assertNotIn('"unknown"', original)
            journal = (first.directory / "events.jsonl").read_text(encoding="utf-8")
            self.assertEqual(len(journal.splitlines()), 3)
            second = RunTrace(root, settings, "same-thread", {"resume": True})
            second.finish("completed")
            self.assertEqual(second.data["previous_run_id"], first.data["run_id"])
            self.assertEqual(
                (first.directory / "trace.json").read_text(encoding="utf-8"), original
            )
