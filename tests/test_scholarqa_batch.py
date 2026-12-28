"""并行评测的隔离、预算准入、来源复用和恢复，不调用真实模型。"""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from evaluation.scholarqa import SCHEMA_VERSION, adapt_annotations, digest
from evaluation.scholarqa_batch import reuse_completed, run_batch
from evaluation.scholarqa_scoring import SCORING_VERSION
from papertrail.config import ROOT, Settings
from scripts.evaluate_qasper import save_json


def fixture_dataset(directory: Path) -> dict:
    """构造四题合成资料，公开标签不进入子进程参数。"""
    annotations = [
        {
            "initial_prompt": f"Compare fixture methods {i}.",
            "case_id": str(i),
            "metric_config": {
                "config": {
                    "other_properties": [
                        {
                            "name": "required",
                            "criterion": "GOLD_NOT_FOR_WORKER",
                            "weight": 1,
                            "evidence": [],
                        }
                    ]
                }
            },
        }
        for i in range(4)
    ]
    tasks, labels = adapt_annotations(annotations)
    directory.mkdir()
    hashes = {}
    for name, rows in (("tasks.jsonl", tasks), ("labels.jsonl", labels)):
        content = "".join(json.dumps(row) + "\n" for row in rows).encode()
        (directory / name).write_bytes(content)
        hashes[name] = digest(content)
    manifest = {"version": SCHEMA_VERSION, "question_count": 4, "sha256": hashes}
    save_json(directory / "manifest.json", manifest)
    return manifest


class ScholarQABatchTests(unittest.IsolatedAsyncioTestCase):
    """实际运行调度器，用明确替身代替收费的研究进程。"""

    async def test_pool_is_bounded_isolated_and_resume_does_not_repeat_workers(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / "outputs") as temporary:
            root = Path(temporary)
            fixture_dataset(root / "dataset")
            arguments = SimpleNamespace(
                allow_api=True,
                allow_web_search=True,
                workers=2,
                score_from=None,
                dataset=str(root / "dataset"),
                split="all",
                case_id=None,
                limit=4,
                output=str(root / "run"),
                judge_model="deepseek-flash",
                reuse_from=[],
                token_budget=20000000,
                cost_budget=80,
                source_mode="combined",
                corpus=None,
                timeout=60,
            )
            active, maximum, calls = 0, 0, []

            async def worker(command: list[str], env: dict[str, str], log: Path) -> int:
                nonlocal active, maximum
                self.assertNotIn("GOLD_NOT_FOR_WORKER", str(command))
                self.assertIn("PAPERTRAIL_SCHOLARLY_RATE_DIR", env)
                self.assertIn("--allow-web-search", command)
                active += 1
                maximum = max(maximum, active)
                identifier = command[command.index("--case-id") + 1]
                destination = Path(command[command.index("--output") + 1])
                destination.mkdir(parents=True)
                calls.append(str(destination))
                await asyncio.sleep(0.03)
                for name, row in (
                    ("generations.jsonl", {"id": identifier, "status": "completed"}),
                    (
                        "scores.jsonl",
                        {
                            "id": identifier,
                            "status": "completed",
                            "metrics": {"synthetic_metric": 0.5},
                        },
                    ),
                ):
                    (destination / name).write_text(
                        json.dumps(row) + "\n", encoding="utf-8"
                    )
                save_json(
                    destination / "ledger.json",
                    {
                        "requests": [
                            {
                                "charged_tokens": 10,
                                "usage_status": "reported",
                                "purpose": "synthetic",
                            }
                        ]
                    },
                )
                active -= 1
                return 0

            with (
                patch("evaluation.scholarqa_batch.run_child", worker),
                patch(
                    "evaluation.scholarqa_batch.Settings.from_env",
                    return_value=Settings(tavily_api_key="synthetic-web-key"),
                ),
            ):
                first = await run_batch(arguments)
                second = await run_batch(arguments)
            self.assertEqual(maximum, 2)
            self.assertEqual(len(calls), 4)
            self.assertEqual(len(set(calls)), 4)
            self.assertEqual(first["scored"], second["scored"])
            self.assertEqual(second["new_usage"]["reported_tokens"], 40)

    async def test_exhausted_batch_budget_does_not_launch_a_paid_worker(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / "outputs") as temporary:
            root = Path(temporary)
            fixture_dataset(root / "dataset")
            arguments = SimpleNamespace(
                allow_api=True,
                workers=2,
                score_from=None,
                dataset=str(root / "dataset"),
                split="all",
                case_id=None,
                limit=4,
                output=str(root / "run"),
                judge_model=None,
                reuse_from=[],
                token_budget=1,
                cost_budget=1,
                source_mode="combined",
                corpus=None,
                timeout=60,
            )
            from unittest.mock import AsyncMock

            worker = AsyncMock()
            with (
                patch("evaluation.scholarqa_batch.run_child", worker),
                patch(
                    "evaluation.scholarqa_batch.Settings.from_env",
                    return_value=Settings(),
                ),
            ):
                report = await run_batch(arguments)
            worker.assert_not_awaited()
            self.assertEqual(report["pending"], 4)
            self.assertEqual(report["run_status"], "stopped")

    def test_reuse_requires_matching_protocol_and_preserves_origin_hashes(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / "outputs") as temporary:
            root = Path(temporary)
            config = {
                "dataset": {},
                "model": "m",
                "judge_model": "j",
                "scoring_version": SCORING_VERSION,
                "prompt_version": "scholarqa-research-v1",
                "source_sha256": {"original.py": "preserved"},
            }
            save_json(root / "config.json", config)
            for name in ("generations.jsonl", "scores.jsonl"):
                (root / name).write_text(
                    '{"id":"one","status":"completed"}\n', encoding="utf-8"
                )
            reused, origins = reuse_completed(
                [str(root)], [{"id": "one"}], {}, "m", "j"
            )
            self.assertTrue(reused["one"]["reused"])
            self.assertEqual(origins[0]["source_sha256"], {"original.py": "preserved"})
            with self.assertRaisesRegex(ValueError, "协议"):
                reuse_completed(
                    [str(root)],
                    [{"id": "one"}],
                    {},
                    "m",
                    "j",
                    allow_web_search=True,
                )
            config["scoring_version"] = "different"
            save_json(root / "config.json", config)
            with self.assertRaises(ValueError):
                reuse_completed([str(root)], [{"id": "one"}], {}, "m", "j")
