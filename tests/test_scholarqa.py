"""科研综合评测的标注隔离、多文献范围、语义判分及恢复回归。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage, HumanMessage

from evaluation.live import BudgetedModel
from evaluation.scholarqa import (
    SCHEMA_VERSION,
    adapt_annotations,
    digest,
    load_scholar_dataset,
    research_prompt,
)
from evaluation.scholarqa_run import (
    frozen_generations,
    generate_case,
    literature_tools,
    run_scholarqa,
)
from evaluation.scholarqa_scoring import (
    answer_units,
    checked_judge,
    citation_units,
    content_score,
    score_synthesis,
)
from papertrail.config import ROOT, Settings
from scripts.evaluate_qasper import save_json


def annotation(identifier: str, weight: float = 1) -> dict:
    """构造只有一个评分要点的合成专家标注。"""
    return {
        "case_id": identifier,
        "initial_prompt": "Compare methods A and B.",
        "metric_config": {
            "config": {
                "other_properties": [
                    {
                        "name": "required",
                        "criterion": "GOLD_ONLY_SENTINEL",
                        "weight": weight,
                        "evidence": ["PRIVATE_GOLD_SNIPPET"],
                    }
                ]
            }
        },
        "annotator": identifier,
        "agreement": True,
    }


class ScholarQARegressionTests(unittest.IsolatedAsyncioTestCase):
    """只用合成夹具和模型替身，公开基准标签不进入 Agent。"""

    def test_answer_units_preserve_markup_numbers_and_field_origin(self) -> None:
        units = answer_units({"message": "**Conclusion:** `10%`"})
        self.assertEqual(units[0]["id"], "M000")
        self.assertEqual(units[0]["text"], "**Conclusion:** `10%`")
        self.assertEqual(units[0]["location"], "message.0")

    async def test_judge_anchor_repair_is_audited_and_bounded(self) -> None:
        def validate(value: dict) -> int:
            if value.get("value") != 1:
                raise ValueError("injected bad anchor")
            return 1

        judge = SimpleNamespace(
            ainvoke=AsyncMock(
                side_effect=[
                    AIMessage(content='{"value":0}'),
                    AIMessage(content='{"value":1}'),
                ]
            )
        )
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as directory:
            transcript = Path(directory) / "judge.jsonl"
            _, value = await checked_judge(
                judge,
                {},
                "test",
                transcript,
                "case",
                "rubric",
                validate,
            )
            self.assertEqual(value, 1)
            rows = [
                json.loads(line) for line in transcript.read_text("utf-8").splitlines()
            ]
            self.assertEqual([x["stage"] for x in rows], ["rubric", "rubric-repair"])
            always_bad = SimpleNamespace(
                ainvoke=AsyncMock(return_value=AIMessage(content='{"value":0}'))
            )
            with self.assertRaises(ValueError):
                await checked_judge(
                    always_bad,
                    {},
                    "test",
                    transcript,
                    "case",
                    "rubric",
                    validate,
                )
            self.assertEqual(always_bad.ainvoke.await_count, 2)

    def test_generation_import_pins_original_bytes_and_rejects_other_labels(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / "outputs") as directory:
            root = Path(directory)
            save_json(
                root / "config.json",
                {"dataset": {}, "source_sha256": {"original.py": "pinned"}},
            )
            content = b'{"id":"a","status":"completed"}\n'
            (root / "generations.jsonl").write_bytes(content)
            rows, _, origin = frozen_generations(root, {}, {"a"})
            self.assertEqual(rows["a"]["status"], "completed")
            self.assertEqual(origin["generations_sha256"], digest(content))
            self.assertEqual(origin["agent_source_sha256"], {"original.py": "pinned"})
            with self.assertRaises(ValueError):
                frozen_generations(root, {"other_labels": True}, {"a"})
            self.assertEqual((root / "generations.jsonl").read_bytes(), content)

    def test_duplicate_annotations_run_once_and_keep_both_experts(self) -> None:
        tasks, labels = adapt_annotations([annotation("a"), annotation("b")])
        self.assertEqual(len(tasks), 1)
        self.assertEqual(len(labels[0]["annotations"]), 2)
        self.assertEqual(set(tasks[0]), {"id", "question", "task_type", "split"})
        prompt = research_prompt(tasks[0], "combined")
        self.assertNotIn("GOLD_ONLY_SENTINEL", prompt)
        self.assertNotIn("PRIVATE_GOLD_SNIPPET", prompt)

    def test_reject_invalid_rubric_weights(self) -> None:
        for value in (float("nan"), float("inf"), -1, True, 0):
            with self.subTest(value=value), self.assertRaises(ValueError):
                adapt_annotations([annotation("a", value)])

    def test_content_score_normalizes_each_expert_before_averaging(self) -> None:
        items = [
            {"id": "a", "annotation_id": "one", "weight": 0.2},
            {"id": "b", "annotation_id": "two", "weight": 0.8},
        ]
        verdict = {
            "rubrics": [
                {
                    "id": "a",
                    "score": 1,
                    "answer_unit_ids": ["M000"],
                    "reason": "covered",
                },
                {"id": "b", "score": 0, "answer_unit_ids": [], "reason": "missing"},
            ]
        }
        score, details = content_score(
            items, verdict, answer_units({"message": 'A says "yes"'})
        )
        self.assertEqual(verdict["rubrics"][0]["answer_spans"], ['A says "yes"'])
        self.assertEqual(score, 0.5)
        self.assertEqual(len(details), 2)

    def test_judge_missing_ids_or_reference_as_candidate_ids_fail(self) -> None:
        items = [{"id": "a", "annotation_id": "one", "weight": 1}]
        for rows in (
            [],
            [
                {
                    "id": "a",
                    "score": 1,
                    "answer_unit_ids": ["GOLD_REFERENCE"],
                    "reason": "x",
                }
            ],
        ):
            with self.assertRaises(ValueError):
                content_score(
                    items, {"rubrics": rows}, answer_units({"message": "actual answer"})
                )

    def test_anchor_match_does_not_prove_semantic_support(self) -> None:
        result = {
            "claims": [
                {
                    "text": "The improvement is 10%.",
                    "citations": [
                        {"chunk_id": "a", "quote": "The improvement is 5%."},
                        {"chunk_id": "missing", "quote": "not a real citation"},
                    ],
                }
            ]
        }
        units, anchors = citation_units(
            result,
            {
                "a": {
                    "paper_id": "paper1",
                    "text": "The improvement is 5%.",
                }
            },
        )
        self.assertEqual(anchors, {"total": 2, "valid": 1})
        self.assertEqual(len(units), 1)
        self.assertEqual(len(units[0]["invalid_citations"]), 1)
        self.assertNotIn("supported", units[0])

    async def test_semantic_judge_can_reject_a_verbatim_citation(self) -> None:
        tasks, labels = adapt_annotations([annotation("a")])
        result = {
            "message": "",
            "claims": [
                {
                    "text": "The improvement is 10%.",
                    "citations": [{"chunk_id": "c", "quote": "The improvement is 5%."}],
                }
            ],
        }
        judge = SimpleNamespace(
            ainvoke=AsyncMock(
                side_effect=[
                    AIMessage(
                        content=json.dumps(
                            {
                                "rubrics": [
                                    {
                                        "id": "a/required",
                                        "score": 0,
                                        "answer_unit_ids": [],
                                        "reason": "wrong number",
                                    }
                                ],
                            }
                        )
                    ),
                    AIMessage(
                        content=json.dumps(
                            {
                                "claims": [
                                    {
                                        "id": "fact-0",
                                        "supported": False,
                                        "reason": "5 is not 10",
                                        "supporting_source_ids": [],
                                    }
                                ]
                            }
                        )
                    ),
                ]
            )
        )
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as directory:
            scored = await score_synthesis(
                tasks[0],
                labels[0],
                {
                    "result": result,
                    "evidence": {
                        "c": {
                            "paper_id": "p",
                            "text": "The improvement is 5%.",
                        }
                    },
                },
                judge,
                Path(directory) / "judge.jsonl",
            )
        self.assertEqual(scored["metrics"]["citation_anchor_rate"], 1)
        self.assertEqual(scored["metrics"]["structured_claim_support_rate"], 0)
        self.assertNotIn("PRIVATE_GOLD_SNIPPET", str(judge.ainvoke.call_args_list[0]))

    async def test_generation_passes_all_papers_and_no_expert_labels(self) -> None:
        tasks, _ = adapt_annotations([annotation("a")])
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as directory:
            root = Path(directory)
            files = {}
            for name in ("A", "B"):
                path = root / (name + ".txt")
                path.write_text(
                    (name + " independent method has measured outcomes. ") * 12,
                    encoding="utf-8",
                )
                files[str(path)] = digest(path.read_bytes())
            call = AsyncMock(
                return_value={
                    "session_status": "ready",
                    "result": {"kind": "answer", "message": "done"},
                }
            )
            with patch("evaluation.scholarqa_run.run_question", call):
                row = await generate_case(
                    tasks[0],
                    Settings(data_dir=root / "db"),
                    object(),
                    "local",
                    files,
                    10,
                )
            self.assertEqual(row["status"], "completed")
            self.assertEqual(len(call.call_args.kwargs["paper_ids"]), 2)
            self.assertNotIn("GOLD_ONLY_SENTINEL", str(call.call_args))

    async def test_budget_reserves_actual_large_output_and_blocks_unknown_usage(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as directory:
            ledger = {
                "path": str(Path(directory) / "ledger.json"),
                "requests": [],
                "token_budget": 20000,
                "cost_budget": 10,
            }
            model = BudgetedModel(SimpleNamespace(), ledger, max_output_tokens=32768)
            with self.assertRaises(RuntimeError):
                model.reserve([HumanMessage(content="small input")])
            self.assertEqual(ledger["requests"], [])

    def test_dataset_hash_and_public_field_isolation(self) -> None:
        tasks, labels = adapt_annotations([annotation("a")])
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as directory:
            root = Path(directory)
            hashes = {}
            for name, rows in (("tasks.jsonl", tasks), ("labels.jsonl", labels)):
                path = root / name
                path.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
                hashes[name] = digest(path.read_bytes())
            save_json(
                root / "manifest.json",
                {
                    "version": SCHEMA_VERSION,
                    "question_count": 1,
                    "sha256": hashes,
                },
            )
            self.assertEqual(len(load_scholar_dataset(root)[0]), 1)
            (root / "tasks.jsonl").write_text("tampered", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_scholar_dataset(root)

    async def test_paid_run_requires_explicit_opt_in(self) -> None:
        with self.assertRaisesRegex(ValueError, "allow-api"):
            await run_scholarqa(SimpleNamespace(allow_api=False))

    async def test_resume_after_generation_does_not_regenerate_or_rescore(self) -> None:
        class InjectedCrash(BaseException):
            """模拟评分前进程终止，不能被普通失败处理吞掉。"""

        tasks, labels = adapt_annotations([annotation("a")])
        with tempfile.TemporaryDirectory(dir=ROOT / "outputs") as directory:
            root = Path(directory)
            dataset = root / "dataset"
            dataset.mkdir()
            hashes = {}
            for name, rows in (("tasks.jsonl", tasks), ("labels.jsonl", labels)):
                path = dataset / name
                path.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
                hashes[name] = digest(path.read_bytes())
            save_json(
                dataset / "manifest.json",
                {
                    "version": SCHEMA_VERSION,
                    "question_count": 1,
                    "sha256": hashes,
                },
            )
            arguments = SimpleNamespace(
                allow_api=True,
                dataset=str(dataset),
                output=str(root / "run"),
                split="all",
                case_id=None,
                limit=0,
                corpus=None,
                source_mode="combined",
                judge_model=None,
                token_budget=100000,
                cost_budget=1,
                timeout=30,
            )
            model = SimpleNamespace()
            model.model_copy = lambda **kwargs: model
            model.bind = lambda **kwargs: model
            generation = AsyncMock(
                return_value={
                    "id": tasks[0]["id"],
                    "status": "completed",
                }
            )
            with (
                patch(
                    "evaluation.scholarqa_run.Settings.from_env",
                    return_value=Settings(deepseek_api_key="synthetic-not-a-real-key"),
                ),
                patch("evaluation.scholarqa_run.create_chat_model", return_value=model),
                patch("evaluation.scholarqa_run.generate_case", generation),
            ):
                with patch(
                    "evaluation.scholarqa_run.score_synthesis",
                    side_effect=InjectedCrash,
                ):
                    with self.assertRaises(InjectedCrash):
                        await run_scholarqa(arguments)
                scorer = AsyncMock(
                    return_value={"metrics": {"rubric_content_coverage": 0.5}}
                )
                with patch("evaluation.scholarqa_run.score_synthesis", scorer):
                    summary = await run_scholarqa(arguments)
                    await run_scholarqa(arguments)
                self.assertEqual(summary["scored"], 1)
                generation.assert_awaited_once()
                scorer.assert_awaited_once()

    async def test_uncited_message_does_not_get_perfect_citation_score(self) -> None:
        tasks, labels = adapt_annotations([annotation("a")])
        judge = SimpleNamespace(
            ainvoke=AsyncMock(
                return_value=AIMessage(
                    content=json.dumps(
                        {
                            "rubrics": [
                                {
                                    "id": "a/required",
                                    "score": 0,
                                    "answer_unit_ids": [],
                                    "reason": "missing",
                                }
                            ],
                        }
                    )
                )
            )
        )
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as directory:
            scored = await score_synthesis(
                tasks[0],
                labels[0],
                {
                    "result": {"message": "A is always best.", "claims": []},
                    "evidence": {},
                },
                judge,
                Path(directory) / "judge.jsonl",
            )
        self.assertIsNone(scored["metrics"]["structured_claim_support_rate"])
        self.assertEqual(scored["unverified_message_unit_ids"], ["M000"])

    async def test_unsolicited_judge_metrics_do_not_replace_measured_scores(
        self,
    ) -> None:
        tasks, labels = adapt_annotations([annotation("a")])
        judge = SimpleNamespace(
            ainvoke=AsyncMock(
                return_value=AIMessage(
                    content=json.dumps(
                        {
                            "rubrics": [
                                {
                                    "id": "a/required",
                                    "score": 0,
                                    "answer_unit_ids": [],
                                    "reason": "missing",
                                }
                            ],
                            "made_up_metric": 1,
                        }
                    )
                )
            )
        )
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as directory:
            scored = await score_synthesis(
                tasks[0],
                labels[0],
                {
                    "result": {"message": "A is always best.", "claims": []},
                    "evidence": {},
                },
                judge,
                Path(directory) / "judge.jsonl",
            )
        self.assertEqual(scored["metrics"]["rubric_content_coverage"], 0)
        self.assertNotIn("made_up_metric", scored["metrics"])
        self.assertEqual(scored["unverified_message_unit_ids"], ["M000"])

    async def test_benchmark_blocks_generic_web_tools_at_both_boundaries(self) -> None:
        from contextlib import asynccontextmanager

        client = SimpleNamespace(
            tools=AsyncMock(
                return_value=[
                    SimpleNamespace(name="search_papers"),
                    SimpleNamespace(name="open_webpage"),
                ]
            ),
            call=AsyncMock(return_value={"papers": []}),
        )

        @asynccontextmanager
        async def connect(*args: object, **kwargs: object):
            yield client

        with patch("evaluation.scholarqa_run.connect_research_tools", connect):
            async with literature_tools(Settings(), online=True) as filtered:
                self.assertEqual(
                    [t.name for t in await filtered.tools()], ["search_papers"]
                )
                with self.assertRaises(ValueError):
                    await filtered.call(
                        "open_webpage", {"url": "https://example.test/gold"}
                    )
                client.call.assert_not_awaited()

    async def test_web_experiment_keeps_tools_and_filters_known_answer_paths(
        self,
    ) -> None:
        """网页模式真实经过适配器，正常来源保留、已知标签路径不能读取。"""
        from contextlib import asynccontextmanager

        client = SimpleNamespace(
            tools=AsyncMock(
                return_value=[
                    SimpleNamespace(name=name)
                    for name in ("search_web", "open_webpage", "find_in_webpage")
                ]
            ),
            call=AsyncMock(
                return_value={
                    "matches": [
                        {"source_url": "https://example.org/original-paper"},
                        {
                            "source_url": (
                                "https://github.com/AkariAsai/ScholarQABench/data"
                            )
                        },
                    ]
                }
            ),
        )

        @asynccontextmanager
        async def connect(*args: object, **kwargs: object):
            yield client

        with patch("evaluation.scholarqa_run.connect_research_tools", connect):
            async with literature_tools(
                Settings(), online=True, allow_web_search=True
            ) as exposed:
                self.assertEqual(len(await exposed.tools()), 3)
                payload = await exposed.call("search_web", {"query": "overfitting"})
                self.assertEqual(
                    payload["matches"],
                    [{"source_url": "https://example.org/original-paper"}],
                )
                self.assertEqual(len(payload["blocked_benchmark_urls"]), 1)
                rejected = await exposed.call(
                    "open_webpage",
                    {"url": "https://example.org/%73cholarqa/labels.json"},
                )
                self.assertIn("error", rejected)
                self.assertEqual(client.call.await_count, 1)

    async def test_missing_web_key_stops_before_any_paid_model_is_created(self) -> None:
        """缺少网页后端时不启动收费研究，也不把报错工具当成已开放网页。"""
        tasks, labels = adapt_annotations([annotation("a")])
        arguments = SimpleNamespace(
            allow_api=True,
            allow_web_search=True,
            timeout=900,
            dataset=None,
            split="all",
            case_id=None,
            limit=1,
            output=str(ROOT / "outputs/evaluations/web-preflight-test"),
            corpus=None,
            source_mode="combined",
        )
        with (
            patch(
                "evaluation.scholarqa_run.load_scholar_dataset",
                return_value=(tasks, labels, {}),
            ),
            patch(
                "evaluation.scholarqa_run.Settings.from_env",
                return_value=Settings(tavily_api_key=""),
            ),
            patch("evaluation.scholarqa_run.create_chat_model") as factory,
        ):
            with self.assertRaisesRegex(ValueError, "TAVILY_API_KEY"):
                await run_scholarqa(arguments)
            factory.assert_not_called()
