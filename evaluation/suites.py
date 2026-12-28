"""低成本组件实验；显式区分真实文本、合成 PDF 和脚本模型。"""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
    messages_to_dict,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from evaluation.metrics import normalized
from papertrail.citations import AnswerDraft, Citation, Claim, validate_answer
from papertrail.config import PYTHON, ROOT, Settings
from papertrail.context import build_context
from papertrail.tokens import estimate_tokens
from tests.helpers import write_fixture_pdf

DEFAULT_GROUPS = {
    "retrieval": ("keyword", "grep", "dense", "hybrid"),
    "rag_baselines": ("full_context", "grep", "keyword", "dense", "hybrid"),
    "scope_isolation": ("no_filter", "pre_filter", "post_filter"),
    "performance": ("keyword",),
    "chunking": (
        "tokens256",
        "tokens512",
        "tokens1024",
        "overlap512",
        "paragraph",
        "neighbors",
    ),
    "document_parsing": ("plain", "layout"),
    "context": ("full_history", "sliding", "production", "model_summary"),
    "citation": ("no_check", "exists", "quote", "semantic"),
    "tool_scaling": ("10", "30", "50", "100", "200"),
    "fault_injection": ("existing_suite",),
    "mcp": ("direct", "stdio"),
    "agent_strategies": ("fixed", "react", "plan_execute", "reflection", "adaptive"),
    "memory": ("assessment",),
    "online": ("assessment",),
}


def component_case(
    suite: str,
    group: str,
    case: dict[str, Any],
    chunks: list[dict[str, Any]],
    config: Any,
) -> dict[str, Any]:
    """执行一个组件实验；不可测量的质量指标保持未知。"""
    if suite == "chunking":
        text = "\n\n".join(
            c["text"] for c in chunks if c["original_paper_id"] in case["paper_ids"]
        )
        # 这是隔离的切分实验，先消除生产 overlap 对原文的重构影响。
        text = (
            Path(config.dataset) / "corpus" / (case["paper_ids"][0] + ".txt")
        ).read_text("utf-8")
        if group in {"paragraph", "neighbors"}:
            parts = [p for p in text.splitlines() if p.strip()]
            if group == "neighbors":
                parts = [
                    "\n".join(parts[max(0, i - 1) : i + 2]) for i in range(len(parts))
                ]
        else:
            size = int(group.replace("tokens", "").replace("overlap", ""))
            splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                encoding_name="cl100k_base",
                chunk_size=size,
                chunk_overlap=64 if "overlap" in group else 0,
            )
            parts = splitter.split_text(text)
        gold = case["gold_evidence"]
        preserved = sum(
            any(normalized(g["text"]) in normalized(p) for p in parts) for g in gold
        )
        return {
            "metrics": {
                "anchor_preservation": preserved / len(gold) if gold else None,
                "chunks": len(parts),
                "indexed_estimated_tokens": estimate_tokens(parts),
            },
            "scope": "anchor integrity only; no re-embedding or answer accuracy",
        }
    if suite == "tool_scaling":
        count = int(group)
        schemas = [
            {
                "name": f"read_paper_{i:03d}",
                "description": "Read paper full text by identifier",
                "parameters": {
                    "type": "object",
                    "properties": {"paper_id": {"type": "string"}},
                    "required": ["paper_id"],
                },
            }
            for i in range(count)
        ]
        return {
            "evidence_kind": "synthetic_schemas",
            "metrics": {
                "schema_estimated_tokens": estimate_tokens(schemas),
                "tools": count,
                "model_selection_accuracy": None,
            },
            "scope": "token scaling only, no model decision",
        }
    if suite == "document_parsing":
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as temp:
            path = Path(temp) / "controlled.pdf"
            texts = [
                "LEFT: alpha = 3.14. RIGHT: beta = 2.71.",
                "Table: method A accuracy 83.4; method B accuracy 81.2.",
                "",
            ]
            write_fixture_pdf(path, texts)
            reader = PdfReader(path)
            pages = [
                p.extract_text(
                    extraction_mode="layout" if group == "layout" else "plain"
                )
                or ""
                for p in reader.pages
            ]
            anchors = ["alpha = 3.14", "beta = 2.71", "83.4", "81.2"]
            real_pdfs = []
            for pdf in sorted((ROOT / "data/demo").glob("*.pdf")):
                parsed = PdfReader(pdf)
                started = time.perf_counter()
                extracted = [
                    page.extract_text(extraction_mode=group) or ""
                    for page in parsed.pages
                ]
                real_pdfs.append(
                    {
                        "filename": pdf.name,
                        "pages": len(extracted),
                        "characters": sum(len(x) for x in extracted),
                        "empty_pages": sum(not x.strip() for x in extracted),
                        "extraction_seconds": time.perf_counter() - started,
                    }
                )
            return {
                "real_pdf_observations": real_pdfs,
                "evidence_kind": "synthetic_pdf",
                "metrics": {
                    "key_fact_retention": sum(x in " ".join(pages) for x in anchors)
                    / len(anchors),
                    "empty_page_detection": float(not pages[2].strip()),
                    "table_cell_correctness": None,
                    "formula_correctness": None,
                },
                "scope": "text stream and empty-page smoke; "
                "not a real two-column/table benchmark",
            }
    if suite == "context":
        raw = "Evidence value is 83.4 under source-only supervision. " * 300
        messages = []
        for i in range(12):
            messages += [
                HumanMessage(content=f"Question {i}; use source labels only"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": str(i),
                            "name": "read_passage",
                            "args": {"chunk_id": "p:c"},
                        }
                    ],
                ),
                ToolMessage(
                    content=json.dumps({"passage": {"chunk_id": "p:c", "text": raw}}),
                    tool_call_id=str(i),
                    name="read_passage",
                ),
                AIMessage(content="Observed 83.4."),
            ]
        messages += [
            HumanMessage(
                content="Correction: use source labels only; compare the same split."
            )
        ]
        state = {
            "messages": messages_to_dict(messages),
            "scope": {"paper_ids": ["p"]},
            "notes": {
                "goal": "compare same split",
                "confirmed": ["source labels only"],
            },
            "evidence": {"p:c": {"chunk_id": "p:c", "paper_id": "p", "text": raw}},
            "search_calls": 12,
            "tool_calls": 12,
            "model_rounds": 12,
            "question": "Correction: use source labels only; compare the same split.",
        }
        if group == "model_summary":
            return {
                "status": "not_run",
                "reason": "requires budgeted model call and semantic review",
            }
        if group == "production":
            packed, metrics = build_context(
                state, Settings(max_context_tokens=12000), []
            )
        else:
            packed = messages if group == "full_history" else messages[-5:]
            metrics = {}
        serialized = json.dumps([m.model_dump(mode="json") for m in packed])
        return {
            "evidence_kind": "synthetic_conversation",
            "metrics": {
                "estimated_input_tokens": estimate_tokens(serialized),
                "current_correction_retained": float(state["question"] in serialized),
                "protected_number_visible": float("83.4" in serialized),
                "actual_cache_hit_rate": None,
                "followup_answer_accuracy": None,
            },
            "context_metrics": metrics,
        }
    if suite == "citation":
        passage = {
            "chunk_id": "p:c",
            "paper_id": "p",
            "title": "Synthetic",
            "page": 1,
            "text": "The method achieves 83.4 percent on split A.",
        }
        entries = [
            ("correct", "The score is 83.4 on split A.", "p:c", passage["text"], True),
            (
                "invented_source",
                "The score is 83.4.",
                "ghost:c",
                passage["text"],
                False,
            ),
            (
                "invented_quote",
                "The score is 98.4.",
                "p:c",
                "The score is 98.4 percent.",
                False,
            ),
            (
                "unsupported_claim",
                "It always scores 99 percent on every dataset.",
                "p:c",
                passage["text"],
                False,
            ),
        ]
        if group == "semantic":
            return {
                "status": "not_run",
                "reason": "no independently validated semantic judge configured",
            }
        outcomes = []
        for name, text, cid, quote, supported in entries:
            draft = AnswerDraft(
                claims=[
                    Claim(text=text, citations=[Citation(chunk_id=cid, quote=quote)])
                ]
            )
            accepted = (
                True
                if group == "no_check"
                else cid in {"p:c"}
                if group == "exists"
                else validate_answer(draft, {"p:c": passage})["valid"]
            )
            outcomes.append(
                {
                    "scenario": name,
                    "accepted": accepted,
                    "semantically_supported": supported,
                }
            )
        invalid = [o for o in outcomes if not o["semantically_supported"]]
        return {
            "evidence_kind": "controlled_citations",
            "cases": outcomes,
            "metrics": {
                "invalid_detection": sum(not x["accepted"] for x in invalid)
                / len(invalid),
                "correct_acceptance": float(outcomes[0]["accepted"]),
                "semantic_false_acceptance": float(outcomes[-1]["accepted"]),
            },
        }
    if suite == "fault_injection":
        completed = subprocess.run(
            [str(PYTHON), str(ROOT / "run.py"), "test", "--suite", "failures"],
            cwd=ROOT,
            capture_output=True,
            timeout=max(config.timeout, 180),
        )
        return {
            "status": "completed" if completed.returncode == 0 else "failed",
            "evidence_kind": "scripted_faults_real_runtime",
            "stdout": completed.stdout.decode("utf-8", errors="replace"),
            "stderr": completed.stderr.decode("utf-8", errors="replace"),
            "metrics": {
                "regression_suite_pass": float(completed.returncode == 0),
                "real_model_recovery_rate": None,
            },
        }
    if suite == "mcp":
        return mcp_probe(group, config.timeout)
    reasons = {
        "agent_strategies": "production ReAct and citation repair are tested; "
        "planning/strategy quality needs budgeted live paired runs",
        "memory": "persistent per-scope history and notes exist; "
        "no established cross-session preference labels",
        "online": "time-varying sources require explicit API budget and snapshots; "
        "Tavily remains unconfigured",
    }
    if suite in reasons:
        return {"status": "not_run", "reason": reasons[suite]}
    raise ValueError("未知组件套件：" + suite)


def mcp_probe(group: str, timeout: float) -> dict[str, Any]:
    """真实 stdio 与同一函数直接调用比较，不把进程冷启动算到每次调用。"""
    import asyncio

    from papertrail.library import PaperLibrary
    from papertrail.mcp_client import connect_library

    with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as temp:
        settings = Settings(data_dir=Path(temp) / "data")
        source = Path(temp) / "text.txt"
        source.write_text("Controlled MCP latency probe. alpha 83.4", encoding="utf-8")
        library = PaperLibrary(settings)
        library.ingest(source, keyword_only=True)
        library.close()
        times = []
        startup = None
        if group == "direct":
            library = PaperLibrary(settings)
            try:
                for _ in range(10):
                    start = time.perf_counter()
                    library.list_papers()
                    times.append(time.perf_counter() - start)
            finally:
                library.close()
        else:

            async def probe() -> None:
                nonlocal startup
                start = time.perf_counter()
                async with connect_library(settings) as client:
                    startup = time.perf_counter() - start
                    for _ in range(10):
                        start = time.perf_counter()
                        await client.call("list_papers", {})
                        times.append(time.perf_counter() - start)

            asyncio.run(asyncio.wait_for(probe(), timeout=timeout))
        return {
            "evidence_kind": "real_stdio" if group == "stdio" else "direct_function",
            "metrics": {
                "mean_call_seconds": sum(times) / len(times),
                "startup_seconds": startup,
            },
            "calls_seconds": times,
        }
