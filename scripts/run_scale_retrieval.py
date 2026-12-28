"""离线评分真实多规模 Dense/Hybrid 检索，生成模型故障不影响此阶段。"""

from __future__ import annotations

import json
import site
import sqlite3
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
site.addsitedir(str(ROOT / ".runtime/site-packages"))
sys.path[:0] = [str(ROOT / ".runtime/site-packages"), str(ROOT)]

from evaluation.runner import append_row, read_rows
from papertrail.config import Settings
from papertrail.library import PaperLibrary
from scripts.evaluate_supplement import BASE
from scripts.run_full_context_followup import frozen

OUT = ROOT / "outputs/evaluations/rag-followup-20261206/scale-retrieval"
DATA = ROOT / "outputs/evaluations/rag-followup-20261206/scale-rag/worker-1/runtime-data"


def main() -> None:
    """冻结候选池和支持论文，只以查询传入真实检索接口。"""
    corpus, jobs = frozen()
    cases = {c["id"]: c for c in json.loads((BASE / "frozen_sample.json").read_text("utf-8"))["mdaqa"]}
    settings = replace(Settings.from_env(), data_dir=DATA, tavily_api_key="", embedding_token_budget=4000000,
                       request_timeout=180)
    with sqlite3.connect(DATA / "library.sqlite3") as db:
        rows = list(db.execute("SELECT title,paper_id FROM papers"))
    by_title = dict(rows)
    mapping = {key: by_title[path.stem] for key, path in corpus.items()}
    reverse = {value: key for key, value in mapping.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / "retrieval.jsonl"
    done = {row["key"] for row in read_rows(output)}
    library = PaperLibrary(settings)
    try:
        for job in jobs:
            if job["n"] not in (5, 20, 100):
                continue
            gold = {"mda:" + item for item in cases[job["id"]]["support"]}
            for mode in ("dense", "hybrid"):
                key = f"{job['id']}:{mode}:{job['n']}"
                if key in done:
                    continue
                started = time.perf_counter()
                result: dict[str, Any] = {"key": key, "id": job["id"], "n": job["n"], "mode": mode}
                try:
                    found = library.search(job["question"], [mapping[p] for p in job["pool"]], 8, mode)
                    matches = found["matches"]
                    ranked5 = list(dict.fromkeys(reverse[m["paper_id"]] for m in matches[:5]))
                    ranked8 = list(dict.fromkeys(reverse[m["paper_id"]] for m in matches[:8]))
                    hits = [index for index, paper in enumerate(ranked5, 1) if paper in gold]
                    result.update(status="completed", matches=matches, diagnostics=found["diagnostics"],
                        gold_papers=sorted(gold), retrieved_papers_at_5_chunks=ranked5,
                        paper_recall_at_5_chunks=len(gold.intersection(ranked5)) / len(gold),
                        paper_recall_at_8_chunks=len(gold.intersection(ranked8)) / len(gold),
                        all_gold_at_5_chunks=gold.issubset(ranked5),
                        first_relevant_paper_mrr=1 / min(hits) if hits else 0)
                except Exception as error:
                    result.update(status="failed", error_type=type(error).__name__, error_summary=str(error)[:240])
                result["elapsed_seconds"] = time.perf_counter() - started
                append_row(output, result)
            print(f"retrieval {job['id']} n={job['n']}", flush=True)
    finally:
        library.close()


if __name__ == "__main__":
    main()
