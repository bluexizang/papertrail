"""对未执行的 100 篇全文请求进行同协议的本地容量预检。"""

from __future__ import annotations

import json
import site
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
site.addsitedir(str(ROOT / ".runtime/site-packages"))
sys.path[:0] = [str(ROOT / ".runtime/site-packages"), str(ROOT)]

from evaluation.rag_selection import SYSTEM
from evaluation.runner import read_rows
from papertrail.config import Settings
from papertrail.tokens import estimate_tokens
from scripts.evaluate_qasper import save_json
from scripts.run_full_context_followup import OUTPUT, frozen


def main() -> None:
    """计算所有 100 篇任务，分别保留真实发送与估算结果。"""
    corpus, jobs = frozen()
    actual = {row["key"]: row for path in OUTPUT.glob("worker-*/generations.jsonl") for row in read_rows(path)}
    limit = Settings.from_env().model_context_tokens
    rows = []
    for job in (j for j in jobs if j["n"] == 100):
        evidence = [{"paper_id": key, "text": corpus[key].read_text("utf-8")} for key in job["pool"]]
        contents = [SYSTEM, "Documents:\n" + json.dumps(evidence, ensure_ascii=False) + "\nQuestion: " + job["question"]]
        estimated = estimate_tokens(contents)
        rows.append({"key": job["key"], "id": job["id"], "estimated_input_tokens": estimated,
                     "configured_limit": limit, "output_reserve": 8192, "margin": 4096,
                     "preflight_status": "estimated_over_configured_limit" if estimated + 8192 + 4096 > limit else "within_estimate",
                     "actual_run_status": actual.get(job["key"], {}).get("status", "not_run")})
    save_json(OUTPUT / "preflight-100.json", rows)
    print(f"preflight {len(rows)} cases; estimated over limit: "
          f"{sum(r['preflight_status'] == 'estimated_over_configured_limit' for r in rows)}")


if __name__ == "__main__":
    main()
