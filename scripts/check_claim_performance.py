"""离线回放系统性能论文合成陈述，仅检验提示是否出现。"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
FIXTURE = ROOT / "scripts/fixtures/claim_performance_v1.json"
DIGEST = "3db89229741bf5bbf3eb73b081bf1e4fe67bfd9bc5bbf6269651b097988eccfd"


def main() -> None:
    """固定题库指纹，分别保留结构化事实和自由正文的逐题审查记录。"""
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit(f"请使用 {PYTHON}")
    raw = FIXTURE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise SystemExit("题库指纹不一致，请检查换行或题目变更。")
    sys.path.insert(0, str(ROOT))
    from scripts.check_claim_alignment import replay

    cases = {}
    for item in json.loads(raw):
        cases[item["id"]] = {
            role: replay(item[role], item["quotes"])
            for role in ("counterexample", "control")
        }
    summary = {}
    for role in ("counterexample", "control"):
        rows = {key: item[role] for key, item in cases.items()}
        summary[role] = {
            "n": len(rows),
            "flagged": [key for key, row in rows.items() if row["warnings"]],
            "silent": [key for key, row in rows.items() if not row["warnings"]],
            "unbound": [
                key
                for key, row in rows.items()
                if "未绑定出处" in row["free"]["detail"]
            ],
            "valid": sum(
                row["structured"]["response"]["valid"] for row in rows.values()
            ),
        }
    modules = [
        "claim_alignment",
        "statement_review",
        "number_review",
        "answer_audit",
        "responses",
        "claim_review",
        "citations",
    ]
    sources = [
        Path(__file__),
        ROOT / "scripts/check_claim_alignment.py",
        *(ROOT / f"papertrail/{m}.py" for m in modules),
    ]
    report = {
        "fixture_sha256": DIGEST,
        "sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},
        "summary": summary,
        "cases": cases,
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = ROOT / ".runtime" / f"claim_performance_{stamp}.json"
    path.parent.mkdir(exist_ok=True)
    with path.open("x", encoding="utf8") as fp:
        json.dump(report, fp, ensure_ascii=False, indent=2)
    print(path)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
