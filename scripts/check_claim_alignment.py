"""用固定合成反例回放回答、终端审查和主张回执，不访问模型或资料库。"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
Row = dict[str, Any]

CASES = [
    (
        "dataset",
        "数据集 A 的准确率为 91%。",
        ["数据集 A 的准确率为 77%。", "数据集 B 的准确率为 91%。"],
    ),
    ("direction", "准确率提高了 3%。", ["实验中准确率下降了 3%。"]),
    ("unit", "准确率提高了 3%。", ["实验中准确率提高了 3 个百分点。"]),
    ("unit_pool", "准确率提高了 3%。", ["准确率提高了 3 个百分点，耗时降低了 3%。"]),
    (
        "universal",
        "该方法在所有数据集上均最优。",
        ["该方法在数据集 A 上最优，但在数据集 B 上低于基线。"],
    ),
    ("negation", "该方法显著提高了准确率。", ["该方法未显著提高准确率。"]),
    (
        "split_pool",
        "测试集准确率为 91%。",
        ["验证集准确率为 91%，测试集准确率为 77%。"],
    ),
    (
        "split_separate",
        "测试集准确率为 91%。",
        ["验证集准确率为 91%。", "测试集准确率为 77%。"],
    ),
    ("causal", "数据增强导致准确率提高。", ["数据增强与准确率提高相关。"]),
    (
        "causal_pool",
        "数据增强导致准确率提高。",
        ["数据增强与准确率提高相关。", "过拟合导致准确率降低。"],
    ),
    (
        "hedge_pool",
        "结果可能波动。数据增强导致准确率提高。",
        ["数据增强与准确率提高相关。"],
    ),
    (
        "en_dataset",
        "Dataset A accuracy was 88%.",
        ["Dataset A accuracy was 78%; Dataset B accuracy was 88%."],
    ),
    (
        "en_negation",
        "The model significantly improved accuracy.",
        ["The model did not significantly improve accuracy."],
    ),
    (
        "en_direction",
        "Accuracy decreased by 4 percentage points.",
        ["Accuracy increased by 4 pp."],
    ),
    (
        "en_universal",
        "The model is best on all datasets.",
        ["The model is best overall, but underperforms the baseline on Dataset X."],
    ),
    ("zh_mixed", "所有数据集上均最优。", ["虽在 B 上低于基线，但总体表现最优。"]),
    (
        "symbol",
        "数据集 A-1 准确率提高 2％。",
        ["Dataset A-1 accuracy decreased by 2%."],
    ),
    (
        "conditional",
        "验证集准确率提高了 3%。",
        ["测试集准确率提高了 3%，验证集准确率下降了 3%。"],
    ),
    (
        "hedged",
        "数据增强导致准确率提高。",
        ["数据增强可能导致准确率提高，二者呈正相关。"],
    ),
]

CONTROLS = {
    "dataset": "数据集 B 的准确率为 91%。",
    "direction": "准确率下降了 3%。",
    "unit": "准确率提高了 3 个百分点。",
    "unit_pool": "准确率提高了 3 个百分点。",
    "universal": "该方法在数据集 A 上最优。",
    "negation": "该方法未显著提高准确率。",
    "split_pool": "验证集准确率为 91%。",
    "split_separate": "测试集准确率为 77%。",
    "causal": "数据增强与准确率提高相关。",
    "causal_pool": "过拟合导致准确率降低。",
    "hedge_pool": "数据增强与准确率提高相关，不能断言数据增强导致准确率提高。",
    "en_dataset": "数据集 A 的准确率为 78%。",
    "en_negation": "The model did not significantly improve accuracy.",
    "en_direction": "准确率提高了 4 个百分点。",
    "en_universal": (
        "The model is best overall, but underperforms the baseline on Dataset X."
    ),
    "zh_mixed": "虽在 B 上低于基线，但总体表现最优。",
    "symbol": "数据集 A-1 准确率下降 2％。",
    "conditional": "测试集准确率提高了 3%，验证集准确率下降了 3%。",
    "hedged": "数据增强可能导致准确率提高。",
}


def replay(text: str, quotes: list[str]) -> Row:
    """用同一组逐字引文分别回放三个入口。

    Parameters
    ----------
    text : str
        待核对的结论或对照句。
    quotes : list[str]
        独立的合成证据片段。

    Returns
    -------
    dict
        保留原始渲染、终端报告、规则输出和模拟模型提交的支持立场。
    """
    from papertrail.answer_audit import render_audit
    from papertrail.citations import Citation, Claim
    from papertrail.claim_review import Review, assess, passage_digest, review_counts
    from papertrail.responses import Response, render_response
    from papertrail.statement_review import statement_warnings

    evidence = {
        f"c{i}": {
            "chunk_id": f"c{i}",
            "paper_id": "paper",
            "text": q,
            "title": "合成证据",
        }
        for i, q in enumerate(quotes)
    }
    citations = [Citation(chunk_id=k, quote=p["text"]) for k, p in evidence.items()]
    state = {"evidence": evidence, "scope": {"paper_ids": ["paper"]}}
    task: Row = {
        "claim": text,
        "receipts": [
            {
                "call_id": "offline",
                "chunk_ids": list(evidence),
                "digests": {k: passage_digest(p) for k, p in evidence.items()},
            }
        ],
    }
    rejected = []
    for citation in citations:
        review = Review(
            **citation.model_dump(), stance="supports", reason="模拟模型一律声称支持"
        )
        try:
            task = assess(task, review, state, None)
        except ValueError as error:
            rejected.append(str(error))
    result: Row = {
        "text": text,
        "quotes": quotes,
        "warnings": statement_warnings(text, quotes),
        "simulated_reviews": task,
        "review_counts": review_counts(task),
        "rejected": rejected,
    }
    drafts = {
        "free": Response(message=text),
        "structured": Response(facts=[Claim(text=text, citations=citations)]),
    }
    for key, draft in drafts.items():
        output = render_response(draft, evidence, ["paper"])
        snapshot = (
            {"result": output, "verification": output}
            if not output["valid"]
            else {"result": output}
        )
        code = "M1" if key == "free" else "F1"
        result[key] = {
            "response": output,
            "audit": render_audit(snapshot),
            "detail": render_audit(snapshot, code),
            "audit_with_plan": render_audit({**snapshot, "plan": {"t": task}}),
        }
    return result


def main() -> None:
    """保存独立时间戳快照，保留修复前后的全部对照。"""
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit(f"请使用 {PYTHON}")
    sys.path.insert(0, str(ROOT))
    modules = [
        "answer_audit",
        "claim_review",
        "statement_review",
        "number_review",
        "citations",
        "responses",
    ]
    sources = [Path(__file__), *[ROOT / "papertrail" / f"{m}.py" for m in modules]]
    report: Row = {
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "cases": {},
    }
    for key, text, quotes in CASES:
        report["cases"][key] = {
            "counterexample": replay(text, quotes),
            "control": replay(CONTROLS[key], quotes),
        }
    for group in ("counterexample", "control"):
        rows = {k: v[group] for k, v in report["cases"].items()}
        summary = {
            "n": len(rows),
            "statement_warnings": [k for k, v in rows.items() if v["warnings"]],
            "review_rejections": [k for k, v in rows.items() if v["rejected"]],
            **{
                mode + "_valid": sum(
                    v[mode]["response"]["valid"] for v in rows.values()
                )
                for mode in ("free", "structured")
            },
        }
        report[group] = summary
        print(group, json.dumps(summary, ensure_ascii=False))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = ROOT / ".runtime" / f"claim_alignment_{stamp}.json"
    path.parent.mkdir(exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(path)


if __name__ == "__main__":
    main()
