"""使用项目真实函数运行离线学习例子，并可摘要读取已有 trace。"""

from __future__ import annotations

import argparse
import json
import site
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")


def prepare_environment() -> None:
    """校验指定解释器并启用项目私有依赖。

    Raises
    ------
    RuntimeError
        当前解释器不符合项目要求。
    """
    if Path(sys.executable).resolve() != EXPECTED_PYTHON.resolve():
        raise RuntimeError(f"必须使用指定解释器：{EXPECTED_PYTHON}")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    dependency_path = ROOT / ".runtime" / "site-packages"
    if dependency_path.is_dir():
        site.addsitedir(str(dependency_path))
        sys.path.insert(0, str(dependency_path))
    sys.path.insert(0, str(ROOT))


def retrieval_examples() -> dict[str, Any]:
    r"""调用真实算法函数，核对报告中的数值和引用例子。

    使用 :math:`\hat e=e/\|e\|_2`、
    :math:`\mathrm{RRF}(d)=\sum_r 1/(60+\mathrm{rank}_r(d))`。

    Returns
    -------
    dict[str, Any]
        向量、排名、检索指标和合成引用验证结果。
    """
    from papertrail.citations import AnswerDraft, validate_answer
    from papertrail.embeddings import normalized_vectors
    from papertrail.evaluation import score_case
    from papertrail.library import reciprocal_rank_fusion

    vectors = normalized_vectors([[3.0, 4.0], [4.0, 3.0]], dimensions=2)
    assert vectors.shape == (2, 2)
    cosine = float(vectors[0] @ vectors[1])
    assert abs(cosine - 0.96) < 1e-6

    rankings = [["A", "B", "C"], ["C", "B", "D"]]
    fused = reciprocal_rank_fusion(rankings, limit=4)
    assert fused == ["C", "B", "A", "D"]

    case = {
        "expected_papers": ["rag"],
        "expected_pages": [4],
        "answerable": True,
    }
    matches = [
        {"paper_id": "other", "page": 1},
        {"paper_id": "other", "page": 2},
        {"paper_id": "rag", "page": 2},
    ]
    metrics = score_case(case, matches)
    assert metrics["document_recall"] == 1.0
    assert metrics["page_hit"] == 0.0
    assert metrics["reciprocal_rank"] == 1.0 / 3.0

    evidence = {
        "demo:chunk": {
            "chunk_id": "demo:chunk",
            "paper_id": "demo",
            "title": "合成学习笔记",
            "page": None,
            "location": "第 1 行",
            "text": "Traceable evidence is essential.",
        }
    }
    draft = AnswerDraft.model_validate(
        {
            "claims": [
                {
                    "text": "这是一条用于学习出处校验的合成结论。",
                    "citations": [
                        {"chunk_id": "demo:chunk", "quote": "Traceable evidence"}
                    ],
                }
            ]
        }
    )
    valid_status = validate_answer(draft, evidence, ["demo"])["status"]
    draft.claims[0].citations[0].quote = "invented evidence"
    invalid_status = validate_answer(draft, evidence, ["demo"])["status"]
    assert valid_status == "cited"
    assert invalid_status == "needs_revision"
    return {
        "scope": "离线教学例子；没有调用云端、训练模型或执行完整业务回归。",
        "normalized_vectors": vectors.tolist(),
        "cosine": cosine,
        "rrf_rankings": rankings,
        "rrf_result": fused,
        "retrieval_metric_example": metrics,
        "citation_statuses": {
            "original_quote": valid_status,
            "invented_quote": invalid_status,
        },
    }


def summarize_trace(path: Path) -> dict[str, Any]:
    """读取已有任务记录，输出控制流摘要，不展示全文证据。

    Parameters
    ----------
    path : pathlib.Path
        用户指定的已有 trace.json。

    Returns
    -------
    dict[str, Any]
        事件、轮数、结果状态、结论数量和原始 usage。
    """
    resolved_path = path.expanduser().resolve()
    value = json.loads(resolved_path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict) or not isinstance(value.get("result"), dict):
        raise ValueError("需要包含 result 对象的 PaperTrail trace.json。")
    if value.get("schema_version") != "3.0":
        raise ValueError("请提供当前 schema_version=3.0 的运行记录。")
    events = value.get("timeline", [])
    if not isinstance(events, list) or any(
        not isinstance(event, dict) for event in events
    ):
        raise ValueError("trace 的 events 必须为对象数组。")
    fields = ("kind", "name", "status", "reason", "duration_ms", "error")
    result = value["result"]
    return {
        "source": str(resolved_path),
        "model_rounds": value.get("model_rounds"),
        "search_calls": value.get("search_calls"),
        "tool_calls": value.get("tool_calls"),
        "token_usage": value.get("token_usage", {}),
        "status": result.get("status"),
        "accepted_claims": len(result.get("claims", [])),
        "invalid_claims": result.get("invalid_claims", 0),
        "events": [
            {key: event[key] for key in fields if key in event} for event in events
        ],
    }


def main() -> int:
    """解析可选 trace 参数，打印 JSON 学习结果。

    Returns
    -------
    int
        正常完成时为 0；输入或运行错误交由解释器明确报告。
    """
    prepare_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, help="额外摘要读取一份已有任务记录")
    arguments = parser.parse_args()
    output = retrieval_examples()
    if arguments.trace is not None:
        output["trace_summary"] = summarize_trace(arguments.trace)
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
