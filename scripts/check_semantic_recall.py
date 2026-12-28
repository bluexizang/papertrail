"""仅用公开开发集和第一版合成题对照三种本地候选排序，不调用生成模型。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / ".runtime/site-packages"))

from papertrail.project_recall import rank_notes  # noqa: E402
from papertrail.project_semantic import rank_semantic  # noqa: E402
from scripts import check_memory_recall as dev  # noqa: E402

V1 = ROOT / "scripts/fixtures/memory_transfer_v1.json"
V1_HASH = "b19d4648137d10a4f98a32e350fb8cd53cb2cee914b554d1a050e00212317fd2"


def _groups() -> list[dict[str, Any]]:
    """统一两个开发组与两个首版迁移组的多目标格式。"""
    data = V1.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != V1_HASH:
        raise ValueError("第一版迁移题校验失败。")
    groups = [
        {
            "notes": notes,
            "cases": [(q, [label] if label else []) for q, label in cases],
        }
        for notes, cases in (
            (dev._NOTES, dev._CASES),
            (dev._SPEECH_NOTES, dev._SPEECH_CASES),
        )
    ]
    return groups + json.loads(data)


def _predict(
    method: str, rows: list[dict[str, str]], query: str, threshold: float
) -> list[str]:
    """纯语义只按阈值和前三名截断，另外两组走产品排序入口。"""
    if method == "纯语义":
        ranked = rank_semantic(rows, query)
        if ranked is None:
            raise RuntimeError("语义评分不可用，拒绝将缺失评分计为未命中。")
        return [row["id"] for score, row in ranked[:3] if score >= threshold]
    chosen = rank_notes(rows, query, automatic=True, semantic=method == "混合")
    return [row["id"] for row in chosen]


def evaluate(threshold: float = 0.55, repeats: int = 3) -> dict[str, Any]:
    """用相同已筛选候选集对照三种排序，分离冷加载和热查询。

    Parameters
    ----------
    threshold : float
        纯语义基线的最低余弦分数。
    repeats : int
        文档向量预热后，每种策略对每题的计时次数。

    Returns
    -------
    dict
        命中按问题计数，误带只统计正例。耗时不含数据库、模型生成或授权。
    """
    if not -1 <= threshold <= 1 or repeats < 1:
        raise ValueError("阈值必须在 [-1, 1]，计时轮数至少为 1。")
    samples = []
    for group in _groups():
        rows = [
            {"id": key, "kind": kind, "text": text}
            for key, (kind, text) in reversed(group["notes"].items())
        ]
        samples.extend((rows, q, set(labels)) for q, labels in group["cases"])
    start = time.perf_counter()
    if rank_semantic(samples[0][0], samples[0][1], timeout_s=10) is None:
        raise RuntimeError("本地模型不可用，请核对文件、校验值及 CPU 运行库。")
    first_ms = (time.perf_counter() - start) * 1000
    summary: dict[str, Any] = {
        "题数": len(samples),
        "正例": sum(bool(expected) for _, _, expected in samples),
        "负例": sum(not expected for _, _, expected in samples),
        "纯语义最低余弦": threshold,
        "首次语义查询毫秒": round(first_ms, 3),
        "每题计时次数": repeats,
    }
    for method in ("词法", "纯语义", "混合"):
        hits = full = extras = false_positive = exact = 0
        for rows, query, expected in samples:
            actual = set(_predict(method, rows, query, threshold))
            if expected:
                hits += bool(expected & actual)
                full += expected <= actual
                extras += bool(actual - expected)
            else:
                false_positive += bool(actual)
            exact += actual == expected
        times = []
        for _ in range(repeats):
            for rows, query, _expected in samples:
                start = time.perf_counter()
                _predict(method, rows, query, threshold)
                times.append((time.perf_counter() - start) * 1000)
        summary[method] = {
            "命中至少一项": hits,
            "全部目标命中": full,
            "正例误带": extras,
            "负例误报": false_positive,
            "完全正确含负例": exact,
            "热查询平均毫秒": round(statistics.mean(times), 3),
            "热查询中位毫秒": round(statistics.median(times), 3),
            "热查询P95毫秒": round(sorted(times)[math.ceil(len(times) * 0.95) - 1], 3),
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", default=0.55, type=float)
    parser.add_argument("--repeats", default=3, type=int)
    args = parser.parse_args()
    print(
        json.dumps(evaluate(args.threshold, args.repeats), ensure_ascii=False, indent=2)
    )
