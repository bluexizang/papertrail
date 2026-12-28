"""复核 QASPER 留出集，默认不加载产品，显式 --evaluate 才评测。

按论文 ID 排序，在摘要和正文有数字轮数的 69 篇中排除已读前 10 篇。
Codex 在看预测前逐篇判读，非 QASPER 人工标签。固定值限主实验明确
训练轮数，含统一下游微调。预训练后明确主训练时仅认后者。选最佳
检查点不等同提前停止。只适用某个子任务、基线、调度间隔、预训练、
近似收敛、早停、上限和多种设置均不支持断言论文有一个固定值。
accepted 是本篇按正文顺序从零编号的可接受锚点，span 为左闭右开字符区间。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

if __package__:
    from . import check_matrix_qasper as source
else:
    import check_matrix_qasper as source

FIXTURE = Path(__file__).with_name("fixtures") / "epochs_holdout_v1.json"
FROZEN = "e78c4f3fa7e1f295855e0ab8db9618cffa2f88c002daba1e8875d552c829ec52"
Row = source.Row


def fingerprint(parts: list[Row]) -> str:
    """对全部产品输入片段（含图表标题）计算稳定指纹。"""
    raw = json.dumps(parts, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def mentions(parts: list[Row]) -> list[Row]:
    """按筛选规则重建正文锚点，不输出原文。"""
    return [
        {
            "chunk_id": part["chunk_id"],
            "span": list(match.span()),
            "number": int(match.group().split()[0]),
            "paragraph_sha256": hashlib.sha256(part["text"].encode()).hexdigest(),
        }
        for part in parts
        if "/figures_and_tables/" not in part["chunk_id"]
        for match in source.MENTION.finditer(part["text"])
    ]


def verify() -> tuple[list[Row], dict[str, list[Row]]]:
    """从锁定的本地语料重建顺序，核对每篇输入和全部证据位置。"""
    frozen = FIXTURE.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(frozen).hexdigest() != FROZEN:
        raise ValueError("留出集指纹变化，停止验证。")
    fixture = json.loads(frozen)
    raw = source.SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != fixture["source_sha256"]:
        raise ValueError("本地 QASPER 语料指纹变化。")
    cohort = {}
    for pid, paper in sorted(json.loads(raw).items()):
        parts = source.passages(pid, paper)
        if mentions(parts):
            cohort[pid] = parts
    rows = fixture["rows"]
    if (
        len(cohort) != 69
        or list(cohort)[:10] != list(source.REVIEW)
        or list(cohort)[10:] != [row["paper_id"] for row in rows]
    ):
        raise ValueError("筛选集合或顺序变化。")
    for row in rows:
        pid = row["paper_id"]
        parts = cohort[pid]
        anchors = mentions(parts)
        if (
            fingerprint(parts) != row["passages_sha256"]
            or anchors != row["anchors"]
            or bool(row["accepted"]) != (row["expected"] is not None)
            or any(anchors[i]["number"] != row["expected"] for i in row["accepted"])
        ):
            raise ValueError(f"{pid} 输入或锚点不匹配。")
    return rows, cohort


def score(row: Row, parts: list[Row], cell: Row) -> Row:
    """仅对明确断言检查数值，并要求证据逐字覆盖可接受的数字和单位。"""
    found = cell["status"] == "found"
    expected = row["expected"]
    numbers = re.findall(r"\d+", str(cell["value"])) if found else []
    exact = expected is not None and numbers == [str(expected)]
    chunks = {part["chunk_id"]: part for part in parts}
    matched = exact and any(
        hit["value"] == cell["value"]
        and source.anchored(hit, chunks[anchor["chunk_id"]])
        and hit["start"] <= anchor["span"][0]
        and hit["end"] >= anchor["span"][1]
        for index in row["accepted"]
        for anchor in [row["anchors"][index]]
        for hit in cell["evidence"]
    )
    return {
        "paper_id": row["paper_id"],
        "category": row["category"],
        "expected": expected,
        "status": cell["status"],
        "numbers": numbers,
        "exact": exact,
        "anchored": matched,
    }


def evaluate(rows: list[Row], cohort: dict[str, list[Row]]) -> Row:
    """逐篇运行产品，仅返回计数和脱离原文的数值明细。"""
    from papertrail.project_matrix_auto import extract_fields

    field = source.FIELDS[0]
    details = []
    for row in rows:
        parts = cohort[row["paper_id"]]
        cell = extract_fields(parts, list(source.FIELDS))[field]
        details.append(score(row, parts, cell))
    asserted = [d for d in details if d["status"] == "found"]
    fixed = sum(d["expected"] is not None for d in details)
    correct = sum(d["anchored"] for d in asserted)
    return {
        "statuses": Counter(d["status"] for d in details),
        "asserted": len(asserted),
        "fixed": fixed,
        "exact": sum(d["exact"] for d in asserted),
        "anchored": correct,
        "anchored_precision": correct / len(asserted) if asserted else None,
        "anchored_recall": correct / fixed if fixed else None,
        "unsupported_assertions": Counter(
            d["category"] for d in asserted if d["expected"] is None
        ),
        "details": details,
    }


def main() -> None:
    """默认只校验，评测时可分别指定不同提交的代码根目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--product-root", type=Path, default=source.ROOT)
    args = parser.parse_args()
    if Path(sys.executable).resolve() != source.PYTHON.resolve():
        raise SystemExit("请使用项目规定的 yolov8 解释器。")
    rows, cohort = verify()
    report: Row = {
        "fixture_sha256_lf": FROZEN,
        "source_sha256": source.SHA256,
        "papers": len(rows),
        "anchors": sum(len(row["anchors"]) for row in rows),
        "categories": Counter(row["category"] for row in rows),
    }
    if args.evaluate:
        root = args.product_root.resolve()
        if not (root / "papertrail/project_matrix_auto.py").is_file():
            parser.error("指定代码目录中没有字段抽取模块。")
        sys.path.insert(0, str(root))
        report.update(evaluate(rows, cohort))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
