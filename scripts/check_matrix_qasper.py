"""固定 QASPER dev 的单篇字段对照。只观察值与定位，不评价问答语义。"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
SOURCE = ROOT / ".runtime/evaluation-sources/qasper/dev.json"
SHA256 = "2ae7ee62a65b1c4225791c70de80c2aad4e8998cf1fd4f09a53103db4f21af93"
SCREEN = re.compile(r"\b(accurac(?:y|ies)|epochs?|iterations?|training steps?)\b", re.I)
DIRECT = re.compile(r"^(?:what\b.*\baccurac(?:y|ies)|how many epochs?\b)", re.I)
MENTION = re.compile(r"\b[0-9]+\s+epochs?\b", re.I)
PERCENT = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*%")
FIELDS = ("训练轮数", "accuracy")
# 在调用产品前按论文编号排序，逐段判读首个匹配，非 QASPER 人工标注。
REVIEW = {
    "1605.03481": ("approximate_convergence", None),
    "1611.01576": ("schedule_total", 72),
    "1701.02962": ("training", 40),
    "1703.07090": ("ce_stage", 4),
    "1703.07476": ("upper_bound", None),
    "1709.07814": ("end_to_end_stage", 40),
    "1710.03348": ("training", 20),
    "1803.05223": ("training", 150),
    "1804.05918": ("convergence_range", None),
    "1804.07789": ("early_stopping_limit", None),
}
Row = dict[str, Any]


def passages(pid: str, paper: Row) -> list[Row]:
    """按摘要、正文、图表标题生成可回查片段，排除问答和标注。"""
    parts = [("abstract", paper["abstract"])]
    parts.extend(
        (f"full_text/{i}/paragraphs/{j}", text)
        for i, section in enumerate(paper["full_text"])
        for j, text in enumerate(section["paragraphs"])
    )
    parts.extend(
        (f"figures_and_tables/{i}/caption", item["caption"])
        for i, item in enumerate(paper.get("figures_and_tables", []))
    )
    return [
        {
            "paper_id": pid,
            "chunk_id": f"{pid}/{key}",
            "text": text,
            "title": paper["title"],
        }
        for key, text in parts
        if text
    ]


def anchored(hit: Row, part: Row) -> bool:
    """同时检查论文、段落、字符范围及逐字回读。"""
    start, end = hit["start"], hit["end"]
    return (
        hit["paper_id"] == part["paper_id"]
        and hit["chunk_id"] == part["chunk_id"]
        and 0 <= start < end <= len(part["text"])
        and part["text"][start:end] == hit["quote"]
    )


def check_answer(answer: Row, parts: list[Row], cell: Row, field: str) -> Row:
    """逐标注核对字段值及同段原文证据，保留表格和无答案等失败。"""
    if answer["unanswerable"]:
        return {"reason": "unanswerable"}
    text = " ".join([*answer["extractive_spans"], answer["free_form_answer"] or ""])
    if field == "accuracy" and re.search(r"\bF1\b", text, re.I):
        return {"reason": "different_metric_f1"}
    pattern = PERCENT if field == "accuracy" else re.compile(r"\b(\d+)\b")
    values = pattern.findall(text)
    gold = {e.removeprefix("FLOAT SELECTED: ").strip() for e in answer["evidence"]}
    locations = [p for p in parts if p["text"].strip() in gold]
    checks = []
    for value in values:
        visible = [p for p in locations if value in pattern.findall(p["text"])]
        match = cell["status"] == "found" and value in pattern.findall(cell["value"])
        supported = match and any(
            anchored(hit, p)
            and value in pattern.findall(hit["quote"])
            and value in pattern.findall(hit["value"])
            for p in visible
            for hit in cell["evidence"]
        )
        checks.append(
            {
                "value": value,
                "visible": bool(visible),
                "match": match,
                "anchored_match": supported,
            }
        )
    return {
        "reason": "numeric" if values else "no_numeric_answer",
        "locations": [p["chunk_id"] for p in locations],
        "evidence_count": len(answer["evidence"]),
        "values": checks,
    }


def review_example(part: Row, mention: re.Match[str], cell: Row) -> Row:
    """检查首个原句的数值和字符范围，边界例不计入明确值分母。"""
    pid = part["paper_id"]
    category, expected = REVIEW[pid]
    hits = [
        h
        for h in cell["evidence"]
        if anchored(h, part)
        and h["start"] <= mention.start()
        and mention.end() <= h["end"]
    ]
    return {
        "paper_id": pid,
        "chunk_id": part["chunk_id"],
        "span": list(mention.span()),
        "category": category,
        "expected": expected,
        "status": cell["status"],
        "value": cell["value"],
        "overlapping_candidates": [h["value"] for h in hits],
        "anchored_match": None
        if expected is None
        else (
            cell["status"] == "found"
            and any(
                h["value"] == cell["value"]
                and re.findall(r"\d+", h["value"]) == [str(expected)]
                for h in hits
            )
        ),
    }


def evaluate(data: dict[str, Row]) -> Row:
    """生成逐问对照、全库状态分布与独立原句抽查。

    Parameters
    ----------
    data : dict
        以论文编号为键的 QASPER 数据。

    Returns
    -------
    dict
        不含论文正文的本机诊断报告，未标注论文不判定正误。
    """
    from papertrail.project_matrix_auto import extract_fields

    screened, examples, observed = [], [], []
    mentions = 0
    for pid, paper in sorted(data.items()):
        parts = passages(pid, paper)
        cells = extract_fields(parts, list(FIELDS))
        observed.append({"paper_id": pid, **{f: cells[f]["status"] for f in FIELDS}})
        for part in parts:
            if "/figures_and_tables/" in part["chunk_id"]:
                continue
            mention = MENTION.search(part["text"])
            if mention:
                mentions += 1
                if mentions <= len(REVIEW) and pid in REVIEW:
                    examples.append(review_example(part, mention, cells[FIELDS[0]]))
                break
        for q in paper["qas"]:
            question = q["question"].strip()
            if not SCREEN.search(question):
                continue
            field = (
                "accuracy"
                if re.search(r"\baccurac(?:y|ies)\b", question, re.I)
                else FIELDS[0]
            )
            direct = bool(DIRECT.search(question))
            cell = cells[field]
            screened.append(
                {
                    "paper_id": pid,
                    "question_id": q["question_id"],
                    "field": field,
                    "direct": direct,
                    "status": cell["status"],
                    "value": cell["value"],
                    "answers": [
                        check_answer(a["answer"], parts, cell, field)
                        for a in q["answers"]
                    ]
                    if direct
                    else [],
                }
            )
    answers = [a for q in screened for a in q["answers"]]
    values = [v for a in answers for v in a.get("values", [])]
    return {
        "papers": len(data),
        "questions": sum(len(p["qas"]) for p in data.values()),
        "screen": SCREEN.pattern,
        "direct": DIRECT.pattern,
        "screened": screened,
        "direct_questions": {
            f: sum(q["direct"] and q["field"] == f for q in screened) for f in FIELDS
        },
        "answer_counts": Counter(a["reason"] for a in answers),
        "unanswerable": sum(a["reason"] == "unanswerable" for a in answers),
        "value_matches": sum(v["match"] for v in values),
        "numeric_values": len(values),
        "visible_values": sum(v["visible"] for v in values),
        "anchored_matches": sum(v["anchored_match"] for v in values),
        "probe_only": {f: Counter(p[f] for p in observed) for f in FIELDS},
        "probe_details": observed,
        "epoch_pattern": MENTION.pattern,
        "mention_papers": mentions,
        "codex_review": examples,
        "explicit": sum(e["expected"] is not None for e in examples),
        "explicit_matches": sum(e["anchored_match"] is True for e in examples),
    }


def main() -> None:
    """校验环境和数据指纹，将报告写到本机运行目录。"""
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit(f"请使用 {PYTHON}")
    sys.path.insert(0, str(ROOT))
    raw = SOURCE.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SHA256:
        raise SystemExit("QASPER 数据指纹变化，请重新审查取样与判读。")
    report = {"sha256": digest, **evaluate(json.loads(raw))}
    if [e["paper_id"] for e in report["codex_review"]] != list(REVIEW):
        raise ValueError("抽查样本与预定义顺序不符。")
    path = ROOT / ".runtime/matrix_qasper.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "probe_details"},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
