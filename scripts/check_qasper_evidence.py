"""固定 QASPER dev 单篇 BM25 证据定位和人工扰动核对，不生成答案。"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
SOURCE = ROOT / ".runtime/evaluation-sources/qasper/dev.json"
SOURCE_HASH = "2ae7ee62a65b1c4225791c70de80c2aad4e8998cf1fd4f09a53103db4f21af93"
FIXTURE = ROOT / "scripts/fixtures/qasper_evidence_v1.json"
FIXTURE_HASH = "da00594458cd8ca9473dcfdeec287401fd7b3bbaece6dc311708b26a88219103"
NUMBER = re.compile(r"(?<![\w.,+-])(\d{1,6}(?:\.\d+)?)(?!\w|[.,]\d)(\s*%)?")
SPLIT = re.compile(r"\b(training|train|test|validation|dev) (set|split|data)\b", re.I)
BOUNDARY = re.compile(r"(?<=[.!?])\s+")
KINDS = ("number", "percent_unit", "partition")
Row = dict[str, Any]


def compact(text: str) -> str:
    """仅规范空白，保留大小写、数字与单位。"""
    return " ".join(text.split())


def digest(text: str) -> str:
    """保留不可直接还原原句的输入指纹。"""
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def paragraphs(paper: Row) -> dict[str, str]:
    """仅以摘要、正文段落和图表题构造索引，绝不传入问答。"""
    parts = {"abstract": paper["abstract"]}
    parts.update(
        {
            f"p{i}.{j}": t
            for i, s in enumerate(paper["full_text"])
            for j, t in enumerate(s["paragraphs"])
        }
    )
    parts.update(
        {
            f"c{i}": f["caption"]
            for i, f in enumerate(paper.get("figures_and_tables", []))
        }
    )
    return {k: compact(t) for k, t in parts.items() if t and t.strip()}


@dataclass(frozen=True)
class Probe:
    """只在进程内保留的原句和单点扰动，标签不传入检索。"""

    anchor: str
    sentence: str
    changed: str
    answer_index: int
    evidence_index: int
    sentence_index: int


def mutations(text: str, answer: str) -> dict[str, str]:
    """取短答复现的首个数值、百分比及相关原句中的首个划分词。"""
    values = {(m[1], bool(m[2])) for m in NUMBER.finditer(answer)}
    changes = {}
    for m in NUMBER.finditer(text):
        if (m[1], bool(m[2])) not in values:
            continue
        pos = m.end(1) - 1
        changes.setdefault(
            "number", text[:pos] + str((int(text[pos]) + 1) % 10) + text[pos + 1 :]
        )
        if m[2]:
            changes.setdefault(
                "percent_unit",
                text[: m.start(2)] + " percentage points" + text[m.end() :],
            )
    split = SPLIT.search(text)
    if split and (changes or answer.casefold() in text.casefold()):
        word = "training" if split[1].lower() == "test" else "test"
        changes["partition"] = text[: split.start(1)] + word + text[split.end(1) :]
    return changes


def targets(
    question: Row, texts: set[str]
) -> tuple[set[str], dict[str, Probe], Counter[str]]:
    """以可答标注证据并集计分，按原始顺序选择每类首个可定位句。"""
    gold = set()
    probes = {}
    counts: Counter[str] = Counter()
    for ai, item in enumerate(question["answers"]):
        ans = item["answer"]
        if ans["unanswerable"]:
            counts["unanswerable_annotations"] += 1
            continue
        counts["answerable_annotations"] += 1
        answer = compact(
            " ".join(ans["extractive_spans"]) or ans["free_form_answer"] or ""
        )
        if 0 < len(answer) <= 200:
            counts["short_answers"] += 1
        for ei, raw in enumerate(ans["evidence"]):
            text = compact(raw.removeprefix("FLOAT SELECTED: "))
            if not text:
                counts["empty_evidence"] += 1
                continue
            gold.add(text)
            if text not in texts or not 0 < len(answer) <= 200:
                continue
            for si, sentence in enumerate(BOUNDARY.split(text)):
                if not 8 <= len(sentence) <= 500:
                    continue
                for kind, changed in mutations(sentence, answer).items():
                    probes.setdefault(kind, Probe(text, sentence, changed, ai, ei, si))
    return gold, probes, counts


def manifest(data: dict[str, Row]) -> Row:
    """不导入产品代码，封存全部论文及问题 ID 和配对位置指纹。"""
    ids = {}
    cases = []
    stats: Counter[str] = Counter()
    for pid, paper in sorted(data.items()):
        texts = set(paragraphs(paper).values())
        ids[pid] = []
        for q in paper["qas"]:
            qid = q["question_id"]
            ids[pid].append(qid)
            gold, probes, counts = targets(q, texts)
            stats.update(counts)
            stats["questions"] += 1
            stats["gold"] += len(gold)
            stats["visible"] += len(gold & texts)
            stats["any_gold"] += bool(gold)
            stats["any_visible"] += bool(gold & texts)
            stats["no_answerable"] += not counts["answerable_annotations"]
            stats["mixed"] += bool(
                counts["answerable_annotations"] and counts["unanswerable_annotations"]
            )
            stats["any_short"] += bool(counts["short_answers"])
            stats["any_probe"] += bool(probes)
            for kind, probe in sorted(probes.items()):
                stats[kind] += 1
                cases.append(
                    [
                        pid,
                        qid,
                        kind,
                        probe.answer_index,
                        probe.evidence_index,
                        probe.sentence_index,
                        digest(probe.sentence),
                        digest(probe.changed),
                    ]
                )
    return {
        "source_sha256": SOURCE_HASH,
        "rules": {
            "version": 1,
            "k": 5,
            "short_max": 200,
            "sentence_range": [8, 500],
            "number": NUMBER.pattern,
            "split": SPLIT.pattern,
            "boundary": BOUNDARY.pattern,
            "mutations": [
                "increment_final_digit_mod_10",
                "percent_to_percentage_points",
                "test_to_training_else_test",
            ],
        },
        "papers": len(ids),
        "questions_by_paper": ids,
        "counts": dict(stats),
        "cases": cases,
    }


def retrieve(pid: str, parts: dict[str, str], questions: list[str]) -> list[list[str]]:
    """逐篇建内存 FTS5 库，只向排序传入原始问题、段落和单篇范围。"""
    from papertrail.indexing import SCHEMA, lexical_tokens, reciprocal_rank_fusion
    from papertrail.library_vectors import build_keyword_query

    rankings = []
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(SCHEMA)
        db.execute(
            "INSERT INTO papers VALUES (?,?,?,?,?)", (pid, "", "", "0", "qasper")
        )
        db.executemany(
            "INSERT INTO passages VALUES (?,?,?,?)",
            ((key, pid, i, text) for i, (key, text) in enumerate(parts.items())),
        )
        db.executemany(
            "INSERT INTO passages_fts VALUES (?,?)",
            ((key, " ".join(lexical_tokens(text))) for key, text in parts.items()),
        )
        for question in questions:
            tokens = list(dict.fromkeys(lexical_tokens(question)))[:40]
            query = build_keyword_query(tokens, [pid], 5)
            ids = [r[0] for r in db.execute(*query)] if query else []
            rankings.append(reciprocal_rank_fusion([ids], 5))
    return rankings


def check_pair(probe: Probe, found: set[str]) -> Row:
    """分别评估复制句和扰动句，只报告提示类别，不输出论文原文。"""
    from papertrail.statement_review import statement_warnings

    clean = statement_warnings(probe.sentence, [probe.sentence])
    changed = statement_warnings(probe.changed, [probe.sentence])
    return {
        "retrieved": probe.anchor in found,
        "control_warning": bool(clean),
        "mutation_warning": bool(changed),
        "distinct": bool(changed and not clean),
        "clause_count": len(SPLIT.findall(probe.sentence)),
    }


def evaluate(data: dict[str, Row]) -> Row:
    """运行冻结条件下的逐题诊断并保留失败编号。

    Parameters
    ----------
    data : dict
        官方开发集或同结构的临时合成集。

    Returns
    -------
    dict
        无原文、无答案的逐题回放与汇总，分别记录检索和人工扰动。
    """
    retrieval: Counter[str] = Counter()
    pairs = {kind: Counter() for kind in KINDS}
    details = []
    for pid, paper in sorted(data.items()):
        parts = paragraphs(paper)
        questions = paper["qas"]
        ranking = retrieve(pid, parts, [q["question"] for q in questions])
        texts = set(parts.values())
        for q, ids in zip(questions, ranking, strict=True):
            gold, probes, counts = targets(q, texts)
            found = {parts[k] for k in ids}
            visible = gold & texts
            hits = gold & found
            retrieval.update(
                {
                    "questions": 1,
                    "has_gold": bool(gold),
                    "has_visible": bool(visible),
                    "has_hit": bool(hits),
                    "all_gold_found": bool(gold and hits == gold),
                    "all_visible_found": bool(visible and visible <= found),
                    "gold": len(gold),
                    "visible": len(visible),
                    "hits": len(hits),
                    "no_answerable": not counts["answerable_annotations"],
                    "no_answerable_with_results": not counts["answerable_annotations"]
                    and bool(ids),
                    "answerable_no_evidence": bool(
                        counts["answerable_annotations"] and not gold
                    ),
                    "duplicate_paragraphs": len(parts) - len(texts)
                    if q is questions[0]
                    else 0,
                }
            )
            pair_rows = {}
            for kind, probe in probes.items():
                row = check_pair(probe, found)
                pairs[kind].update(
                    {
                        "n": 1,
                        "retrieved": row["retrieved"],
                        "control_warning": row["control_warning"],
                        "mutation_warning": row["mutation_warning"],
                        "distinct": row["distinct"],
                        "retrieved_distinct": row["retrieved"] and row["distinct"],
                        "multiple_conditions": row["clause_count"] > 1,
                    }
                )
                pair_rows[kind] = row
            details.append(
                {
                    "paper_id": pid,
                    "question_id": q["question_id"],
                    "ranking": ids,
                    "hits": [k for k in ids if parts[k] in gold],
                    "gold_count": len(gold),
                    "visible_count": len(visible),
                    "answerable": bool(counts["answerable_annotations"]),
                    "pairs": pair_rows,
                }
            )
    return {"retrieval": dict(retrieval), "pairs": pairs, "details": details}


def main() -> None:
    """强制校验本机数据、规则及题目指纹，输出本机脱敏结果。"""
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit(f"请使用 {PYTHON}")
    sys.path.insert(0, str(ROOT))
    raw = SOURCE.read_bytes()
    frozen = FIXTURE.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest() != SOURCE_HASH
        or hashlib.sha256(frozen).hexdigest() != FIXTURE_HASH
    ):
        raise SystemExit("数据或冻结清单哈希不符。")
    data = json.loads(raw)
    if manifest(data) != json.loads(frozen):
        raise SystemExit("筛选规则、题目位置或扰动指纹与冻结清单不同。")
    sources = [
        Path(__file__),
        *(
            ROOT / f"papertrail/{m}.py"
            for m in [
                "indexing",
                "library_vectors",
                "statement_review",
                "number_review",
                "claim_alignment",
            ]
        ),
    ]
    report = {
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "fixture": FIXTURE_HASH,
        "source": SOURCE_HASH,
        "sqlite": sqlite3.sqlite_version,
        "python": sys.version.split()[0],
        **evaluate(data),
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = ROOT / ".runtime" / f"qasper_evidence_{stamp}.json"
    with out.open("x", encoding="utf8") as fp:
        json.dump(report, fp, ensure_ascii=False, indent=2)
    print(out)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "details"}, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
