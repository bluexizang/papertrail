"""从固定 QASPER 源构建隔离评测数据，标签不写入运行资料。"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from evaluation.metrics import normalized
from papertrail.config import ROOT
from scripts.evaluate_qasper import CACHE, paper_text, prepare_sources, save_json


def build_dataset(directory: Path, count: int = 120, seed: int = 42) -> dict[str, Any]:
    """生成有来源核对的任务、纯正文与按论文隔离的开发/测试划分。

    Notes
    -----
    原始标注来自 QASPER 专家，不把机器锚点核对写成人工复核。
    图表依赖、冲突与无法对齐的样本保存在排除清单中。
    """
    if count < 1:
        raise ValueError("样本数量必须为正整数。")
    sources = prepare_sources()
    data = json.loads((CACHE / "dev.json").read_text("utf-8"))
    candidates, excluded = [], []
    for paper_id, paper in sorted(data.items()):
        paragraphs = {
            normalized(p): (section.get("section_name"), i)
            for section in paper["full_text"]
            for i, p in enumerate(section["paragraphs"])
            if normalized(p)
        }
        for qa in sorted(paper["qas"], key=lambda x: x["question_id"]):
            answers = [item["answer"] for item in qa["answers"]]
            if not answers or len({x["unanswerable"] for x in answers}) != 1:
                excluded.append(
                    {"id": qa["question_id"], "reason": "conflicting_labels"}
                )
                continue
            evidence = list(
                dict.fromkeys(normalized(text) for text in answers[0]["evidence"])
            )
            answerable = not answers[0]["unanswerable"]
            if answerable and (
                not evidence or any(x not in paragraphs for x in evidence)
            ):
                excluded.append(
                    {"id": qa["question_id"], "reason": "unmapped_or_figure"}
                )
                continue
            answer = answers[0]
            kind = (
                "unanswerable"
                if not answerable
                else "extractive"
                if answer["extractive_spans"]
                else "abstractive"
                if answer["free_form_answer"]
                else "boolean"
            )
            candidates.append(
                {
                    "id": qa["question_id"],
                    "question": qa["question"],
                    "task_type": kind,
                    "difficulty": "unrated",
                    "paper_ids": [paper_id],
                    "answerable": answerable,
                    "gold_answer": (
                        "Unanswerable"
                        if not answerable
                        else ", ".join(answer["extractive_spans"])
                        or answer["free_form_answer"]
                        or ("Yes" if answer["yes_no"] else "No")
                    ),
                    "gold_claims": [],
                    "gold_evidence": [
                        {
                            "paper_id": paper_id,
                            "page": None,
                            "section": paragraphs[t][0],
                            "paragraph_in_section": paragraphs[t][1],
                            "text": t,
                            "text_sha256": hashlib.sha256(t.encode()).hexdigest(),
                        }
                        for t in evidence
                        if t in paragraphs
                    ]
                    if answerable
                    else [],
                    "verification": {
                        "source": "QASPER v0.3 expert annotations",
                        "anchor_check": "exact_whitespace_normalized",
                        "human_review": "pending",
                        "semantic_claim_review": "pending",
                    },
                }
            )
    rng = random.Random(seed)
    # 固定题型配额；同论文永远位于相同 split，避免正文泄漏。
    selected = []
    for kind, fraction in (
        ("extractive", 0.32),
        ("abstractive", 0.32),
        ("boolean", 0.16),
        ("unanswerable", 0.20),
    ):
        pool = [c for c in candidates if c["task_type"] == kind]
        rng.shuffle(pool)
        amount = (
            count - len(selected) if kind == "unanswerable" else round(count * fraction)
        )
        selected.extend(pool[:amount])
    selected = selected[:count]
    if len(selected) != count:
        raise ValueError("当前来源不能满足指定样本配额。")
    directory.mkdir(parents=True, exist_ok=True)
    corpus = directory / "corpus"
    corpus.mkdir(exist_ok=True)
    papers = sorted({p for c in selected for p in c["paper_ids"]})
    shuffled = list(papers)
    rng.shuffle(shuffled)
    development = set(shuffled[: max(1, round(len(shuffled) * 0.3))])
    hashes = {}
    for p in papers:
        document, _ = paper_text(data[p])
        path = corpus / (p + ".txt")
        path.write_text(document, encoding="utf-8")
        hashes[p] = hashlib.sha256(path.read_bytes()).hexdigest()
    for c in selected:
        c["split"] = "dev" if c["paper_ids"][0] in development else "test"
    labels = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in selected)
    manifest = {
        "version": "papertrail-qasper-anchors-v1",
        "seed": seed,
        "count": len(selected),
        "paper_count": len(papers),
        "sources": sources,
        "labels_sha256": hashlib.sha256(labels.encode()).hexdigest(),
        "corpus_sha256": hashes,
        "excluded": excluded,
        "scope": "single-paper text; no tables/figures/cross-paper human labels",
        "human_review": "pending; machine anchor verification is not semantic review",
    }
    if (directory / "manifest.json").exists():
        if json.loads((directory / "manifest.json").read_text("utf-8")) != manifest:
            raise ValueError("冻结数据集不同，请使用新数据目录。")
    (directory / "labels.jsonl").write_text(labels, encoding="utf-8", newline="\n")
    save_json(directory / "manifest.json", manifest)
    return manifest


def load_dataset(directory: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """核对标签与全部原文哈希，拒绝悄悄变动的冻结数据。"""
    manifest = json.loads((directory / "manifest.json").read_text("utf-8"))
    labels = (directory / "labels.jsonl").read_bytes()
    if hashlib.sha256(labels).hexdigest() != manifest["labels_sha256"]:
        raise ValueError("冻结标签哈希不一致。")
    for p, digest in manifest["corpus_sha256"].items():
        if (
            hashlib.sha256(
                (directory / "corpus" / (p + ".txt")).read_bytes()
            ).hexdigest()
            != digest
        ):
            raise ValueError("冻结原文哈希不一致：" + p)
    return [json.loads(line) for line in labels.decode().splitlines()], manifest


DEFAULT_DATASET = ROOT / "outputs/evaluations/engineering/benchmark-v1"
