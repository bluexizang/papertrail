"""仅重放已冻结的本机试点回执。默认比对已发布的脱敏指标，不启动推理。"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import check_local_memory_qa as memory  # noqa: E402
from scripts import check_local_paper_qa as paper  # noqa: E402

Row = dict[str, Any]
REPORT = ROOT / "docs" / "工程质量" / "本机短答实测_20261227.json"
RUN = "1b0776a820e755a1db1df9ec6dfd8a8319d1769ad1bcfbf6031ad2af10db35f3"
MEMORY = "8a87d59ef9df5456bd1335f140450c18a1972dbd7296bba23f884f4367d27f03"
GRAMMAR = "2e17fbb3b7567715155d7c7262f5eff81447932e461cc05e60bd41a609e49150"
WEIGHTS = "40e613414bdb4bffeb7bdccd5d348e81ed08a3a96e17c9d0e0c866d04db7f01d"
PAPER_SCORER = "c1b2362b2797e397ed513d432babf2b3919fabcbc3297f31cbfff67a68de59fa"
RECEIPTS = {
    "paper": "44c4aba6ae0c8b8e51989de137ee32b80f83e8a5152fbda4b5a193fa42260a20",
    "memory": "345b16d7ef4cff9efeb397920a1edcaf9af605d8e6a4a4e531c2ce3be12abd92",
    "posthoc": "cbd1904dc3e0edb78983595802d21de9fdfb81082dd7f0b56c70259583554d90",
}
PAPER_FLAGS = (
    "em",
    "official",
    "joint",
    "grounded_joint",
    "unsupported",
    "format_error",
    "invalid_position",
    "abstained",
    "visible",
    "gold_retrieved",
)
MEMORY_FLAGS = (
    "has_fact",
    "sufficient",
    "valid",
    "answer_match",
    "source_match",
    "exact",
    "unknown",
    "old_answer",
    "old_mention",
)


def _sha(path: Path) -> str:
    """文本按 LF 计算，兼容不同系统的源码检出方式。"""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _receipts(folder: Path, arms: tuple[str, ...], n: int) -> str:
    """按组和文件名固定顺序检查完整性，额外回执不并入已发布样本。"""
    index = {}
    for arm in arms:
        files = sorted((folder / arm).glob("*.json"))
        if len(files) != n:
            raise ValueError(f"{arm} 应有 {n} 份回执，实际 {len(files)}")
        index[arm] = [paper._load(path)["checksum"] for path in files]
    return paper.digest(index)


def compact(rows: dict[str, Row], flags: tuple[str, ...]) -> Row:
    """仅保留预定指标和调用计量，防止原文或本机路径混入报告。

    Parameters
    ----------
    rows
        以安全题号为键，按冻结顺序给出的逐题评分。
    flags
        允许输出的布尔指标名称。
    """
    if not rows:
        raise ValueError("无回执")
    scores = {}
    for key, row in rows.items():
        if row.get("status") == "missing" or any(
            type(row[f]) is not bool for f in flags
        ):
            raise ValueError("缺测或评分不完整")
        scores[key] = {
            "flags": [f for f in flags if row[f]],
            **({"f1": round(row["f1"], 8)} if "f1" in row else {}),
            **{
                k: row[k]
                for k in ("input_tokens", "output_tokens", "elapsed_ms", "done_reason")
            },
        }
    times = [r["elapsed_ms"] for r in scores.values()]
    counts = {k: sum(r[k] for r in rows.values()) for k in flags}
    return {
        "n": len(rows),
        "counts": counts,
        "first_ms": times[0],
        "median_ms": round(statistics.median(times), 4),
        "total_ms": round(sum(times), 3),
        "tokens": {
            k: sum(r[k] for r in scores.values())
            for k in ("input_tokens", "output_tokens")
        },
        "done_reasons": dict(Counter(r["done_reason"] for r in scores.values())),
        "items": scores,
    }


def paired(left: dict[str, Row], right: dict[str, Row], field: str) -> Row:
    """逐题配对，保留得失方向，避免净变化掩盖相互抵消。"""
    if not left or left.keys() != right.keys():
        raise ValueError("两组题号不一致或为空")
    return {
        "gain": [q for q, row in left.items() if right[q][field] > row[field]],
        "loss": [q for q, row in left.items() if right[q][field] < row[field]],
        "ties": sum(right[q][field] == r[field] for q, r in left.items()),
    }


def _papers(root: Path) -> tuple[Row, Row]:
    """复核题序、逐组提示、模型与首份返回，调用冻结论文评分器。"""
    folder = root / paper.MANIFEST / "runs" / RUN
    manifest = paper._load(folder.parents[1] / "manifest.json")
    run = paper._load(folder / "identity.json")
    if (
        paper.digest(manifest) != paper.MANIFEST
        or run["manifest"] != paper.MANIFEST
        or paper.digest(run) != RUN
        or run["identity"]["manifest_sha256"] != WEIGHTS
        or _sha(Path(paper.__file__)) != PAPER_SCORER
        or _receipts(folder, paper.ARMS, 16) != RECEIPTS["paper"]
    ):
        raise ValueError("论文清单、评分器、模型或原始回执发生变化")
    cases = manifest["cases"][:16]
    for c in cases:
        for arm, data in c["arms"].items():
            prompt = paper.messages(c["title"], c["question"], data["texts"])
            if paper.digest(prompt) != data["prompt_sha256"]:
                raise ValueError(f"{arm} 提示指纹不匹配")
    raw = paper.summarize(folder, cases)
    by_arm = {}
    arms = {}
    for arm in paper.ARMS:
        if not raw["arms"][arm]["complete"]:
            raise ValueError("论文试点回执不完整")
        rows = {str(i): raw["rows"][c["qid"]][arm] for i, c in enumerate(cases, 1)}
        by_arm[arm] = rows
        arms[arm] = compact(rows, PAPER_FLAGS)
        arms[arm]["mean_f1"] = round(raw["arms"][arm]["mean_f1"], 8)
    return {
        "manifest": paper.MANIFEST,
        "run": RUN,
        "scorer_sha256": PAPER_SCORER,
        "sample": paper.overview(cases),
        "arms": arms,
        "papertrail_vs_bm25": {
            k: paired(by_arm["bm25"], by_arm["papertrail"], k)
            for k in ("visible", "em", "f1", "grounded_joint")
        },
    }, run["identity"]


def _memory(folder: Path, frozen: Row, identity: Row, *, posthoc: bool) -> Row:
    """两次实验共用冻结题面和评分器，事后诊断只许增加已知字段约束。"""
    model = memory._load(folder / "model.json")
    base = dict(model["identity"])
    if posthoc and memory._hash(base.pop("field_grammar", None)) != GRAMMAR:
        raise ValueError("诊断字段规则不符")
    group = "posthoc" if posthoc else "memory"
    if (
        model["manifest"] != MEMORY
        or base != identity
        or _receipts(folder, memory.ARMS, 12) != RECEIPTS[group]
    ):
        raise ValueError("记忆回执、运行身份或请求清单变化")
    raw = memory.summarize(folder, frozen)
    arms = {}
    for arm, items in raw["items"].items():
        group_scores = compact(items, MEMORY_FLAGS)
        group_scores["tasks"] = {}
        for task in memory.QUESTIONS:
            rows = [items[project + "-" + task] for project in ("A", "B")]
            totals = {
                k: sum(r[k] for r in rows) for k in ("valid", "exact", "old_answer")
            }
            if task in ("correction", "stale"):
                totals["old_answer_rate"] = (
                    totals["old_answer"] / 2 if totals["valid"] == 2 else None
                )
            group_scores["tasks"][task] = totals
        arms[arm] = group_scores
    return {
        "posthoc": posthoc,
        "manifest": MEMORY,
        "field_grammar_sha256": GRAMMAR if posthoc else None,
        "failed_attempts": raw["failed_attempts"],
        "graph_requests_in_shared_manifest": raw["graph_requests"],
        "arms": arms,
        "product_vs_none": paired(
            raw["items"]["none"], raw["items"]["product"], "exact"
        ),
    }


def decisions(papers: Row, original: Row) -> Row:
    """依预设门槛判定是否扩量，事后调整结果不参与原协议决策。"""
    scores = papers["arms"]
    oracle = scores["oracle"]["counts"]
    changes = papers["papertrail_vs_bm25"]["grounded_joint"]
    direct = original["arms"]["direct"]
    if (
        any(v["n"] != 16 for v in scores.values())
        or original["posthoc"]
        or any(v["n"] != 12 for v in original["arms"].values())
    ):
        raise ValueError("仅对完整原始试点判定门槛")
    ok = {
        "oracle_format": oracle["format_error"] <= 1,
        "oracle_grounded": oracle["grounded_joint"] >= 10,
        "papertrail_over_bare": scores["papertrail"]["counts"]["grounded_joint"]
        - scores["bare"]["counts"]["grounded_joint"]
        >= 3,
        "retrieval_disagreements": len(changes["gain"]) + len(changes["loss"]) >= 3,
    }
    memory_ok = {
        "direct_exact": direct["counts"]["exact"] >= 9,
        "direct_corrections": direct["tasks"]["correction"]["exact"] == 2,
        "product_over_none": original["arms"]["product"]["counts"]["exact"]
        - original["arms"]["none"]["counts"]["exact"]
        >= 3,
    }
    return {
        "paper_checks": ok,
        "expand_paper": all(ok.values()),
        "memory_checks": memory_ok,
        "expand_memory": all(memory_ok.values()),
    }


def replay(runtime: Path) -> Row:
    """从三份固定目录读取全部回执，返回可重现的脱敏结果。"""
    papers, identity = _papers(runtime / "local-paper-qa")
    source = runtime / "local-memory-qa-v1"
    frozen = memory._load(source / "requests.json")
    if (
        memory._hash(frozen) != MEMORY
        or _sha(Path(memory.__file__)) != frozen["fixed"]["script"]
        or _sha(memory.PROTOCOL) != frozen["fixed"]["protocol"]
    ):
        raise ValueError("记忆请求、评分器或协议不符")
    original = _memory(source, frozen, identity, posthoc=False)
    diagnostic = _memory(
        runtime / "local-memory-qa-format-v1", frozen, identity, posthoc=True
    )
    return {
        "model": identity,
        "receipt_sets_sha256": RECEIPTS,
        "memory_scorer_sha256": frozen["fixed"]["script"],
        "memory_protocol_sha256": frozen["fixed"]["protocol"],
        "paper": papers,
        "memory": original,
        "posthoc": diagnostic,
        "decision": decisions(papers, original),
    }


def main() -> None:
    """默认只比对已发布结果。首次创建须显式指定，拒绝覆盖已有报告。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true", help="仅首次创建脱敏报告")
    args = parser.parse_args()
    result = replay(ROOT / ".runtime")
    if args.create:
        with REPORT.open("x", encoding="utf-8", newline="\n") as output:
            json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")
    elif result != paper._load(REPORT):
        raise ValueError("重算结果与发布报告不符")
    print("136 份回执已核对。", result["decision"])


if __name__ == "__main__":
    main()
