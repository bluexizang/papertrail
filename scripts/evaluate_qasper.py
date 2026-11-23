"""使用固定 QASPER 子集评估实际 Runtime，标准答案仅用于离线评分。"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import importlib.util
import io
import json
import random
import site
import statistics
import sys
import tarfile
import time
import urllib.request
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
site.addsitedir(str(ROOT / ".runtime/site-packages"))
sys.path[:0] = [str(ROOT), str(ROOT / ".runtime/site-packages")]

from papertrail.citations import compact_text  # noqa: E402
from papertrail.config import Settings  # noqa: E402
from papertrail.errors import error_summary  # noqa: E402
from papertrail.library import PaperLibrary  # noqa: E402
from papertrail.runtime import run_question  # noqa: E402

SOURCE = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz"
CACHE = ROOT / ".runtime/evaluation-sources/qasper"


def save_json(path: Path, value: Any) -> None:
    """写入评测结果，使用原子替换避免中断后留下半份文件。"""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def download(url: str) -> bytes:
    """只从公开数据或代码源下载，不带用户配置凭据。"""
    request = urllib.request.Request(
        url, headers={"User-Agent": "PaperTrail-evaluation/0.7"}
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        return response.read()


def prepare_sources() -> dict[str, Any]:
    """缓存官方开发集与指定提交的评分脚本，保存 SHA256 和许可。"""
    CACHE.mkdir(parents=True, exist_ok=True)
    if (CACHE / "sources.json").exists():
        sources = json.loads((CACHE / "sources.json").read_text("utf-8"))
        for name, digest in sources["sha256"].items():
            if hashlib.sha256((CACHE / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"QASPER 缓存哈希不一致：{name}")
        return sources
    archive_path = CACHE / "train-dev-v0.3.tgz"
    if not archive_path.exists():
        archive_path.write_bytes(download(SOURCE))
    archive = archive_path.read_bytes()
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as bundle:
        member = next(
            item
            for item in bundle.getmembers()
            if Path(item.name).name == "qasper-dev-v0.3.json"
        )
        stream = bundle.extractfile(member)
        assert stream is not None
        (CACHE / "dev.json").write_bytes(stream.read())
    commit = json.loads(
        download(
            "https://api.github.com/repos/allenai/qasper-led-baseline/commits/main"
        )
    )["sha"]
    base = f"https://raw.githubusercontent.com/allenai/qasper-led-baseline/{commit}"
    for local, remote in [
        ("evaluator.py", "scripts/evaluator.py"),
        ("LICENSE", "LICENSE"),
    ]:
        metadata = json.loads(
            download(
                f"https://api.github.com/repos/allenai/qasper-led-baseline/contents/{remote}?ref={commit}"
            )
        )
        (CACHE / local).write_bytes(base64.b64decode(metadata["content"]))
    sources = {
        "dataset": "QASPER v0.3 dev",
        "url": SOURCE,
        "archive_sha256": hashlib.sha256(archive).hexdigest(),
        "dataset_license": "CC BY 4.0",
        "evaluator_commit": commit,
        "evaluator_url": base + "/scripts/evaluator.py",
        "sha256": {
            name: hashlib.sha256((CACHE / name).read_bytes()).hexdigest()
            for name in ["dev.json", "evaluator.py", "LICENSE"]
        },
    }
    save_json(CACHE / "sources.json", sources)
    return sources


def select_cases(
    data: dict[str, Any], count: int = 50
) -> tuple[list[dict], list[dict]]:
    """按稳定顺序和种子抽样，排除图表依赖、矛盾标注与不可对齐证据。"""
    groups: dict[str, list[dict]] = {
        name: [] for name in ["extractive", "abstractive", "boolean", "none"]
    }
    excluded = []
    for paper_id, paper in sorted(data.items()):
        paragraphs = {
            compact_text(text)
            for section in paper["full_text"]
            for text in section["paragraphs"]
        }
        for qa in sorted(paper["qas"], key=lambda item: item["question_id"]):
            answers = [item["answer"] for item in qa["answers"]]
            flags = {answer["unanswerable"] for answer in answers}
            reason = ""
            if not answers or len(flags) != 1:
                reason = "empty_or_conflicting_answerability"
            elif True not in flags and any(
                not answer["evidence"]
                or any(
                    "FLOAT SELECTED" in text or compact_text(text) not in paragraphs
                    for text in answer["evidence"]
                )
                for answer in answers
            ):
                reason = "nontext_or_unmapped_evidence"
            if reason:
                excluded.append({"question_id": qa["question_id"], "reason": reason})
                continue
            first = answers[0]
            kind = (
                "none"
                if first["unanswerable"]
                else "extractive"
                if first["extractive_spans"]
                else "abstractive"
                if first["free_form_answer"]
                else "boolean"
            )
            groups[kind].append({"paper_id": paper_id, "qa": qa, "type": kind})
    if count != 50:
        raise ValueError(
            "本评测固定 50 题，以免运行时随意改变样本；试跑使用 --case-limit。"
        )
    rng = random.Random(42)
    selected = []
    for kind, amount in [
        ("extractive", 16),
        ("abstractive", 16),
        ("boolean", 8),
        ("none", 10),
    ]:
        selected.extend(rng.sample(groups[kind], amount))
    rng.shuffle(selected)
    return selected, excluded


def paper_text(paper: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """仅将论文正文写入资料，保留每个原段落的字符范围。"""
    lines = [paper["title"] or "", paper["abstract"] or ""]
    originals = []
    for section in paper["full_text"]:
        lines.append(section["section_name"] or "")
        for paragraph in section["paragraphs"]:
            if not paragraph or not compact_text(paragraph):
                continue
            marker = f"[P{len(originals):04d}]"
            lines.append(marker + " " + compact_text(paragraph))
            originals.append((marker, paragraph))
    document = "\n".join(lines)
    normalized = compact_text(document)
    mapping = []
    for marker, paragraph in originals:
        start = normalized.index(marker + " ") + len(marker) + 1
        mapping.append(
            {
                "text": paragraph,
                "start": start,
                "end": start + len(compact_text(paragraph)),
            }
        )
    return document, mapping


def evidence_from_quotes(
    document: str, mapping: list[dict], references: list[dict]
) -> list[str]:
    """只依据实际通过校验的引用位置映射段落，不读取标准证据。"""
    normalized = compact_text(document)
    evidence = []
    for reference in references:
        quote = compact_text(reference.get("quote", ""))
        if not quote:
            continue
        cursor = 0
        while (start := normalized.find(quote, cursor)) >= 0:
            end = start + len(quote)
            evidence.extend(
                item["text"]
                for item in mapping
                if item["start"] < end and item["end"] > start
            )
            cursor = end
    return list(dict.fromkeys(evidence))


def load_evaluator() -> Any:
    """加载已缓存并核对来源的官方轻量评分器。"""
    spec = importlib.util.spec_from_file_location(
        "qasper_official_evaluator", CACHE / "evaluator.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def evaluate(
    directory: Path, case_limit: int | None, case_timeout: float
) -> None:
    """先入库纯正文，再通过实际 MCP/Runtime 执行并逐题保存结果。"""
    sources = prepare_sources()
    data = json.loads((CACHE / "dev.json").read_text("utf-8"))
    selected, excluded = select_cases(data)
    if case_limit:
        selected = selected[:case_limit]
    directory.mkdir(parents=True, exist_ok=True)
    settings = replace(Settings.from_env(), data_dir=directory / "runtime-data")
    if not settings.deepseek_api_key or not settings.embedding_enabled:
        raise ValueError("真实评测需要已配置聊天和 Embedding。")
    manifest_path = directory / "manifest.json"
    manifest = {
        "sources": sources,
        "seed": 42,
        "question_ids": [item["qa"]["question_id"] for item in selected],
        "excluded": excluded,
        "model": settings.deepseek_model,
        "embedding_model": settings.embedding_model,
        "max_output_tokens": settings.max_output_tokens,
        "case_timeout_seconds": case_timeout,
        "protocol": "single-paper text-only; new session; gold never ingested",
        "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "runtime_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted((ROOT / "papertrail").glob("*.py"))
        },
    }
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text("utf-8"))
        if previous != manifest:
            raise ValueError("已有运行的样本或配置不一致，请使用新目录。")
    save_json(manifest_path, manifest)
    sources_dir = directory / "paper-texts"
    sources_dir.mkdir(exist_ok=True)
    # 先核对全部文本结构，再调用任何收费 Embedding 接口。
    documents = {
        original_id: paper_text(data[original_id])
        for original_id in dict.fromkeys(item["paper_id"] for item in selected)
    }
    papers = {}
    library = PaperLibrary(settings)
    try:
        for original_id, (document, mapping) in documents.items():
            path = sources_dir / (original_id + ".txt")
            path.write_text(document, encoding="utf-8")
            result = await asyncio.to_thread(
                library.ingest, path, False, data[original_id]["title"]
            )
            papers[original_id] = (result["paper_id"], document, mapping)
            print(f"indexed {original_id}: {result['status']}", flush=True)
    finally:
        library.close()
    evaluator = load_evaluator()
    gold_data = {}
    for case in selected:
        paper = case["paper_id"]
        gold_data.setdefault(paper, {"qas": []})["qas"].append(case["qa"])
    gold = evaluator.get_answers_and_evidence(gold_data, False)
    records = []
    for index, case in enumerate(selected, 1):
        qa = case["qa"]
        path = directory / (qa["question_id"] + ".json")
        if path.exists():
            records.append(json.loads(path.read_text("utf-8")))
            continue
        paper_id, document, mapping = papers[case["paper_id"]]
        run_prefix = hashlib.sha256(str(directory).encode()).hexdigest()[:12]
        thread = "qasper-" + run_prefix + "-" + qa["question_id"][:12]
        prompt = (
            "Answer the following question using only the selected paper. "
            "Read evidence with your tools. Finish with respond: put only the "
            "concise English answer in message, and put supporting facts with "
            "exact source quotes in facts. Use Yes or No for a yes/no question. "
            "If the paper does not answer the question, set message exactly to "
            "Unanswerable and facts to []. "
            "Do not ask the user for more information.\nQuestion: " + qa["question"]
        )
        row: dict[str, Any] = {
            "question_id": qa["question_id"],
            "type": case["type"],
            "question": qa["question"],
            "thread_id": thread,
        }
        started = time.perf_counter()
        try:
            output = await asyncio.wait_for(
                run_question(settings, prompt, thread_id=thread, paper_ids=[paper_id]),
                timeout=case_timeout,
            )
            result = output["result"]
            if result.get("kind") != "answer" or not result.get("message", "").strip():
                raise ValueError(f"未获得完成的核心答案：{result.get('kind')}")
            row.update(
                status="completed",
                predicted_answer=result["message"].strip(),
                predicted_evidence=evidence_from_quotes(
                    document, mapping, result.get("references", [])
                ),
                trace=output["trace"],
                token_usage=output["token_usage"],
                budget=output["budget"],
                references=result.get("references", []),
            )
        except Exception as error:
            row.update(
                status="failed",
                error=error_summary(
                    error, (settings.deepseek_api_key, settings.embedding_api_key)
                ),
                trace=str(ROOT / "outputs" / thread / "trace.json"),
            )
        row["duration_seconds"] = time.perf_counter() - started
        predicted = (
            {
                qa["question_id"]: {
                    "answer": row["predicted_answer"],
                    "evidence": row["predicted_evidence"],
                }
            }
            if row["status"] == "completed"
            else {}
        )
        row["scores"] = evaluator.evaluate(
            {qa["question_id"]: gold[qa["question_id"]]}, predicted
        )
        save_json(path, row)
        records.append(row)
        print(
            f"{index}/{len(selected)} {qa['question_id']} {row['status']} "
            f"AnswerF1={row['scores']['Answer F1']:.3f} "
            f"EvidenceF1={row['scores']['Evidence F1']:.3f} "
            f"{row['duration_seconds']:.1f}s",
            flush=True,
        )
        write_report(directory, records, gold, evaluator)
    write_report(directory, records, gold, evaluator)


def write_report(
    directory: Path, records: list[dict], gold: dict, evaluator: Any
) -> None:
    """按完整计划题数计分，缺失预测记零，成本缺失显式标注。"""
    predicted = {
        row["question_id"]: {
            "answer": row["predicted_answer"],
            "evidence": row["predicted_evidence"],
        }
        for row in records
        if row["status"] == "completed"
    }
    scores = evaluator.evaluate(gold, predicted)
    tokens = [
        row["token_usage"]["total_tokens"]
        for row in records
        if row.get("token_usage", {}).get("total_tokens") is not None
    ]
    negatives = [row for row in records if row["type"] == "none"]
    summary = {
        "scores": scores,
        "planned": len(gold),
        "finished": len(records),
        "failed": sum(row["status"] != "completed" for row in records),
        "unanswerable_exact": sum(
            row.get("predicted_answer") == "Unanswerable" for row in negatives
        ),
        "unanswerable_count": len(negatives),
        "reported_tokens": sum(tokens),
        "tokens_missing_count": len(records) - len(tokens),
        "median_tokens_when_reported": statistics.median(tokens) if tokens else None,
        "median_seconds": statistics.median(row["duration_seconds"] for row in records),
        "records": records,
    }
    save_json(directory / "report.json", summary)
    lines = [
        "# QASPER 固定文本子集实测",
        "",
        f"已执行 {len(records)}/{len(gold)}，失败 {summary['failed']}。"
        "未完成与失败题记零。",
        "",
        f"Answer F1：{scores['Answer F1']:.4f}；"
        f"Evidence F1：{scores['Evidence F1']:.4f}。",
        "",
        f"无答案题严格匹配：{summary['unanswerable_exact']}/{len(negatives)}。",
        "",
        f"已报告 Token：{sum(tokens):,}；"
        f"缺少用量记录：{summary['tokens_missing_count']}。",
        "",
        "| 题号 | 状态 | Answer F1 | Evidence F1 | 秒 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    lines += [
        f"| {row['question_id']} | {row['status']} | "
        f"{row['scores']['Answer F1']:.3f} | "
        f"{row['scores']['Evidence F1']:.3f} | {row['duration_seconds']:.1f} |"
        for row in records
    ]
    lines += [
        "",
        "子集、文字输入与提示经过适配，不能与官方完整榜单直接比较。"
        "Answer F1 是词语重合；Evidence F1 不证明语义蕴含。"
        "trace 含公开论文片段与服务返回的推理。",
    ]
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """指定解释器下准备数据或执行固定子集，可续跑未执行题。"""
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise RuntimeError(f"必须使用指定解释器：{PYTHON}")
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--case-limit", type=int)
    parser.add_argument("--case-timeout", type=float, default=600)
    args = parser.parse_args()
    if args.case_limit is not None and not 1 <= args.case_limit <= 50:
        parser.error("--case-limit 需为 1–50。")
    if args.case_timeout <= 0:
        parser.error("--case-timeout 需为正数。")
    if args.prepare_only:
        print(json.dumps(prepare_sources(), indent=2))
        return
    directory = args.run_dir or ROOT / "outputs/evaluations/qasper" / uuid.uuid4().hex
    asyncio.run(evaluate(directory.resolve(), args.case_limit, args.case_timeout))


if __name__ == "__main__":
    main()
