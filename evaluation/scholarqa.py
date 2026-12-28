"""固定 ScholarQA-CS 专家标注，将公开问题与评分标签分开保存。"""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

from papertrail.config import ROOT
from scripts.evaluate_qasper import download, save_json

COMMIT = "95e6fc52b0a8a0ce0a74956029991e3bb00c38b9"
BASE_URL = f"https://raw.githubusercontent.com/AkariAsai/ScholarQABench/{COMMIT}"
SOURCE_PATH = "data/scholarqa_cs/test_configs_snippets.json"
SOURCE_SHA256 = "61cd2d82c0a4bf2a4a474a033c61311f927ecb7a0bfe31fcf4570f3333dce830"
DEFAULT_SCHOLAR_DATASET = ROOT / "outputs/evaluations/scholarqa-cs/dataset"
SCHEMA_VERSION = "papertrail-scholarqa-cs-v1"


def digest(data: bytes) -> str:
    """计算冻结数据内容指纹。"""
    return hashlib.sha256(data).hexdigest()


def adapt_annotations(
    annotations: list[dict[str, Any]], seed: int = 42
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按相同问题合并标注，保留全部专家版本而只运行一次问题。

    Parameters
    ----------
    annotations : list[dict[str, Any]]
        官方 test_configs_snippets.json 内容。
    seed : int
        本地开发与保留集划分的固定种子，不冒充官方划分。

    Returns
    -------
    tuple[list[dict[str, Any]], list[dict[str, Any]]]
        无金标的执行任务，以及仅供评分器读取的专家标注。
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    identifiers: set[str] = set()
    for annotation in annotations:
        question = annotation["initial_prompt"].strip()
        identifier = annotation["case_id"]
        if not question or identifier in identifiers:
            raise ValueError("问题为空或专家标注 ID 重复。")
        identifiers.add(identifier)
        properties = annotation["metric_config"]["config"]["other_properties"]
        names = [item["name"] for item in properties]
        if not properties or len(set(names)) != len(names):
            raise ValueError("专家评分条目缺失或重复。")
        for item in properties:
            weight = item["weight"]
            if (
                isinstance(weight, bool)
                or not isinstance(weight, (float, int))
                or not math.isfinite(weight)
                or weight < 0
                or not item["criterion"].strip()
            ):
                raise ValueError("专家评分条目或权重不合法。")
        if sum(item["weight"] for item in properties) <= 0:
            raise ValueError("专家内容评分总权重必须为正。")
        grouped.setdefault(question, []).append(annotation)
    questions = sorted(grouped)
    random.Random(seed).shuffle(questions)
    development = set(questions[: max(1, round(len(questions) * 0.3))])
    tasks, labels = [], []
    for question in sorted(grouped):
        versions = grouped[question]
        identifier = "scholarqa-cs-" + digest(question.encode())[:20]
        tasks.append(
            {
                "id": identifier,
                "question": question,
                "task_type": "literature_synthesis",
                "split": "dev" if question in development else "test",
            }
        )
        labels.append({"id": identifier, "annotations": versions})
    return tasks, labels


def prepare_scholar_dataset(directory: Path, seed: int = 42) -> dict[str, Any]:
    """下载固定提交，保存来源、许可与哈希；已有基准只核对不覆盖。"""
    directory = directory.resolve()
    if not directory.is_relative_to(ROOT / "outputs"):
        raise ValueError("ScholarQA 数据必须位于 outputs，以隔离用户数据。")
    if (directory / "manifest.json").exists():
        _, _, manifest = load_scholar_dataset(directory)
        if manifest["seed"] != seed:
            raise ValueError("冻结划分种子不同，请使用新目录。")
        return manifest
    cache = ROOT / ".runtime/evaluation-sources/scholarqa-cs" / COMMIT
    cache.mkdir(parents=True, exist_ok=True)
    sources = {}
    for name, remote in (("annotations.json", SOURCE_PATH), ("README.md", "README.md")):
        path = cache / name
        if not path.exists():
            path.write_bytes(download(BASE_URL + "/" + remote))
        sources[name] = {
            "url": BASE_URL + "/" + remote,
            "sha256": digest(path.read_bytes()),
        }
        if name == "annotations.json" and sources[name]["sha256"] != SOURCE_SHA256:
            raise ValueError("官方固定提交的专家标注指纹不匹配。")
    integrity = cache / "integrity.json"
    if integrity.exists() and json.loads(integrity.read_text("utf-8")) != sources:
        raise ValueError("ScholarQA 来源缓存指纹不同。")
    save_json(integrity, sources)
    tasks, labels = adapt_annotations(
        json.loads((cache / "annotations.json").read_text("utf-8")), seed
    )
    if len(tasks) != 100 or sum(len(x["annotations"]) for x in labels) != 110:
        raise ValueError("固定官方提交应包含 100 个问题与 110 份标注。")
    directory.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, rows in (("tasks.jsonl", tasks), ("labels.jsonl", labels)):
        content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        path = directory / name
        if path.exists() and path.read_bytes() != content.encode():
            raise ValueError("存在不同的未完成数据，请使用新目录。")
        path.write_bytes(content.encode())
        hashes[name] = digest(path.read_bytes())
    manifest = {
        "version": SCHEMA_VERSION,
        "source_commit": COMMIT,
        "sources": sources,
        "dataset_license": "ODC-BY 1.0; constituent sources retain their licenses",
        "seed": seed,
        "question_count": len(tasks),
        "annotation_count": sum(len(x["annotations"]) for x in labels),
        "splits": {s: sum(t["split"] == s for t in tasks) for s in ("dev", "test")},
        "split_origin": "local question split; not an official benchmark split",
        "sha256": hashes,
        "corpus": "supplied independently or retrieved by agent; not gold-selected",
        "human_review": "pending; upstream expert rubrics are retained",
    }
    save_json(directory / "manifest.json", manifest)
    return manifest


def load_scholar_dataset(
    directory: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """校验冻结任务、标注与一对一关联，拒绝把金标字段混入任务。"""
    manifest = json.loads((directory / "manifest.json").read_text("utf-8"))
    if manifest["version"] != SCHEMA_VERSION:
        raise ValueError("不是受支持的 ScholarQA-CS 基准。")
    files = {}
    for name in ("tasks.jsonl", "labels.jsonl"):
        data = (directory / name).read_bytes()
        if digest(data) != manifest["sha256"][name]:
            raise ValueError("冻结数据哈希不一致：" + name)
        files[name] = [json.loads(line) for line in data.decode().splitlines()]
    tasks = files["tasks.jsonl"]
    if any(set(t) != {"id", "question", "task_type", "split"} for t in tasks):
        raise ValueError("执行任务含非公开任务字段。")
    ids = [t["id"] for t in tasks]
    labels = {row["id"]: row for row in files["labels.jsonl"]}
    if len(ids) != len(set(ids)) or len(labels) != len(files["labels.jsonl"]):
        raise ValueError("任务或标注 ID 重复。")
    if set(ids) != set(labels) or len(ids) != manifest["question_count"]:
        raise ValueError("任务与标注集合不一致。")
    return tasks, labels, manifest


def research_prompt(
    task: dict[str, Any], source_mode: str, allow_web_search: bool = False
) -> str:
    """仅从公开问题构造执行输入，不读取专家标注或专家引用列表。"""
    scope = (
        "Search the supplied local corpus. External retrieval is disabled."
        if source_mode == "local"
        else "Search scientific literature with search_papers (arxiv/crossref). "
        "Read abstracts or download and read full papers as needed."
    )
    if allow_web_search:
        scope += (
            " General web research is also enabled: use search_web, open_webpage "
            "and find_in_webpage when useful. Prefer original papers, author or "
            "publisher pages and primary research sources. Search snippets are "
            "not full-text evidence."
        )
    return (
        "Write a substantive research synthesis in English answering the question. "
        + scope
        + " Compare multiple relevant works when the question calls for it. "
        "Use respond to submit the complete answer: put verifiable conclusions "
        "in facts with actual chunk_ids and exact quotes, and deductions in analyses "
        "with basis IDs. Use message for framing and limitations; do not hide "
        "uncited factual conclusions in message. Match confidence to the available "
        "evidence; an abstract does not prove full-text details. If retrieval fails "
        "or evidence is incomplete, explain that limitation rather than inventing "
        "sources. Do not ask the benchmark user follow-up questions. Never search "
        "benchmark questions, rubrics, reference answers or answer repositories.\n\n"
        "Research question: " + task["question"]
    )
