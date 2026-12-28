"""冻结与探索集支持论文不重叠的 MDA-QA 验证题与原文。"""

from __future__ import annotations

import hashlib
import json
import random
import re
import site
import sys
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
site.addsitedir(str(ROOT / ".runtime/site-packages"))
sys.path[:0] = [str(ROOT / ".runtime/site-packages"), str(ROOT)]

from scripts.evaluate_qasper import save_json
from scripts.evaluate_supplement import BASE, MDA_SOURCE

OUT = ROOT / "outputs/evaluations/rag-followup-20261206/validation"
DATASET = ROOT / ".runtime/evaluation-sources/mdaqa/MDA-QA.json"
ARCHIVE = ROOT / ".runtime/evaluation-sources/spiqa/SPIQA_extracted.zip"


def freeze() -> dict[str, Any]:
    """按固定种子选 30 题，隔离探索集支持文献并核对原文哈希。"""
    original = json.loads((BASE / "frozen_sample.json").read_text("utf-8"))["mdaqa"]
    used_ids = {c["id"] for c in original}
    used_papers = {p.stem for p in MDA_SOURCE.glob("*.txt")}
    items = json.loads(DATASET.read_text("utf-8"))
    with zipfile.ZipFile(ARCHIVE) as archive:
        members: dict[str, tuple[int, str]] = {}
        for name in archive.namelist():
            match = re.search(r"/([^/]+?)(?:v(\d+))?\.txt$", name)
            if match:
                paper, version = match.group(1), int(match.group(2) or 0)
                if paper not in members or version > members[paper][0]:
                    members[paper] = (version, name)
        candidates = [c for c in items if c["id"] not in used_ids and 2 <= len(c["support"]) <= 3
                      and not set(c["support"]) & used_papers and set(c["support"]) <= members.keys()]
        candidates.sort(key=lambda c: c["id"])
        random.Random(20261206).shuffle(candidates)
        selected = []
        validation_papers: set[str] = set()
        for case in candidates:
            if not set(case["support"]) & validation_papers:
                selected.append(case)
                validation_papers.update(case["support"])
            if len(selected) == 30:
                break
        if len(selected) != 30:
            raise ValueError("无法构造论文隔离的验证集。")
        directory = OUT / "source-text"
        directory.mkdir(parents=True, exist_ok=True)
        texts = {}
        for paper in sorted(validation_papers):
            version, member = members[paper]
            raw = archive.read(member)
            path = directory / (paper + ".txt")
            if path.exists() and path.read_bytes() != raw:
                raise ValueError("已冻结的验证正文发生变化。")
            if not path.exists():
                path.write_bytes(raw)
            texts[paper] = {"zip_member": member, "version": version,
                            "sha256": hashlib.sha256(raw).hexdigest()}
    result = {"seed": 20261206, "selection": "random greedy disjoint support papers",
              "dataset_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest(),
              "archive_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
              "excluded_exploration_support_count": len(used_papers), "cases": selected,
              "source_texts": texts, "reference_audit": "not_started",
              "caveat": "support-ID isolation does not guarantee all semantic or version independence"}
    manifest = OUT / "frozen_validation.json"
    if manifest.exists() and json.loads(manifest.read_text("utf-8")) != result:
        raise ValueError("验证集冻结清单不一致。")
    if not manifest.exists():
        save_json(manifest, result)
    return result


if __name__ == "__main__":
    manifest = freeze()
    print(f"validation frozen: {len(manifest['cases'])} questions, {len(manifest['source_texts'])} papers")
