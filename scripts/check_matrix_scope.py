"""用两篇临时合成论文区分矩阵自动取证与按栏目手动收录。"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
FIELDS = ("训练轮数", "目标标签")
PAPERS = {
    "甲": "训练轮数为 120 epochs。\n目标标签使用 6 个样本。",
    "乙": "训练轮数为 75 epochs。\n优化器采用 Adam。",
}
# 判据只参与核对，查找时不给方法、具体数值或缺失位置。
EXPECTED = {
    "甲": ("120 epochs", "6 个样本"),
    "乙": ("75 epochs", None),
}
THREAD = "matrix-diagnostic"


def _observe(
    output: str, papers: dict[str, str], passages: list[dict[str, Any]]
) -> dict[str, Any]:
    """逐格核对真实 Markdown 返回值及原始片段编号，缺整行不能算留空。"""
    lines = output.splitlines()
    rows = [
        [part.strip() for part in line.strip("|").split("|")]
        for line in lines
        if line.startswith("|")
    ]
    cells = []
    for name, pid in papers.items():
        row = next((r for r in rows if r and pid in r[0]), [])
        for field, expected in zip(FIELDS, EXPECTED[name], strict=True):
            pos = rows[0].index(field) if rows and field in rows[0] else -1
            observed = row[pos] if 0 < pos < len(row) else None
            markers = re.findall(r"〔\d+〕", observed or "")
            anchored = any(
                line.startswith(marker)
                and item["chunk_id"] in line
                and item["paper_id"] == pid
                and expected is not None
                and expected in item["text"]
                for marker in markers
                for line in lines
                for item in passages
            )
            matches = (
                observed == "—"
                if expected is None
                else expected in (observed or "") and anchored
            )
            cells.append(
                {
                    "paper": name,
                    "field": field,
                    "expected": expected,
                    "observed": observed,
                    "source_matches": anchored,
                    "matches": matches,
                }
            )
    return {
        "raw_matrix": output,
        "cells": cells,
        "matched_reported": sum(c["matches"] for c in cells if c["expected"]),
        "all_four_match": all(c["matches"] for c in cells),
    }


def diagnose(folder: Path) -> dict[str, Any]:
    """在空临时目录内运行原始项目命令和手动收录对照。

    Parameters
    ----------
    folder : Path
        当前调用独占的空目录，结束后由调用者清理。

    Returns
    -------
    dict
        原始矩阵、逐格核对、实际收录数与独立的自动取证判据。
    """
    from papertrail.config import Settings
    from papertrail.library import PaperLibrary
    from papertrail.project_commands import project_command
    from papertrail.project_lookup import lookup
    from papertrail.projects import ProjectStore

    if any(folder.iterdir()):
        raise ValueError("诊断只能使用空目录。")
    papers = {}
    with closing(PaperLibrary(Settings(data_dir=folder))) as library:
        for name, body in PAPERS.items():
            path = folder / f"{name}.txt"
            path.write_text(body, encoding="utf-8")
            papers[name] = library.ingest(path, keyword_only=True)["paper_id"]
        allowed = list(papers.values())
        passages = library.read_full_papers(allowed)["matches"]
    store = ProjectStore(folder / "projects.sqlite3")
    project = store.create("合成矩阵", thread_id=THREAD)["id"]
    command = "matrix " + " ".join(FIELDS)

    def measure() -> dict[str, Any]:
        """记录命令前后的项目条目数及原始输出。"""
        before = len(store.items(project))
        output = project_command(store, THREAD, command)
        return {
            "items_before": before,
            "items_after": len(store.items(project)),
            **_observe(output, papers, passages),
        }

    unrecorded = measure()
    confirmations = []
    stages = []
    for field in FIELDS:
        for name, pid in papers.items():
            preview = lookup(store, THREAD, f"find {pid} {field} {field}", allowed)
            actions = re.findall(r"(?m)^/project (accept [0-9a-f]{16} .+)$", preview)
            if len(actions) == 1:
                lookup(store, THREAD, actions[0], allowed)
            confirmations.append(
                {
                    "paper": name,
                    "field": field,
                    "preview_actions": len(actions),
                    "confirmed_by_script": len(actions) == 1,
                }
            )
        stages.append(measure())
    return {
        "scope": "仅诊断原始项目矩阵命令；离线合成文本，无云模型。",
        "command": "/project " + command,
        "papers": PAPERS,
        "unrecorded": unrecorded,
        "manual_lookup_control": {
            "actions": confirmations,
            "after_first_field": stages[0],
            "after_both_fields": stages[1],
        },
        "automatic_evidence_observed": unrecorded["all_four_match"],
        "interpretation": "仅未收录阶段计入自动判据。破折号仅表示未收录。",
    }


def main() -> None:
    """用指定解释器运行一次诊断，标准输出仅写 JSON。"""
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit(f"请使用 {PYTHON}")
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(ROOT), str(ROOT / ".runtime" / "site-packages")]
    sys.stdout.reconfigure(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        result = diagnose(Path(tmp))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
