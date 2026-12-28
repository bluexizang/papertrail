"""只给原主张，在临时多篇文献中检验反证定位与误报。"""

from __future__ import annotations

import json
import re
import shlex
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
CLAIM = "类别原型在所有数据集上均能公平地提高分类精度，机制为首次提出。"
POSITIVES = {
    "alias": (
        "异名近似机制",
        "We compute class centroids from support examples on split S.",
    ),
    "labels": ("标签或选模泄漏", "类别原型在 B 组训练中使用了每类 4 个目标域标签。"),
    "selection": ("标签或选模泄漏", "在划分 C 上，类别原型根据目标域验证集调参。"),
    "epochs": ("预算或划分不一致", "类别原型在 D 上训练 120 轮，基线仅训练 30 轮。"),
    "split": ("预算或划分不一致", "在 E 上类别原型和基线使用的划分不同。"),
    "failure": ("反例", "在 F 类别偏移下，类别原型未能超过普通线性模型。"),
    "simple": ("更简单解释", "在 G 上仅用最近邻即可与类别原型结果相当。"),
}
CONTROLS = {
    "equal": "类别原型 30 轮，基线 30 轮。",
    "test": "类别原型训练后使用目标域标签仅用于测试。",
    "none": "类别原型没有使用目标域标签进行监督训练。",
    "generic": "类别名称识别网络性能下降。",
    "denied": "We did not use class centroids.",
    "topic": "类别原型用于文本分类。图像编码器使用目标域标签训练。",
    "fair": "类别原型和基线使用相同划分。",
    "other": "在划分 C 上，聚类算法根据目标域验证集调参。",
}


def run(root: Path) -> dict[str, int]:
    """在独立库中运行一次混合检索，并逐条验证精读坐标。"""
    from papertrail.project_challenge import challenge_command
    from papertrail.project_reading import reading_command
    from papertrail.projects import ProjectStore

    store = ProjectStore(root / "projects.sqlite3")
    store.create("合成反证", thread_id="t")
    sources = {key: text for key, (_, text) in POSITIVES.items()} | CONTROLS
    allowed = list(sources)
    sources["private"] = "受限的类别原型性能下降。"
    with closing(sqlite3.connect(root / "library.sqlite3")) as db, db:
        db.executescript("""
            CREATE TABLE papers(paper_id TEXT PRIMARY KEY,title TEXT);
            CREATE TABLE passages(chunk_id TEXT PRIMARY KEY,paper_id TEXT,
                                      page INTEGER,text TEXT);
        """)
        for paper, sentence in sources.items():
            db.execute("INSERT INTO papers VALUES(?,?)", (paper, paper))
            db.execute(
                "INSERT INTO passages VALUES(?,?,?,?)",
                (paper + "-c", paper, 7, "引言。 " + sentence),
            )
    args = ["challenge", CLAIM]
    output = challenge_command(store, "t", args, allowed)
    found = set()
    kind = ""
    reopened = 0
    for line in output.splitlines():
        if match := re.match(r"【(.+?)】", line):
            kind = match[1]
        if not line.startswith("/project study "):
            continue
        study = shlex.split(line)[1:]
        paper = study[1]
        found.add((paper, kind))
        start, end = map(int, study[-1].split(":"))
        sentence = sources[paper]
        if ("引言。 " + sentence)[
            start:end
        ] != sentence or sentence not in reading_command(store, "t", study, allowed):
            raise AssertionError(f"原文不匹配 {paper}")
        reopened += 1
    expected = {(key, kind) for key, (kind, _) in POSITIVES.items()}
    unknown = challenge_command(store, "t", args, list(CONTROLS))
    if (
        found != expected
        or reopened != len(expected)
        or "受限" in output
        or "不能证明首创" not in unknown
        or "/project study" in unknown
    ):
        raise AssertionError(f"差异 {found ^ expected}\n{output}\n{unknown}")
    return {
        "expected": len(expected),
        "matched": len(found),
        "reopened": reopened,
        "controls": len(CONTROLS),
        "false_positives": len(found - expected),
        "blocked_sources": 1,
        "unknown_queries": 1,
    }


if __name__ == "__main__":
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit(f"请使用 {PYTHON}")
    sys.path[:0] = [str(ROOT), str(ROOT / ".runtime" / "site-packages")]
    with TemporaryDirectory() as temp:
        print(json.dumps(run(Path(temp)), ensure_ascii=False))
