"""冻结十个公开段落，比较同段共现与本研究同句实验关系判定。"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
DATASET = re.compile(
    r"\b(?:SQuAD|GLUE|MNLI|SST-2|WMT\d*|CoNLL\d*|SNLI|IWSLT\d*)\b", re.I
)
METHOD = re.compile(r"\b(?:BERT|LSTM|GRU|Transformer|RoBERTa|CNN)\b", re.I)
# 在实现产品前逐段判读。仅 direct 代表同一句明确交代当前工作的实验关系。
REVIEW = {
    "1610.00956": (3, 9, "dataset_name"),
    "1801.02073": (4, 0, "cross_sentence"),
    "1803.05223": (11, 0, "dataset_name"),
    "1806.04330": (10, 5, "context_only"),
    "1809.02279": (0, 5, "direct"),
    "1809.02286": (7, 12, "cross_sentence"),
    "1903.09722": (6, 0, "direct"),
    "1907.04433": (6, 0, "different_pairs"),
    "1907.06292": (0, 1, "dataset_name"),
    "1908.05441": (6, 0, "prior_work"),
}


def sample() -> dict[str, tuple[int, int, str, str, str]]:
    """按已固定的开发子组与词表，各篇取首段首个数据集和机制。"""
    from scripts.check_evidence_ranking import SPLITS, split
    from scripts.check_qasper_evidence import SOURCE, SOURCE_HASH

    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_HASH:
        raise ValueError("QASPER 源文件指纹变化。")
    corpus = {k: v for k, v in json.loads(raw).items() if split(k) == "dev"}
    ids = sorted(corpus)
    if hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest() != SPLITS["dev"]:
        raise ValueError("开发组指纹变化。")
    picks = {}
    for pid in ids:
        for i, section in enumerate(corpus[pid]["full_text"]):
            for j, p in enumerate(section["paragraphs"]):
                if p and (d := DATASET.search(p)) and (m := METHOD.search(p)):
                    picks.setdefault(pid, (i, j, p, d[0], m[0]))
        if len(picks) == 10:
            break
    if {k: v[:2] for k, v in picks.items()} != {k: v[:2] for k, v in REVIEW.items()}:
        raise ValueError("固定取样发生变化。")
    return picks


def evaluate(root: Path) -> dict[str, Any]:
    """只传入段落、词对和授权范围，独立回读后比较判定。"""
    from papertrail.project_gaps import design_gaps_command
    from papertrail.project_reading import reading_command
    from papertrail.projects import ProjectStore

    picks = sample()
    store = ProjectStore(root / "projects.sqlite3")
    store.create("设计", thread_id="t")
    with closing(sqlite3.connect(root / "library.sqlite3")) as db, db:
        db.executescript("""
            CREATE TABLE papers(paper_id TEXT PRIMARY KEY,title TEXT);
            CREATE TABLE passages(chunk_id TEXT PRIMARY KEY,paper_id TEXT,
                                  page INTEGER,text TEXT);
        """)
        for pid, (i, j, p, _, _) in picks.items():
            db.execute("INSERT INTO papers VALUES(?,?)", (pid, pid))
            db.execute(
                "INSERT INTO passages VALUES(?,?,?,?)", (f"{pid}-p{i}.{j}", pid, 1, p)
            )
    rows = []
    for pid, (i, j, p, d, m) in picks.items():
        out = design_gaps_command(store, "t", ["design-gaps", d, m], [pid])
        cmd = re.search(r"(?m)^/project (study .+)$", out)
        if not cmd:
            raise AssertionError(f"缺少回读 {pid}")
        args = shlex.split(cmd[1])
        start, end = map(int, args[-1].split(":"))
        quote = p[start:end]
        if (
            not quote
            or args[1] != pid
            or quote not in reading_command(store, "t", args, [pid])
        ):
            raise AssertionError(f"回读失败 {pid}")
        rows.append(
            {
                "paper": pid,
                "paragraph": f"p{i}.{j}",
                "dataset": d,
                "method": m,
                "review": REVIEW[pid][-1],
                "predicted": "【正文实验候选】" in out,
                "span": args[-1],
            }
        )
    return {
        "sample": rows,
        "positive": sum(r["review"] == "direct" for r in rows),
        "cooccurrence_positive": len(rows),
        "true_positive": sum(r["predicted"] and r["review"] == "direct" for r in rows),
        "false_positive": sum(r["predicted"] and r["review"] != "direct" for r in rows),
        "reopened": len(rows),
    }


if __name__ == "__main__":
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit(f"请使用 {PYTHON}")
    sys.path[:0] = [str(ROOT), str(ROOT / ".runtime" / "site-packages")]
    with TemporaryDirectory() as temp:
        print(json.dumps(evaluate(Path(temp)), ensure_ascii=False, indent=2))
