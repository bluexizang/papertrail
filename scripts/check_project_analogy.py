"""固定目标问题，在本地 QASPER 开发子组对照原词约束和机制检索。"""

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
QUERIES = {
    "高光谱分类的标注样本不足怎么办": r"few[ -]shot|low[ -]resource|"
    r"scarce labels|limited (?:labeled|annotated) data",
    "高光谱如何利用长距离波段依赖": r"long[ -](?:range|sequence|distance|term)",
    "高光谱地物分类的类别不平衡怎么办": r"class imbalance|imbalanced|"
    r"long[ -]tail|minority class",
}


def evaluate(root: Path) -> dict[str, Any]:
    """仅使用论文标题和公开原文，所有临时库随诊断结束清理。"""
    from papertrail.project_analogy import analogy_command
    from papertrail.project_reading import reading_command
    from papertrail.projects import ProjectStore
    from scripts.check_evidence_ranking import SPLITS, split
    from scripts.check_qasper_evidence import SOURCE, SOURCE_HASH, paragraphs

    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_HASH:
        raise ValueError("QASPER 语料指纹变化。")
    corpus = {k: v for k, v in json.loads(raw).items() if split(k) == "dev"}
    ids = sorted(corpus)
    if hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest() != SPLITS["dev"]:
        raise ValueError("开发子组指纹变化。")
    store = ProjectStore(root / "projects.sqlite3")
    store.create("开发组迁移", thread_id="t")
    pool = {}
    with closing(sqlite3.connect(root / "library.sqlite3")) as db, db:
        db.executescript("""
            CREATE TABLE papers(paper_id TEXT PRIMARY KEY,title TEXT);
            CREATE TABLE passages(chunk_id TEXT PRIMARY KEY,paper_id TEXT,
                                  page INTEGER,text TEXT);
        """)
        for paper in ids:
            title = corpus[paper]["title"]
            db.execute("INSERT INTO papers VALUES(?,?)", (paper, title))
            parts = paragraphs(corpus[paper])
            texts = [(k, t) for k, t in parts.items() if not k.startswith("c")]
            pool[paper] = texts
            db.executemany(
                "INSERT INTO passages VALUES(?,?,?,?)",
                [
                    (paper + "-" + key, paper, i, t)
                    for i, (key, t) in enumerate(texts, 1)
                ],
            )
    result: dict[str, Any] = {"papers": len(ids), "source": SOURCE_HASH, "queries": []}
    for problem, keywords in QUERIES.items():
        subset = [
            p for p in ids if any(re.search(keywords, t, re.I) for _, t in pool[p])
        ]
        row: dict[str, Any] = {"problem": problem, "keyword_papers": len(subset)}
        for name, allowed in (("keyword", subset), ("mechanism", ids)):
            out = analogy_command(store, "t", ["analogy", "遥感", problem], allowed)
            hits = []
            for line in out.splitlines():
                if line.startswith("【"):
                    method = line.split("】")[0][1:]
                if not line.startswith("/project study "):
                    continue
                args = shlex.split(line)[1:]
                paper = args[1]
                locator, text = pool[paper][int(args[2]) - 1]
                start, end = map(int, args[-1].split(":"))
                quote = text[start:end]
                if (
                    not quote
                    or quote not in out
                    or quote not in reading_command(store, "t", args, allowed)
                ):
                    raise AssertionError(f"定位失效 {paper} {locator}")
                hits.append(
                    {
                        "method": method,
                        "paper": paper,
                        "title": corpus[paper]["title"],
                        "locator": locator,
                        "span": args[-1],
                        "quote": quote,
                    }
                )
            row[name] = hits
        result["queries"].append(row)
    return result


if __name__ == "__main__":
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit(f"请使用 {PYTHON}")
    sys.path[:0] = [str(ROOT), str(ROOT / ".runtime" / "site-packages")]
    with TemporaryDirectory() as temp:
        print(json.dumps(evaluate(Path(temp)), ensure_ascii=False, indent=2))
