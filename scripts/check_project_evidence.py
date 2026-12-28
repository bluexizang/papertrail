"""把固定 QASPER 排名逐题送入实际项目命令，并逐条回读选区。"""

from __future__ import annotations

import hashlib
import json
import re
import site
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
# 在接线重放前从原 holdout 记录按论文、题号、排序后的片段编号计算。
RANKING = "16bbd80a9ac5f99da23fb725aa2d1ccaa9ae9dad248bfdc739b1dc72e80e1c4a"
OPEN = re.compile(
    r"(?m)^/project (study open ([^:\n]+):(\d+):0:(\d+):批判:[a-f0-9]{24})$"
)


def replay(folder: Path) -> dict[str, Any]:
    """仅把原文段落写入临时 SQLite，评分和原始排序指纹留在命令外。"""
    from papertrail import evidence_ranking
    from papertrail.project_lookup import lookup
    from papertrail.projects import ProjectStore
    from scripts.check_evidence_ranking import LOCK, SPLITS, split, timing
    from scripts.check_qasper_evidence import SOURCE, SOURCE_HASH, paragraphs, targets

    raw = SOURCE.read_bytes()
    module = Path(evidence_ranking.__file__).read_bytes()
    if (
        hashlib.sha256(raw).hexdigest() != SOURCE_HASH
        or hashlib.sha256(module).hexdigest() != LOCK
    ):
        raise ValueError("语料或冻结的排序模块指纹不符。")
    papers = {k: v for k, v in json.loads(raw).items() if split(k) == "holdout"}
    group = ("\n".join(sorted(papers)) + "\n").encode()
    if hashlib.sha256(group).hexdigest() != SPLITS["holdout"]:
        raise ValueError("论文分组变化。")
    store = ProjectStore(folder / "projects.sqlite3")
    project = store.create("公开论文回读", thread_id="e")["id"]
    with closing(sqlite3.connect(folder / "library.sqlite3")) as db, db:
        db.executescript("""
            CREATE TABLE papers(paper_id TEXT PRIMARY KEY, title TEXT);
            CREATE TABLE passages(chunk_id TEXT PRIMARY KEY, paper_id TEXT,
                                  page INTEGER, text TEXT);
            CREATE INDEX by_paper ON passages(paper_id, page, chunk_id);
        """)
        for pid, paper in papers.items():
            db.execute("INSERT INTO papers VALUES (?,?)", (pid, ""))
            db.executemany(
                "INSERT INTO passages VALUES (?,?,?,?)",
                (
                    (f"{pid}/{i:06}/{key}", pid, 0, text)
                    for i, (key, text) in enumerate(paragraphs(paper).items(), 1)
                ),
            )

    ranked = []
    first, later, read_times = [], [], []
    gold_count = any_hit = full = hit_count = 0
    for pid, paper in sorted(papers.items()):
        parts = paragraphs(paper)
        entries = list(parts.items())
        for index, q in enumerate(paper["qas"]):
            start = perf_counter_ns()
            output = lookup(store, "e", f"evidence {pid} {q['question']}", [pid])
            (first if not index else later).append(perf_counter_ns() - start)
            ids = []
            for command, source, position, stop in OPEN.findall(output):
                if source != pid or not 1 <= int(position) <= len(entries):
                    raise AssertionError("跨论文或片段越界。")
                key, text = entries[int(position) - 1]
                if len(text) != int(stop) or key in ids:
                    raise AssertionError("截断或重复片段。")
                start = perf_counter_ns()
                reopened = lookup(store, "e", command, [pid])
                read_times.append(perf_counter_ns() - start)
                marker = (
                    f"无物理页码 · #{position} · {pid}/{int(position):06}/{key} · "
                    f"[0,{stop})\n│ {text}\n"
                )
                if marker not in output or "直接原文 · " + marker not in reopened:
                    raise AssertionError(f"选区与来源不符 {pid}/{key}")
                ids.append(key)
            if len(ids) > 5 or (not ids and "没有匹配词项" not in output):
                raise AssertionError("候选数或空集合提示不符。")
            ranked.append([pid, q["question_id"], ids])
            gold, _, _ = targets(q, set(parts.values()))
            found = gold & {parts[k] for k in ids}
            gold_count += bool(gold)
            any_hit += bool(found)
            full += bool(gold and gold == found)
            hit_count += len(found)
    actual = json.dumps(ranked, ensure_ascii=False, separators=(",", ":")).encode()
    if hashlib.sha256(actual).hexdigest() != RANKING or store.items(project):
        raise AssertionError("逐题排名变化或查询意外写入项目。")
    return {
        "ranking_sha256": RANKING,
        "papers": len(papers),
        "questions": len(ranked),
        "reopened": len(read_times),
        "gold_questions": gold_count,
        "any": any_hit,
        "all": full,
        "hits": hit_count,
        "first_per_paper": timing(first),
        "subsequent": timing(later),
        "reopen": timing(read_times),
    }


if __name__ == "__main__":
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit(f"请使用 {PYTHON}")
    sys.path.insert(0, str(ROOT))
    site.addsitedir(str(ROOT / ".runtime" / "site-packages"))
    with TemporaryDirectory(dir=ROOT / ".runtime") as work:
        print(json.dumps(replay(Path(work)), ensure_ascii=False, indent=2))
