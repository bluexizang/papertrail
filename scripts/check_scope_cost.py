"""在相同的 SQLite 文献库内拆分重复目录读取和主键校验的成本。"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import site
import sqlite3
import sys
import tempfile
from collections.abc import Callable
from contextlib import closing
from itertools import permutations
from pathlib import Path
from statistics import median
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
if __name__ == "__main__":
    if not PYTHON.samefile(sys.executable):
        raise SystemExit(f"请使用 {PYTHON}")
    sys.path.insert(0, str(ROOT))
    site.addsitedir(str(ROOT / ".runtime/site-packages"))

from papertrail.config import Settings  # noqa: E402
from papertrail.indexing import lexical_tokens  # noqa: E402
from papertrail.library import PaperLibrary  # noqa: E402

QUERY = "domain generalization"
SIZES = (1, 20, 100)
Check = Callable[[list[str]], None]
Report = dict[str, Any]


def seed(library: PaperLibrary) -> list[str]:
    """重建 2026-12-21 计时用的合成库，每篇有二十段高频命中文本。"""
    keys = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(100)]
    rows = [
        (f"{k}:p{i:04d}:c0000", k, i, f"domain generalization via test {i}")
        for k in keys
        for i in range(1, 21)
    ]
    with closing(library._connect()) as db, db:
        db.executemany(
            "INSERT INTO papers VALUES (?,?,?,?,?)",
            [(k, "test " + k[:3], k + ".pdf", 20, "synthetic") for k in keys],
        )
        db.executemany("INSERT INTO passages VALUES (?,?,?,?)", rows)
        db.executemany(
            "INSERT INTO passages_fts VALUES (?,?)",
            [(row[0], " ".join(lexical_tokens(row[3]))) for row in rows],
        )
    return keys


def strategies(library: PaperLibrary) -> dict[str, Check]:
    """只替换范围校验。所有对照都按本次请求读取，不跨问题缓存。"""

    def check(ids: list[str], mode: str) -> None:
        """按原始列表长度判限，包含重复 ID 时仍按成员关系核对。"""
        if len(ids) > 500:
            raise ValueError("单次知识库最多包含 500 份资料。")
        if not ids:
            return
        if mode == "repeat":
            valid = all(
                any(p["paper_id"] == k for p in library.list_papers()) for k in ids
            )
        elif mode == "catalog":
            valid = set(ids) <= {p["paper_id"] for p in library.list_papers()}
        else:
            with closing(library._connect()) as db:
                valid = set(ids) <= {
                    r[0] for r in db.execute("SELECT paper_id FROM papers")
                }
        if not valid:
            raise ValueError("未找到该 paper_id。")

    return {
        "repeat": lambda ids: check(ids, "repeat"),
        "catalog": lambda ids: check(ids, "catalog"),
        "keys": lambda ids: check(ids, "keys"),
        "batch": library._validate_scope,
    }


def signature(result: Report, ids: list[str] | None) -> tuple[Any, ...]:
    """同时检查返回范围、FTS 候选顺序与最终原文，计时已在调用方结束。"""
    diag = result["diagnostics"]
    matches = result["matches"]
    candidates = diag.get("keyword_candidates", [])
    if result["mode"] != "keyword":
        raise AssertionError("未走关键词路径")
    if ids is not None:
        scope = set(ids)
        if any(m["paper_id"] not in scope for m in matches) or any(
            c["chunk_id"].split(":")[0] not in scope for c in candidates
        ):
            raise AssertionError("范围外命中")
    if matches and not candidates:
        raise AssertionError("缺少关键词检索候选")
    return matches, candidates, diag.get("fused_candidates", [])


def controls(library: PaperLibrary, keys: list[str], checks: dict[str, Check]) -> int:
    """分别核查不限定、空集、重复、排除全库前五、零命中及两类拒绝。"""
    exclude = {m["paper_id"] for m in library.search(QUERY, mode="keyword")["matches"]}
    subset = [k for k in keys if k not in exclude][:20]
    if not exclude or len(subset) != 20 or len(checks) != 4:
        raise AssertionError("排除范围无效")
    hit = keys[0]
    verified = 0
    for ids, query, expected in (
        (None, QUERY, 5),
        ([], QUERY, 0),
        ([hit, hit], QUERY, 5),
        (subset, QUERY, 5),
        (subset, "ptzeroresults", 0),
        ([hit, hit, "0" * 64], QUERY, "未找到该 paper_id。"),
        ([hit] * 501, QUERY, "单次知识库最多包含 500 份资料。"),
    ):
        reference = None
        for validate in checks.values():
            with patch.object(library, "_validate_scope", validate):
                try:
                    result = library.search(query, ids, mode="keyword")
                except ValueError as exc:
                    if str(exc) != expected:
                        raise
                    verified += 1
                    continue
            actual = signature(result, ids)
            if len(actual[0]) != expected or (
                reference is not None and actual != reference
            ):
                raise AssertionError("对照错误或结果不一致")
            reference = actual
            verified += 1
    return verified


def trace(library: PaperLibrary, check: Check, ids: list[str]) -> Report:
    """只在计时外追踪校验发生的连接、SELECT 及其查询计划。"""
    connect = library._connect
    statements: list[str] = []

    def record() -> sqlite3.Connection:
        """为本次检查使用的真实连接注册观察函数。"""
        conn = connect()
        conn.set_trace_callback(statements.append)
        return conn

    with patch.object(library, "_connect", side_effect=record) as calls:
        check(ids)
    selects = [s for s in statements if s.lstrip().upper().startswith("SELECT")]
    if not selects or len(selects) != calls.call_count:
        raise AssertionError("每条验证查询的连接数与预期不同")
    with closing(connect()) as db:
        plan = [r[3] for r in db.execute("EXPLAIN QUERY PLAN " + selects[0])]
    return {"connections": calls.call_count, "selects": len(selects), "plan": plan}


def measure(library: PaperLibrary, keys: list[str]) -> Report:
    r"""让四种策略在每个范围下各经历一次所有排列，记录配对样本。

    Notes
    -----
    每次计时取 search 的 total_seconds，包含范围校验、FTS 检索与回读。
    中位数为 \(M_j = \operatorname{median}_{i=1}^{24} t_{ij}\)。
    """
    checks = strategies(library)
    names = list(checks)
    count = controls(library, keys, checks)
    refs = {}
    for n in SIZES:
        for validate in checks.values():
            with patch.object(library, "_validate_scope", validate):
                result = library.search(QUERY, keys[:n], mode="keyword")
            observed = signature(result, keys[:n])
            if len(observed[0]) != 5 or refs.setdefault(n, observed) != observed:
                raise AssertionError("预热结果不一致")
    schedule = [(n, order) for n in SIZES for order in permutations(names)]
    random.Random(20261228).shuffle(schedule)
    rows = []
    for n, order in schedule:
        times = {}
        for name in order:
            with patch.object(library, "_validate_scope", checks[name]):
                result = library.search(QUERY, keys[:n], mode="keyword")
            if signature(result, keys[:n]) != refs[n]:
                raise AssertionError(f"命中变化 {n} {name}")
            times[name] = round(result["diagnostics"]["total_seconds"] * 1e9)
        rows.append([n, "".join(k[0] for k in order), *[times[k] for k in names]])
    summary = {}
    for n in SIZES:
        group = [r for r in rows if r[0] == n]
        summary[n] = {
            name: {
                "median_ms": round(median(r[i] for r in group) / 1e6, 4),
                **trace(library, checks[name], keys[:n]),
            }
            for i, name in enumerate(names, 2)
        }
    return {
        "python": sys.version.split()[0],
        "sqlite": sqlite3.sqlite_version,
        "controls": count,
        "verified_searches": len(rows) * len(names),
        "summary": summary,
        "columns": ["scope", "order", *(k + "_ns" for k in names)],
        "rows": rows,
    }


def main() -> None:
    """在空白临时目录执行，无需模型或个人资料，原始样本可选。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json", action="store_true", help="打印查询计划及全部计时样本"
    )
    args = parser.parse_args()
    with (
        tempfile.TemporaryDirectory() as folder,
        closing(PaperLibrary(Settings(data_dir=Path(folder)))) as library,
    ):
        result = measure(library, seed(library))
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
        return
    print("100 篇合成资料，2,000 段。每格 24 次，单位为毫秒，取中位数。")
    print("指定篇数    逐篇查目录    目录查一次   读取全部键    范围主键")
    for size, group in result["summary"].items():
        values = "".join(f"{entry['median_ms']:>14.3f}" for entry in group.values())
        print(f"{size:>8}{values}")
    print(
        f"核对 {result['verified_searches']} 次计时检索和 {result['controls']} 项对照。"
        "仅含本机关键词检索，不含模型和网络。"
    )


if __name__ == "__main__":
    main()
