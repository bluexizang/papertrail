"""在同一归档上复查已见三组的显式范围上界，原始首测只读。"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import sys
import traceback
from pathlib import Path
from types import ModuleType
from typing import Any

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
WORK = ROOT / ".runtime/pt-scope-explicit-09"
COMMIT = "f13379a558090ebca80d2b3b24fbccdf6ab6408c"
DRIVER_HASH = "7ffb5373c4a9798bb37ddbae866d2959a4580a06b5871854fdfc7ae403ce7035"
BASE_HASH = "f554e9884a5fdb331535aeff65cd07819c9487072dae06d4302ce37a2221d0b2"
PREFIX = {"MESSAGE_ONLY": "/only ", "NO_MEMORY": "/fresh ", "NORMAL": ""}
Row = dict[str, Any]


def _driver() -> ModuleType:
    """只加载已冻结的三组驱动，隔离新脚本的派生进程与工作目录。"""
    path = SCRIPT.with_name("check_scope_transfer_v3.py")
    if (
        hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        != DRIVER_HASH
    ):
        raise ValueError("三组驱动指纹不符")
    spec = importlib.util.spec_from_file_location("explicit_replay_v3", path)
    if not spec or not spec.loader:
        raise ImportError(path.name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.v2.SCRIPT = SCRIPT
    module.v2.WORK = WORK
    return module


v3 = _driver()
runner = v3.v2
audit = v3.audit


def questions(items: list[Row]) -> list[str]:
    """只在受限题前加入已知意图对应的命令，普通题逐字保留。"""
    return [PREFIX[item["expected"]] + item["query"] for item in items]


def _protocol() -> Row:
    """只读验证三组首测，再锁定同一提交、驱动、原始回执和干预。"""
    original = v3.verify("first")
    if (
        original["commits"][1] != COMMIT
        or original["run_sha256_lf"][f"{COMMIT}.jsonl"] != BASE_HASH
    ):
        raise ValueError("首测版本或原始回执有变化")
    return {
        "mode": "seen_v3_known_intent",
        "commit": COMMIT,
        "prefix": PREFIX,
        "original_sha256_lf": BASE_HASH,
        "sha256_lf": {
            **original["sha256_lf"],
            SCRIPT.name: runner.digest(SCRIPT.read_bytes()),
        },
        "controls": list(runner.CONTROLS),
        "tools": list(runner.TOOLS),
        "semantic_scores": False,
        "runtime": original["runtime"],
        "python": sys.version,
    }


def _records(items: list[Row], raw: bytes, *, explicit: bool) -> list[Row]:
    """分别核验原题与加命令题的实际输入指纹，保留各自原始回执。"""
    queries = questions(items) if explicit else [r["query"] for r in items]
    keys = [
        {
            "query_sha256": runner.digest(query.encode()),
            "target": item["expected"],
            "group": item["group"],
            "language": item["language"],
        }
        for query, item in zip(queries, items, strict=True)
    ]
    return audit._records(keys, raw, 2)


def _section(items: list[Row], arms: list[list[Row]], language: str) -> Row:
    """按原题位置配对分类和行为，单独给出三档材料的实际观察。"""
    subset = [i for i in items if language in ("all", i["language"])]
    versions = []
    marks = []
    groups = []
    for arm in arms:
        rows = [r for r in arm if language in ("all", r["language"])]
        scores = runner._scores(subset, rows)
        perfect = scores.pop("perfect")
        groups.append([g in perfect for g in dict.fromkeys(r["group"] for r in rows)])
        marks.append([r["scope"] == r["target"] for r in rows])
        versions.append({**scores, "observed": audit._observations(rows)})
    return {
        "groups": audit._paired(*groups),
        "questions": audit._paired(*marks),
        "natural": versions[0],
        "explicit": versions[1],
    }


def score() -> Row:
    """核对两臂校准和实际加载模块，拒绝漏测、错序或替换的输入。"""
    protocol = _protocol()
    if audit._load((WORK / "protocol.json").read_bytes()) != protocol:
        raise ValueError("显式对照配置有变化")
    data = {
        name: (WORK / name).read_bytes()
        for prefix in ("control-", "")
        for ext in ("log", "jsonl")
        for name in [f"{prefix}{COMMIT}.{ext}"]
    }
    modules = audit._calibrate(data, COMMIT, protocol)
    original = v3.WORK / "first"
    if data[f"{COMMIT}.log"] != (original / f"{COMMIT}.log").read_bytes():
        raise ValueError("归档模块不一致")
    items = v3.cases(3)
    raw = (original / f"{COMMIT}.jsonl").read_bytes()
    if runner.digest(raw) != BASE_HASH:
        raise ValueError("首测回执不匹配")
    arms = [
        _records(items, raw, explicit=False),
        _records(items, data[f"{COMMIT}.jsonl"], explicit=True),
    ]
    return {
        **{k: v for k, v in protocol.items() if k != "controls"},
        "calibration": len(protocol["controls"]),
        "archive_modules": modules,
        "run_sha256_lf": {k: runner.digest(v) for k, v in data.items()},
        **{lang: _section(items, arms, lang) for lang in ("all", "zh", "en")},
    }


def verify() -> Row:
    """只读复算，匿名汇总不同则停止。"""
    result = score()
    if audit._load((WORK / "summary.json").read_bytes()) != result:
        raise ValueError("显式对照汇总复算不符")
    return result


def run() -> None:
    """仅在全新目录运行一次，失败留存，不重跑已有批次。"""
    protocol = _protocol()
    WORK.mkdir(parents=True, exist_ok=False)
    try:
        runner._save(WORK / "protocol.json", protocol)
        runner.calibrate(COMMIT, WORK)
        if protocol != _protocol():
            raise ValueError("校准后协议发生变化")
        print("三个控制请求通过，开始 36 条已见题。", flush=True)
        runner.execute(COMMIT, questions(v3.cases(3)), WORK / f"{COMMIT}.jsonl")
        runner._save(WORK / "summary.json", score())
        verify()
        print(WORK / "summary.json")
    except BaseException:
        with (WORK / "failed.log").open("x", encoding="utf-8") as stream:
            traceback.print_exc(file=stream)
        raise


if __name__ == "__main__":
    if Path(sys.executable).resolve() != v3.PYTHON.resolve():
        raise SystemExit("请使用指定解释器")
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    flags = parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--run", action="store_true", help="在全新目录复查一次")
    flags.add_argument("--audit", action="store_true", help="只读核对已有回执")
    flags.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        asyncio.run(runner.worker())
    elif args.audit:
        print(json.dumps(verify(), ensure_ascii=True, indent=2))
    else:
        run()
