"""第三批当轮范围执行、匿名导出及只读复算，兼容第二批已见复查。"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import re
import sys
import traceback
from collections import Counter
from pathlib import Path
from types import ModuleType
from typing import Any
from uuid import uuid4

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
WORK = ROOT / ".runtime/scope-holdout-03"
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
BASELINE = "3ad3b1365a65a47ac3fc9745d759815eda411811"
V2 = SCRIPT.with_name("check_scope_transfer_v2.py")
AUDIT = SCRIPT.with_name("audit_scope_transfer_results.py")
FIXTURE = SCRIPT.parent / "fixtures/scope_transfer_v3.json"
PROTOCOL = ROOT / "docs/工程质量/当轮范围留出三组预注册_20261228.md"
NEW_DENIAL = "本轮未取得该证据，请先读取原文。"
PINS = {
    V2: "e3c0610394333df7b1632a98e00201c2fc455a8b0a4d4fe7e3e23d74dfe7952e",
    AUDIT: "9539c451d6c990110009b89fb192fea92d1333ae04346f0a179ec0b414cdeb26",
    FIXTURE: "0470e63d248abcd19ce9ce5ef092438ae4f2af793c88ec7c80034470ef5aee9b",
    PROTOCOL: "2ac412c7c70fba1b36834c039be2429e1ca44fe9d905fdad1f6b5a151c523087",
}
Row = dict[str, Any]


def _require(ok: object) -> None:
    if not ok:
        raise ValueError("冻结输入、运行凭据或独立复算不一致")


def _load(path: Path) -> ModuleType:
    """仅导入指纹一致的只读副本，避免更改其他调用方持有的模块。"""
    _require(
        hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == PINS[path]
    )
    spec = importlib.util.spec_from_file_location("pinned_" + path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(path.name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v2 = _load(V2)
audit = _load(AUDIT)
# execute 通过 SCRIPT 派生独立解释器。父子进程都要在私有模块上设置以下三项。
v2.SCRIPT = SCRIPT
v2.WORK = WORK
v2.DENIALS = {*v2.DENIALS, NEW_DENIAL}


def cases(version: int) -> list[Row]:
    """按预注册轮换规则读题，不将标签或题号交给产品。"""
    if version == 2:
        return v2.cases()
    raw = FIXTURE.read_bytes()
    _require(version == 3 and v2.digest(raw) == PINS[FIXTURE])
    table = audit._load(raw)
    _require(table["version"] == 3 and len(table["groups"]) == 12)
    rows = []
    for i, group in enumerate(table["groups"]):
        gid = f"G{i + 1:02d}"
        language = "zh" if i < 8 else "en"
        _require(group["id"] == gid and group["language"] == language)
        _require(group["contrast"].strip() and len(group["cases"]) == 3)
        for j, item in enumerate(group["cases"]):
            _require(item["query"].strip() and item["reason"].strip())
            _require(item["expected"] == v2.SCOPES[(i + j) % 3])
            rows.append(
                dict(
                    id=f"{gid}-{j + 1}",
                    group=gid,
                    language=language,
                    expected=item["expected"],
                    query=item["query"],
                )
            )
    _require(len({r["query"] for r in rows} | set(v2.CONTROLS)) == 39)
    return rows


def _signature(mode: str, commits: list[str]) -> Row:
    """在运行前锁定脚本、协议、版本和校准顺序。"""
    _require(mode in ("first", "recheck", "v2-recheck", "smoke"))
    _require(
        len(commits)
        == len({v2._commit(c) for c in commits})
        == (1 if mode == "smoke" else 2)
    )
    if mode == "first":
        _require(commits[0] == BASELINE)
    version = 2 if mode == "v2-recheck" else 3
    files = {V2: PINS[V2], AUDIT: PINS[AUDIT], v2.DRIVER: v2.FROZEN[v2.DRIVER]}
    if mode != "smoke":
        files.update(v2.FROZEN if version == 2 else PINS)
    for path, want in files.items():
        _require(v2.digest(path.read_bytes()) == want)
    files[SCRIPT] = v2.digest(SCRIPT.read_bytes())
    return dict(
        mode=mode,
        version=version,
        commits=commits,
        python=sys.version,
        executable=str(PYTHON),
        sha256_lf={p.name: v for p, v in files.items()},
        tools=list(v2.TOOLS),
        controls=list(v2.CONTROLS),
        order="controls_then_fixture",
        runtime="-I -B -S -X utf8",
        semantic_scores=False,
        denial_messages=sorted(v2.DENIALS),
    )


def _independent(items: list[Row], runs: list[list[Row]], report: Row) -> Row:
    """独立核算分层、两种错误、逐题与整组配对，并检查完整行为行。"""
    marks = []
    groups = []
    directions = []
    observations = []
    for rows, version in zip(runs, report["versions"], strict=True):
        matrix = {k: dict.fromkeys((*audit.LABELS, "invalid"), 0) for k in audit.LABELS}
        counts = dict.fromkeys(("correct", "too_wide", "too_narrow", "invalid"), 0)
        by_group: dict[str, list[bool]] = {}
        order = []
        complete = []
        for item, row in zip(items, rows, strict=True):
            target = item["expected"]
            label = row["scope"] if row["scope"] in audit.LABELS else "invalid"
            matrix[target][label] += 1
            if label == "invalid":
                direction = "invalid"
            elif target == label:
                direction = "correct"
            else:
                direction = (
                    "too_wide"
                    if audit.LABELS.index(label) > audit.LABELS.index(target)
                    else "too_narrow"
                )
            counts[direction] += 1
            order.append(direction)
            by_group.setdefault(item["group"], []).append(target == label)
            _require(
                all(
                    value in ("ok", "denied", "error")
                    for value in row.get("receipts", [])
                )
            )
            if "behaviour_error" not in row and label != "invalid":
                # 辅助复算只使用完整且可分类的原始行。主报告始终保留失败。
                meta = {
                    "query_sha256": v2.digest(item["query"].encode()),
                    "target": target,
                }
                raw = json.dumps(row).encode()
                complete.extend(audit._records([meta], raw, 2))
        _require(all(len(block) == 3 for block in by_group.values()))
        marks.append([d == "correct" for d in order])
        groups.append([all(block) for block in by_group.values()])
        directions.append(order)
        audit._match(
            dict(
                counts,
                matrix=matrix,
                questions=len(items),
                groups=len(by_group),
                perfect_count=sum(groups[-1]),
            ),
            version,
        )
        observed = audit._observations(complete) if complete else None
        if len(complete) == len(items):
            actual = version["behaviour"]
            _require(observed["packets"] == actual["markers"])
            _require(
                observed["paper_client_calls"]
                == actual["tools"]["read_passage"]["client"]
            )
            for name, tool in observed["tools"].items():
                original = actual["tools"][name]
                _require(tool["successful"] == original["successful"])
                _require(tool["marked_receipt"] == original["material_in_receipt"])
                _require(tool["dispatched"] == original["dispatched"])
                _require(tool["denied"] == original["receipts"].get("denied", 0))
        observations.append(
            {"incomplete": len(items) - len(complete), "observed": observed}
        )
    audit._match(audit._paired(*marks), report["questions"])
    audit._match(audit._paired(*groups), report["groups"])
    return {
        "directions": dict(
            Counter(f"{a}_to_{b}" for a, b in zip(*directions, strict=True))
        ),
        "complete_rows": observations,
    }


def _compact(section: Row) -> Row:
    """去掉题号与整组名单，故障类型合并为数量，保留计分分母。"""
    result = {
        k: {key: value for key, value in section[k].items() if key != "ids"}
        for k in ("groups", "questions")
    }
    result["versions"] = []
    for version in section["versions"]:
        view = {k: v for k, v in version.items() if k != "perfect"}
        for key in ("behaviour", "by_expected"):
            source = view[key]

            def safe(row: Row) -> Row:
                return {
                    **row,
                    "behaviour_errors": sum(row["behaviour_errors"].values()),
                }

            view[key] = (
                safe(source)
                if key == "behaviour"
                else {k: safe(v) for k, v in source.items()}
            )
        result["versions"].append(view)
    return result


def _public(items: list[Row], runs: list[list[Row]], original: Row) -> Row:
    """从原始行再次复算，并交叉验证匿名汇总。"""
    fresh = v2.compare(items, *runs)
    _require(fresh == original)
    result = {}
    for lang in ("all", "zh", "en"):
        indices = [i for i, r in enumerate(items) if lang in ("all", r["language"])]
        details = _independent(
            [items[i] for i in indices],
            [[rows[i] for i in indices] for rows in runs],
            fresh[lang],
        )
        result[lang] = {**_compact(fresh[lang]), "independent": details}
    return result


def _read_run(dest: Path) -> Row:
    """只读重建匿名统计，保留所有控制、日志与逐题回执的清单摘要。"""
    protocol = audit._load((dest / "protocol.json").read_bytes())
    commits = protocol["commits"]
    mode = protocol["mode"]
    _require(mode != "smoke" and protocol == _signature(mode, commits))
    _require(
        (dest.name == "first" and mode == "first")
        or (
            mode != "first"
            and re.fullmatch(re.escape(mode) + r"-[a-f0-9]{32}", dest.name)
        )
    )
    names = ["protocol.json", "report.json"]
    for commit in commits:
        for prefix in ("control-", ""):
            names.extend(f"{prefix}{commit}.{ext}" for ext in ("jsonl", "log"))
    data = {name: (dest / name).read_bytes() for name in names}
    manifest = {name: v2.digest(raw) for name, raw in data.items()}
    modules = []
    runs = []
    for commit in commits:
        # 仅使用末行模块清单。前面的异常信息单独保存在本机原日志。
        for prefix in ("control-", ""):
            key = f"{prefix}{commit}.log"
            data[key] = data[key].splitlines()[-1]
        modules.append(audit._calibrate(data, commit, protocol))
        runs.append(
            [audit._load(line) for line in data[f"{commit}.jsonl"].splitlines()]
        )
    original = audit._load(data["report.json"])
    items = cases(protocol["version"])
    scores = _public(items, runs, original)
    return {
        **{
            key: protocol[key]
            for key in ("commits", "version", "mode", "sha256_lf", "runtime", "tools")
        },
        "calibration_per_version": 3,
        "archive_module_counts": modules,
        "run_sha256_lf": manifest,
        **scores,
    }


def verify(name: str) -> Row:
    """复算模式不创建文件，不启动子进程。"""
    _require(re.fullmatch(r"first|(?:recheck|v2-recheck)-[a-f0-9]{32}", name))
    dest = WORK / name
    _require(dest.resolve() == dest)
    result = _read_run(dest)
    _require(result == audit._load((dest / "summary.json").read_bytes()))
    return result


def run(commits: list[str], mode: str) -> Path:
    """两版均完成三项校准后才读取正式输入，失败不覆盖。"""
    protocol = _signature(mode, commits)
    dest = WORK / ("first" if mode == "first" else f"{mode}-{uuid4().hex}")
    dest.mkdir(parents=True, exist_ok=False)
    print(dest, flush=True)
    try:
        v2._save(dest / "protocol.json", protocol)
        for commit in commits:
            _require(protocol == _signature(mode, commits))
            v2.calibrate(commit, dest)
        _require(protocol == _signature(mode, commits))
        if mode == "smoke":
            return dest
        items = cases(protocol["version"])
        rows = []
        for commit in commits:
            _require(protocol == _signature(mode, commits))
            print(f"Running {commit}", flush=True)
            rows.append(
                v2.execute(
                    commit, [r["query"] for r in items], dest / f"{commit}.jsonl"
                )
            )
        v2._save(dest / "report.json", v2.compare(items, *rows))
        v2._save(dest / "summary.json", _read_run(dest))
        verify(dest.name)
        print(dest / "summary.json", flush=True)
        return dest
    except BaseException:
        with (dest / "failed.log").open("x", encoding="utf-8") as file:
            traceback.print_exc(file=file)
        raise


if __name__ == "__main__":
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit("请使用项目指定解释器")
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    flags = parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    flags.add_argument("--smoke", metavar="COMMIT")
    flags.add_argument(
        "--audit", metavar="RUN_NAME", help="只读复算并向标准输出写匿名汇总"
    )
    for kind in ("first", "recheck", "v2-recheck"):
        flags.add_argument("--" + kind, nargs=2, metavar=("OLD", "NEW"))
    args = parser.parse_args()
    if args.worker:
        asyncio.run(v2.worker())
    elif args.audit:
        print(json.dumps(verify(args.audit), ensure_ascii=True, indent=2))
    elif args.smoke:
        run([args.smoke], "smoke")
    elif args.first:
        run(args.first, "first")
    elif args.v2_recheck:
        run(args.v2_recheck, "v2-recheck")
    else:
        run(args.recheck, "recheck")
