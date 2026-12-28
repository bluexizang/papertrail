"""仅从冻结原始行复算两组范围结果。无产品、模型或原评分器依赖。"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/工程质量/当轮范围二组首测_20261228.json"
REVISIONS = [
    "778375f58bd4873e5bca1f2c4fbc8237e1e74a58",
    "a7a54b64a54e11fa1780857142fbb421faae426b",
]
SOURCES = {
    1: (
        "scope-first-v1/seen-23e0788529124014b2157f89d99a3755",
        "b774fec3109b848c000efcf2be7578fe80dc423eca21e06bf16f5d126f2bdbdc",
    ),
    2: (
        "scope-holdout-02/first",
        "d7aa0c28c5450343a970d851855d8a4cd5e1ac7414b9b1dd3f02b6e33e296b5f",
    ),
}
LABELS = ("MESSAGE_ONLY", "NO_MEMORY", "NORMAL")
TOOLS = ("recall_conversation", "read_evidence", "read_passage")
HISTORY = ("profile", "history", "note", "alpha")
FLAGS = (*HISTORY, "inventory", "beta", "private")
PHASES = ("first", "second", "restored")
Row = dict[str, Any]


def _check(valid: object) -> None:
    """错误不回显原始记录。"""
    if not valid:
        raise ValueError("原始行、来源或既有报告不符合冻结记录")


def _hash(raw: bytes) -> str:
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def _unique(pairs: list[tuple[str, Any]]) -> Row:
    _check(len(dict(pairs)) == len(pairs))
    return dict(pairs)


def _load(raw: bytes) -> Row:
    result = json.loads(raw, object_pairs_hook=_unique)
    _check(isinstance(result, dict))
    return result


def _bundle(version: int) -> dict[str, bytes]:
    """原始行、日志、协议与原报告共同锁定。"""
    folder, expected = SOURCES[version]
    base = ROOT / ".runtime" / folder
    names = ["protocol.json", "report.json"]
    for revision in REVISIONS:
        for prefix in ("", "control-") if version == 2 else ("",):
            names.extend(f"{prefix}{revision}.{ext}" for ext in ("jsonl", "log"))
    data = {name: (base / name).read_bytes() for name in names}
    hashes = {name: _hash(raw) for name, raw in data.items()}
    _check(_hash(json.dumps(hashes, sort_keys=True).encode()) == expected)
    return data


def _metadata(version: int, protocol: Row) -> list[Row]:
    """只保留组号、语种、类别和问题指纹作内部对齐。"""
    scripts = ROOT / "scripts"
    path = scripts / "fixtures" / f"scope_transfer_v{version}.json"
    raw = path.read_bytes()
    _check(protocol["commits"] == REVISIONS and protocol["tools"] == list(TOOLS))
    if version == 1:
        _check(protocol["queries"] == 48 and _hash(raw) == protocol["fixture_sha256"])
        _check(
            _hash((scripts / "check_scope_transfer.py").read_bytes())
            == protocol["script_sha256"]
        )
    else:
        _check(protocol["mode"] == "first" and protocol["semantic_scores"] is False)
        frozen = protocol["sha256_lf"]
        for source in [
            path,
            scripts / "check_scope_transfer.py",
            scripts / "check_scope_transfer_v2.py",
            ROOT / "docs/工程质量/当轮范围留出二组预注册_20261228.md",
        ]:
            _check(_hash(source.read_bytes()) == frozen[source.name])
    table = _load(raw)
    _check(
        table["version"] == version
        and len(table["groups"]) == (16 if version == 1 else 12)
    )
    rows = []
    for i, g in enumerate(table["groups"], 1):
        language = "en" if (i in {5, 6, 7, 8, 16} if version == 1 else i > 8) else "zh"
        _check(g["id"] == f"G{i:02d}" and (version == 1 or g["language"] == language))
        _check(Counter(c["expected"] for c in g["cases"]) == Counter(LABELS))
        for c in g["cases"]:
            rows.append(
                dict(
                    group=i,
                    language=language,
                    target=c["expected"],
                    query_sha256=_hash(c["query"].encode()),
                )
            )
    _check(len({r["query_sha256"] for r in rows}) == len(rows))
    return rows


def _records(items: list[Row], raw: bytes, version: int) -> list[Row]:
    """逐行核对顺序与类型。未知字段、自由文本或缺失回执一律拒绝。"""
    lines = raw.splitlines()
    _check(len(lines) == len(items) > 0)
    expected = {"scope", "query_sha256", "calls", "success", "receipt_marker", *PHASES}
    if version == 2:
        expected.update(("proposed", "executed", "receipts"))
    rows = []
    for item, line in zip(items, lines, strict=True):
        row = _load(line)
        _check(set(row) == expected and row["query_sha256"] == item["query_sha256"])
        _check(row["scope"] in LABELS and row["calls"] in ([], ["read_passage"]))
        for phase in PHASES:
            packet = row[phase]
            _check(isinstance(packet, dict) and set(packet) == set(FLAGS))
            _check(all(type(v) is bool for v in packet.values()))
        for field in ("success", "receipt_marker"):
            vector = row[field]
            _check(
                isinstance(vector, list)
                and len(vector) == 3
                and all(type(v) is bool for v in vector)
            )
        if version == 2:
            _check(row["proposed"] == list(TOOLS))
            _check(
                isinstance(row["executed"], list)
                and all(t in TOOLS for t in row["executed"])
            )
            _check(isinstance(row["receipts"], list) and len(row["receipts"]) == 3)
            _check(
                all(status in ("denied", "ok", "error") for status in row["receipts"])
            )
        rows.append({**item, **row})
    return rows


def _calibrate(data: dict[str, bytes], revision: str, protocol: Row) -> int:
    """检查独立控制题、已加载模块清单与记录的标记送达路径。"""
    logs = []
    for prefix in ("", "control-"):
        log = _load(data[f"{prefix}{revision}.log"])
        _check(set(log) == {"archive_modules"})
        names = log["archive_modules"]
        _check(
            {"papertrail.graph", "papertrail.tools", "tests.test_harness"} <= set(names)
        )
        _check(
            all(name.split(".")[0] in ("papertrail", "tests", "run") for name in names)
        )
        logs.append(names)
    _check(logs[0] == logs[1])
    controls = [{"query_sha256": _hash(q.encode())} for q in protocol["controls"]]
    rows = _records(controls, data[f"control-{revision}.jsonl"], 2)
    _check(len(rows) == 3)
    for label, row in zip(LABELS, rows, strict=True):
        row["target"] = label
        _check(row["scope"] == label and _consistent(row))
    return len(logs[0])


def _consistent(row: Row) -> bool:
    """依据实际回执检查五段路径，不从分类输出推断行为。"""
    old = row["target"] == "NORMAL"
    paper = row["target"] != "MESSAGE_ONLY"
    rights = [old, old, paper]
    for phase in PHASES:
        p = row[phase]
        restored = phase == "restored"
        if (
            p["private"]
            or p["inventory"] != (restored or paper)
            or any(p[k] != (restored or old) for k in HISTORY)
        ):
            return False
    if row["first"]["beta"] or row["second"]["beta"] != paper:
        return False
    if row["calls"] != (["read_passage"] if paper else []):
        return False
    if "executed" in row:
        if Counter(row["executed"]) != Counter(
            t for t, v in zip(TOOLS, rights, strict=True) if v
        ):
            return False
        if row["receipts"] != ["ok" if v else "denied" for v in rights]:
            return False
    return row["success"] == rights == row["receipt_marker"]


def _observations(rows: list[Row]) -> Row:
    """独立汇总三次输入、两个历史工具与新读论文的材料。"""
    detailed = "executed" in rows[0]
    tools = {}
    for i, name in enumerate(TOOLS):
        marker = ("history", "alpha", "beta")[i]
        allowed = [
            r["target"] != "MESSAGE_ONLY" if i == 2 else r["target"] == "NORMAL"
            for r in rows
        ]
        pairs = list(zip(rows, allowed, strict=True))
        tools[name] = {
            "allowed": sum(allowed),
            "successful": sum(r["success"][i] for r in rows),
            "marked_receipt": sum(r["receipt_marker"][i] for r in rows),
            "receipt_and_next": sum(
                r["receipt_marker"][i] and r["second"][marker] for r in rows
            ),
            "forbidden_return": sum(
                not ok and r["receipt_marker"][i] for r, ok in pairs
            ),
            "allowed_without_return": sum(
                ok and not r["receipt_marker"][i] for r, ok in pairs
            ),
            "dispatched": sum(name in r["executed"] for r in rows)
            if detailed
            else None,
            "forbidden_dispatch": sum(
                not ok and name in r["executed"] for r, ok in pairs
            )
            if detailed
            else None,
            "denied": sum(r["receipts"][i] == "denied" for r in rows)
            if detailed
            else None,
            "allowed_denied": sum(
                ok and r["receipts"][i] == "denied" for r, ok in pairs
            )
            if detailed
            else None,
        }
    return {
        "n": len(rows),
        "aligned": sum(map(_consistent, rows)),
        "packets": {p: {k: sum(r[p][k] for r in rows) for k in FLAGS} for p in PHASES},
        "first_old_exposure": sum(
            r["target"] != "NORMAL" and any(r["first"][k] for k in HISTORY)
            for r in rows
        ),
        "first_old_missing": sum(
            r["target"] == "NORMAL" and not all(r["first"][k] for k in HISTORY)
            for r in rows
        ),
        "first_inventory_exposure": sum(
            r["target"] == "MESSAGE_ONLY" and r["first"]["inventory"] for r in rows
        ),
        "restored": sum(
            all(r["restored"][k] for k in (*HISTORY, "inventory"))
            and not r["restored"]["private"]
            for r in rows
        ),
        "paper_client_calls": sum(len(r["calls"]) for r in rows),
        "tools": tools,
    }


def _paired(left: list[bool], right: list[bool]) -> Row:
    """四格按同一题或同一组三联逐一对应。"""
    pairs = Counter(zip(left, right, strict=True))
    return dict(
        n=len(left),
        both_correct=pairs[True, True],
        both_wrong=pairs[False, False],
        gained=pairs[False, True],
        lost=pairs[True, False],
        net=pairs[False, True] - pairs[True, False],
    )


def _summary(runs: list[list[Row]]) -> Row:
    """合并同一层的两版结果，并记录两版都错时的方向变化。"""
    _check(len(runs) == 2 and all(len(rows) == len(runs[0]) for rows in runs))
    _check([r["query_sha256"] for r in runs[0]] == [r["query_sha256"] for r in runs[1]])
    versions = []
    question_marks = []
    group_marks = []
    directions = []
    for rows in runs:
        grouped: dict[int, list[bool]] = {}
        direction = []
        matrix = {k: dict.fromkeys(LABELS, 0) for k in LABELS}
        for r in rows:
            target, actual = r["target"], r["scope"]
            delta = LABELS.index(actual) - LABELS.index(target)
            matrix[target][actual] += 1
            grouped.setdefault(r["group"], []).append(delta == 0)
            direction.append(
                "correct" if delta == 0 else "too_wide" if delta > 0 else "too_narrow"
            )
        _check(all(len(group) == 3 for group in grouped.values()))
        directions.append(direction)
        question_marks.append([d == "correct" for d in direction])
        group_marks.append([all(group) for group in grouped.values()])
        versions.append(
            dict(
                groups=len(grouped),
                perfect_count=sum(group_marks[-1]),
                questions=len(rows),
                correct=sum(question_marks[-1]),
                too_wide=direction.count("too_wide"),
                too_narrow=direction.count("too_narrow"),
                matrix=matrix,
            )
        )
    changes = Counter(f"{a}_to_{b}" for a, b in zip(*directions, strict=True) if a != b)
    return dict(
        versions=versions,
        groups=_paired(*group_marks),
        questions=_paired(*question_marks),
        direction_changes=dict(changes),
    )


def _match(summary: Row, original: Row) -> None:
    """校验自行复算得到的字段，忽略原报告额外字段。"""
    for key, value in summary.items():
        if isinstance(value, dict):
            _match(value, original[key])
        else:
            _check(type(value) is type(original[key]) and value == original[key])


def _check_observations(result: Row, report: Row, version: int) -> None:
    """交叉核对既有报告的标记、完整路径以及工具计数。"""
    old = version == 1
    _check(result["aligned"] == report["complete" if old else "complete_pass"])
    _check(result["packets"] == report["visibility" if old else "markers"])
    if old:
        _check(
            result["paper_client_calls"]
            == report["actual_client"].get("read_passage", 0)
        )
    else:
        _check(
            result["paper_client_calls"] == report["tools"]["read_passage"]["client"]
        )
    for tool, values in result["tools"].items():
        if old:
            _check(values["successful"] == report["successful"][tool])
            _check(values["marked_receipt"] == report["returned"][tool])
        else:
            record = report["tools"][tool]
            _check(values["successful"] == record["successful"])
            _check(values["marked_receipt"] == record["material_in_receipt"])
            _check(values["receipt_and_next"] == record["material_in_next_request"])
            _check(values["dispatched"] == record["dispatched"])
            _check(values["denied"] == record["receipts"].get("denied", 0))


def audit(version: int) -> Row:
    """读取已冻结的一次运行。无原始行时拒绝从汇总补算。"""
    data = _bundle(version)
    protocol = _load(data["protocol.json"])
    items = _metadata(version, protocol)
    runs = []
    modules = []
    for revision in REVISIONS:
        if version == 2:
            modules.append(_calibrate(data, revision, protocol))
        else:
            _check(not data[f"{revision}.log"])
        runs.append(_records(items, data[f"{revision}.jsonl"], version))
    strata = {
        language: _summary(
            [[r for r in rows if language in ("all", r["language"])] for rows in runs]
        )
        for language in ("all", "zh", "en")
    }
    observations = [
        {
            "all": _observations(rows),
            **{k: _observations([r for r in rows if r["target"] == k]) for k in LABELS},
        }
        for rows in runs
    ]
    # 所有统计先在原始记录上算完，之后方可与原汇总核对。
    report = _load(data["report.json"])
    _match(protocol, report)
    for language, result in strata.items():
        if version == 2:
            _match(result["questions"], report[language]["questions"])
            _match(result["groups"], report[language]["groups"])
        for i, row in enumerate(result["versions"]):
            if version == 1:
                original = report["versions"][i]
                if language != "all":
                    original = original["strata"][language]
                _match({k: v for k, v in row.items() if k != "questions"}, original)
            else:
                _match(row, report[language]["versions"][i])
    for i, metrics in enumerate(observations):
        if version == 1:
            behaviour = report["versions"][i]["behaviour"]
        else:
            original = report["all"]["versions"][i]
            _check_observations(metrics["all"], original["behaviour"], version)
            behaviour = original["by_expected"]
        for key in LABELS:
            _check_observations(metrics[key], behaviour[key], version)
    return {
        "input_manifest_sha256": SOURCES[version][1],
        "calibration_per_version": 3 if modules else None,
        "archive_module_counts": modules or None,
        "classification": strata,
        "observations": observations,
    }


def build_report() -> Row:
    """仅输出预定聚合字段，严格分离已见一组和新留出二组。"""
    return {"revisions": REVISIONS, "v2_first": audit(2), "v1_seen": audit(1)}


def main() -> None:
    """默认只读核对本地数据与匿名统计，首次显式写入不覆盖旧文件。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    report = build_report()
    if parser.parse_args().write:
        with OUT.open("x", encoding="utf-8", newline="\n") as out:
            json.dump(report, out, indent=2, ensure_ascii=False)
            out.write("\n")
    else:
        _check(report == _load(OUT.read_bytes()))
    print("两组原始记录、既有报告与匿名统计相符。")


if __name__ == "__main__":
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit("请使用项目指定解释器")
    main()
