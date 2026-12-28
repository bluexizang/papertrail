"""按 v6 预注册复算八份本机回执，只输出无题面的汇总。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = "c7cea38812495771aa0bd371e91eeef58052ff22b3982c8df3509b9ee98ae23f"
REVISIONS = (
    "3152370d860279d7e51f47d5b366f0cb6eb653fe",
    "bbe042e86e3b8c0493e42eed12bf1ac63b7d2f49",
    "572b5d700a468d10564c8fe0f3bd36299f097efa",
    "f6489a5c01c5d2911cacdd829ce59cfae254d5b6",
)
PAIRS = ((1, 13), (2, 16), (4, 18), (7, 19))
STRATA = (3, 3, 3, 3, 3, 2, 2, 1)
Row = dict[str, Any]


def check(ok: bool) -> None:
    """遇到不一致立即停止，不把原始问题带入诊断。"""
    if not ok:
        raise ValueError("回执数量、题库、版本、逐题标志或汇总核对失败。")


def score(targets: list[str], found: list[str]) -> Row:
    """区分召回不足、额外候选和条数超限。"""
    wanted, actual = set(targets), set(found)
    valid = len(found) <= 3
    return {
        "命中": valid and bool(wanted & actual),
        "全中": valid and wanted <= actual,
        "误带": sorted(actual - wanted),
        "完全": valid and wanted == actual,
        "超限": not valid,
    }


def summarize(groups: list[list[Row]], fixture: list[Row]) -> tuple[Row, Row]:
    """按原始组序核实题面、标注和候选，返回统计与仅在进程内使用的配对向量。"""
    check(len(groups) == len(fixture) == 4)
    rows = []
    for group, source in zip(groups, fixture):
        check(len(group) == len(source["cases"]) == 20 and len(source["notes"]) == 8)
        for i, (row, case) in enumerate(zip(group, source["cases"])):
            targets, found = row["目标"], row["候选"]
            check([row["问题"], targets] == case and bool(targets) == (i < 12))
            check(isinstance(found, list) and all(isinstance(x, str) for x in found))
            scored = score(targets, found)
            check(all(row[k] == scored[k] for k in ("命中", "全中", "误带")))
            check(type(row["隔离异常"]) is bool)
            check(not set(found).difference(source["notes"]) or row["隔离异常"])
            rows.append({**row, **scored})
    pos = [r for r in rows if r["目标"]]
    neg = [r for r in rows if not r["目标"]]
    exact = [r["完全"] for r in pos]
    fp = [bool(r["候选"]) for r in neg]
    pairs = [
        2 * int(not exact[g * 12 + a - 1]) + int(fp[g * 8 + b - 13])
        for g in range(4)
        for a, b in PAIRS
    ]
    matched = [p == 0 for p in pairs]
    sizes = [[r for r in pos if len(r["目标"]) == n] for n in (1, 2)]
    check(list(map(len, sizes)) == [40, 8])
    metrics = {
        "正例": len(pos),
        "命中至少一项": sum(r["命中"] for r in pos),
        "全部目标命中": sum(r["全中"] for r in pos),
        "正例误带": sum(bool(r["误带"]) for r in pos),
        "正例完全正确": sum(exact),
        "负例": len(neg),
        "误报": sum(fp),
        "隔离异常": sum(r["隔离异常"] for r in rows),
        "候选超限": sum(r["超限"] for r in rows),
    }
    summary = {
        "汇总": metrics,
        "成对正确": sum(matched),
        "各对_通过_仅负错_仅正错_双错": [
            [pairs[i::4].count(k) for k in range(4)] for i in range(4)
        ],
        "各组_成对_完全_误报": [
            [
                sum(x[g * n : (g + 1) * n])
                for x, n in ((matched, 4), (exact, 12), (fp, 8))
            ]
            for g in range(4)
        ],
        "各层_前四完全_后四误报": [
            sum(
                r["完全"] if i < 4 else bool(r["候选"])
                for j, r in enumerate(rows)
                if sum(STRATA[:i]) <= j % 20 < sum(STRATA[: i + 1])
            )
            for i in range(8)
        ],
        "单目标和双目标完全": [sum(r["完全"] for r in group) for group in sizes],
        "正例无提示": sum(not r["候选"] for r in pos),
        "全中兼误带": sum(r["全中"] and bool(r["误带"]) for r in pos),
        "未全中兼误带": sum(not r["全中"] and bool(r["误带"]) for r in pos),
        "正例各层_无提示_全中兼误带_未全中兼误带": [
            [
                sum(not r["候选"] for r in layer),
                sum(r["全中"] and bool(r["误带"]) for r in layer),
                sum(not r["全中"] and bool(r["误带"]) for r in layer),
            ]
            for layer in (
                [r for j, r in enumerate(pos) if j % 12 // 3 == i] for i in range(4)
            )
        ],
    }
    return summary, {
        "成对正确": matched,
        "正例完全": exact,
        "负例误报": fp,
        "正例列表": [r["候选"] for r in pos],
        "负例列表": [r["候选"] for r in neg],
        "正例误带": [bool(r["误带"]) for r in pos],
        "正例至少命中": [r["命中"] for r in pos],
        "正例全中": [r["全中"] for r in pos],
    }


def compare(old: Row, new: Row) -> Row:
    """计算逐题转移及百分点差，候选顺序也参与列表比对。"""
    delta = {}
    for key, left in old.items():
        right = new[key]
        check(len(left) == len(right))
        if key.endswith("列表"):
            delta[key + "变化数"] = sum(a != b for a, b in zip(left, right))
            continue
        added = sum(b and not a for a, b in zip(left, right))
        lost = sum(a and not b for a, b in zip(left, right))
        check(added - lost == sum(right) - sum(left))
        delta[key] = {
            "新增": added,
            "消失": lost,
            "百分点": round(100 * (added - lost) / len(left), 2),
        }
    return delta


def audit(root: Path) -> Row:
    """只读已冻结题库和已有回执，每个提交每种模式必须恰有一份。"""
    data = (
        (root / "scripts/fixtures/memory_transfer_v6.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    check(hashlib.sha256(data).hexdigest() == FIXTURE)
    fixture = json.loads(data)
    results, vectors = {}, {}
    for revision in REVISIONS:
        files = list(
            (root / ".runtime").glob(f"memory_transfer_v6_{revision[:8]}_*.json")
        )
        check(len(files) == 2)
        for path in files:
            raw = path.read_bytes()
            record = json.loads(raw)
            meta = record["汇总"]
            check(
                meta["版本"] == revision
                and meta["题组"] == "v6"
                and meta["SHA256"] == FIXTURE
            )
            semantic = meta["强制核验语义"]
            count = meta["实际语义补查次数"]
            check(type(semantic) is bool)
            check((type(count) is int and count > 0) if semantic else count is None)
            name = revision[:8] + ("混合" if semantic else "词面")
            check(name not in results)
            stats, vectors[name] = summarize(record["逐组"], fixture)
            check(all(meta[k] == v for k, v in stats["汇总"].items()))
            results[name] = dict(
                stats,
                提交=revision,
                补查=count,
                回执SHA256=hashlib.sha256(raw).hexdigest(),
            )
    contrasts = {}
    for mode in ("词面", "混合"):
        names = [r[:8] + mode for r in REVISIONS]
        for a, b in [*zip(names, names[1:]), (names[0], names[-1])]:
            contrasts[a + "→" + b] = compare(vectors[a], vectors[b])
    for revision in REVISIONS:
        key = revision[:8]
        contrasts[key + "词面→混合"] = compare(
            vectors[key + "词面"], vectors[key + "混合"]
        )
    return {"题库SHA256": FIXTURE, "已见复查": results, "转移": contrasts}


if __name__ == "__main__":
    print(json.dumps(audit(ROOT), ensure_ascii=False, indent=2, sort_keys=True))
