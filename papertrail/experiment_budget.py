"""本机单卡实验决策，按事先声明的两组数值预测核查完整配对。"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import stat
from collections import defaultdict
from decimal import ROUND_CEILING, Decimal, InvalidOperation, localcontext
from io import BytesIO
from pathlib import Path
from typing import Any

from papertrail.experiment_log import (
    Run,
    _check_strings,
    _decimal,
    _integer,
    _object,
    _reject_constant,
    parse_log,
    read_local_bytes,
)
from papertrail.experiment_plan import Job, Option, choose_experiments
from papertrail.experiment_units import UNIT_WARNING, mixed_units

_USAGE = (
    "用法：/experiment budget 方案.json [日志.csv或jsonl 单卡小时 [方案SHA256]]\n"
    "先单独查看方案并保留摘要。日志另需 dataset_version、commit、config_hash、"
    "device、gpu_count、elapsed_seconds。示例见《实验预算与决策_20261227》。"
)
_PLAN_KEYS = {
    "dataset",
    "dataset_version",
    "split",
    "device",
    "metric",
    "direction",
    "methods",
    "A",
    "B",
    "tests",
}
_TEST_KEYS = {"name", "baseline", "candidate", "epochs", "seeds", "role", "A", "B"}
Row = dict[str, Any]


def _read(name: str, extensions: set[str]) -> bytes:
    """只打开显式参数中的本机普通文件，不接受方案内的路径。"""
    path = Path(name)
    try:
        if (
            path.suffix.lower() not in extensions
            or path.anchor.startswith(("\\\\", "//"))
            or (path.anchor and not path.is_absolute())
            or ".." in path.parts
            or any(
                ":" in p or Path(p).is_reserved() or p.endswith((" ", "."))
                for p in path.parts
                if p != path.anchor
            )
        ):
            raise ValueError
        path = path.absolute()
        if path.drive:
            from ctypes import windll

            if windll.kernel32.GetDriveTypeW(path.anchor) not in {2, 3, 5, 6}:
                raise ValueError
        for parent in (*reversed(path.parents), path):
            info = parent.lstat()
            if stat.S_ISLNK(info.st_mode) or (
                getattr(info, "st_file_attributes", 0)
                & stat.FILE_ATTRIBUTE_REPARSE_POINT
            ):
                raise ValueError
        return read_local_bytes(path)
    except (OSError, ValueError):
        raise ValueError("请显式指定本机普通文件，禁止链接，最大 8 MiB。") from None


def _label(text: Any) -> bool:
    """限制可回显字段长度及首尾空白。"""
    return isinstance(text, str) and 0 < len(text) <= 128 and text.strip() == text


def _validate(plan: Row) -> None:
    """拒绝重复计分、无效预测、未知字段或不完整的方法版本。"""
    if not isinstance(plan, dict) or set(plan) != _PLAN_KEYS:
        raise ValueError
    if not all(_label(plan[k]) for k in _PLAN_KEYS - {"tests", "methods"}):
        raise ValueError
    if plan["A"] == plan["B"] or plan["direction"] not in {"min", "max"}:
        raise ValueError
    methods = plan["methods"]
    if not isinstance(methods, dict) or not 2 <= len(methods) <= 24:
        raise ValueError
    for name, version in methods.items():
        if (
            not _label(name)
            or not isinstance(version, dict)
            or set(version) != {"commit", "config_hash"}
            or not all(
                re.fullmatch(r"[A-Za-z0-9_.:+-]{1,128}", v) for v in version.values()
            )
        ):
            raise ValueError
    tests = plan["tests"]
    if not isinstance(tests, list) or not 1 <= len(tests) <= 12:
        raise ValueError
    names = set()
    contrasts = set()
    for test in tests:
        if not isinstance(test, dict) or set(test) != _TEST_KEYS:
            raise ValueError
        pair = frozenset((test["baseline"], test["candidate"]))
        seeds = test["seeds"]
        if (
            not _label(test["name"])
            or test["name"] in names
            or test["role"] not in {"test", "A", "B", "control"}
            or len(pair) != 2
            or not pair.issubset(methods)
            or _integer(test["epochs"], False) < 1
            or not isinstance(seeds, list)
            or not 1 <= len(seeds) <= 16
        ):
            raise ValueError
        names.add(test["name"])
        for seed in seeds:
            key = (pair, test["epochs"], _integer(seed, False))
            if key in contrasts:
                raise ValueError
            contrasts.add(key)
        for label in ("A", "B"):
            bounds = test[label]
            if not isinstance(bounds, list) or len(bounds) != 2:
                raise ValueError
            if _decimal(bounds[0], False) > _decimal(bounds[1], False):
                raise ValueError


def _history(
    path: str, plan: Row
) -> tuple[dict[Job, list[Run]], dict[tuple[str, int], tuple[int, int]], str, int]:
    """同一份字节解析结果和耗时。重复种子不可充当校准依据。"""
    raw = _read(path, {".csv", ".jsonl"})
    suffix = Path(path).suffix.lower()
    runs, digest = parse_log(raw, suffix, include_version=True)
    csv_mode = suffix == ".csv"
    stream = BytesIO(raw)
    if csv_mode:
        header = [
            k.strip() for k in next(csv.reader([next(stream).decode("utf-8-sig")]))
        ]
    records: dict[Job, list[Run]] = defaultdict(list)
    elapsed = {}
    for run, line in zip(runs, stream, strict=True):
        version = plan["methods"].get(run.method)
        if (
            not version
            or run.commit != version["commit"]
            or run.config_hash != version["config_hash"]
            or any(
                getattr(run, k) != plan[k]
                for k in ("dataset", "dataset_version", "split", "metric")
            )
        ):
            continue
        text = line.decode("utf-8-sig")
        extra = (
            dict(zip(header, next(csv.reader([text])), strict=True))
            if csv_mode
            else json.loads(text, parse_float=Decimal)
        )
        if (
            extra.get("device") != plan["device"]
            or str(extra.get("gpu_count")) != "1"
            or extra.get("status", "completed") not in ("completed", "success")
        ):
            continue
        job = (run.method, run.epochs, run.seed)
        records[job].append(run)
        value = extra.get("elapsed_seconds")
        if value is None or value == "":
            continue
        try:
            duration = _decimal(value, csv_mode)
            if duration <= 0:
                raise ValueError
        except (ValueError, InvalidOperation):
            raise ValueError(f"第 {run.line} 行单卡实测秒数无效。") from None
        elapsed[job] = int(duration.to_integral_value(rounding=ROUND_CEILING))
    times: dict[tuple[str, int], tuple[int, int]] = {}
    for job, cost in elapsed.items():
        if len(records[job]) == 1:
            times[job[:2]] = max(
                times.get(job[:2], (0, 0)), (cost, records[job][0].line)
            )
    return records, times, digest, len(runs) - sum(map(len, records.values()))


def _disjoint(test: Row) -> bool:
    """两个闭区间严格分离时，任一预测命中都能排除另一预测。"""
    return test["A"][1] < test["B"][0] or test["B"][1] < test["A"][0]


def _observed(
    test: Row, records: dict[Job, list[Run]], direction: str
) -> tuple[str, str]:
    r"""以预设种子的完整配对均值判断两个闭区间，判定前不舍入。

    .. math::
        D = \sum_i s(c_i-b_i),\quad s_{\max}=1,\ s_{\min}=-1,
        \quad nL_h\le D\le nU_h.
    """
    total = Decimal(0)
    pairs = []
    with localcontext() as ctx:
        ctx.prec = 256
        for seed in test["seeds"]:
            left, right = (
                records[test[side], test["epochs"], seed][0]
                for side in ("baseline", "candidate")
            )
            gain = (
                right.value - left.value
                if direction == "max"
                else left.value - right.value
            )
            pairs.append(f"{seed} 行{left.line}/{right.line} 改善{gain}")
            total += gain
        n = len(pairs)
        matches = "".join(
            key for key in "AB" if test[key][0] * n <= total <= test[key][1] * n
        )
        mean = format(total / n, ".12g")
    label = {"AB": "两者均相容", "A": "仅 A 相容", "B": "仅 B 相容", "": "均不相容"}
    return matches, f"平均改善 {mean} · {label[matches]} · " + "，".join(pairs)


def _design(test: Row) -> str:
    """同时显示可证伪区间、方向所依赖的方法顺序和预设种子。"""
    bounds = " / ".join(f"{k}[{test[k][0]}, {test[k][1]}]" for k in "AB")
    contrast = "区间分离" if _disjoint(test) else "区间重叠，不能保证区分"
    return (
        f"{test['name']} · {test['baseline']} → {test['candidate']} · "
        f"{test['epochs']} 轮 · 种子 {test['seeds']} · {test['role']} · "
        f"{bounds} · {contrast}"
    )


def _report(plan: Row, path: str, budget: int) -> list[str]:
    """先核对已完成结果，再在剩余任务中安排整组实验。"""
    records, times, digest, excluded = _history(path, plan)
    lines = [
        f"日志 SHA256 {digest}",
        f"有 {excluded} 条日志不符合条件、方法版本、单卡设备或完成状态，未使用。",
    ]
    designs = [
        {
            (test[side], test["epochs"], seed)
            for seed in test["seeds"]
            for side in ("baseline", "candidate")
        }
        for test in plan["tests"]
    ]
    scores = (
        records[job][0].value
        for jobs in designs
        if all(len(records.get(job, ())) == 1 for job in jobs)
        for job in jobs
    )
    if mixed_units(plan["metric"], scores):
        return [*lines, f"完整实验组{UNIT_WARNING}，暂停假设判断和预算推荐。"]
    possible = set("AB")
    options = []
    completed = 0
    seconds: dict[Job, int] = {}
    for test, jobs in zip(plan["tests"], designs, strict=True):
        lines.append(_design(test))
        if any(len(records.get(job, [])) > 1 for job in jobs):
            lines.append("重复记录待查，整组排除。")
            continue
        missing = frozenset(job for job in jobs if job not in records)
        if not missing:
            completed += 1
            matches, verdict = _observed(test, records, plan["direction"])
            possible.intersection_update(matches)
            lines.append(verdict)
            continue
        if test["A"] == test["B"] and test["role"] != "control":
            lines.append("预测相同且未指定为控制组，不用于区分解释。")
            continue
        unknown = sorted({job[:2] for job in missing if job[:2] not in times})
        if unknown:
            detail = "、".join(f"{name} {epochs}轮" for name, epochs in unknown)
            lines.append(f"耗时未知，暂缓 · {detail} · 先补同条件单卡计时。")
            continue
        for job in missing:
            seconds[job] = times[job[:2]][0]
        options.append(Option(test["name"], test["role"], _disjoint(test), missing))
        lines.append(f"单独补齐需 {sum(seconds[job] for job in missing)} 秒。")
    focus = "".join(sorted(possible)) or "control"
    lines.append(
        "可写结论：暂无完整配对组。优先区间分离的实验。"
        if not completed
        else {
            "AB": "可写结论：现有完整结果未区分 A、B。优先区间分离的实验。",
            "A": "可写结论：仅 A 与全部完整结果相容。同等区分数下先挑战 A。",
            "B": "可写结论：仅 B 与全部完整结果相容。同等区分数下先挑战 B。",
            "control": "可写结论：没有解释符合全部完整结果。优先检查控制组与预测设定。",
        }[focus]
    )
    chosen, cost = choose_experiments(options, seconds, budget, focus)
    lines.append(
        f"单卡串行估算 {cost}/{budget} 秒 · 余量 {budget - cost} 秒 · 共用任务只计一次"
    )
    lines.append("推荐组合：" + ("、".join(item.name for item in chosen) or "暂无"))
    for name, epochs, seed in sorted(set().union(*(item.missing for item in chosen))):
        duration, line = times[name, epochs]
        lines.append(
            f"补 {name} · {epochs} 轮 · 种子 {seed} · {duration} 秒（实测行 {line}）"
        )
    for item in options:
        if item not in chosen:
            lines.append(f"暂缓 {item.name} · 在当前预算和优先级下未选中")
    lines.extend(
        [
            "同设备和版本取完整单卡历史最大秒数向上取整，无法保证完工。共用对照不独立。",
            "仅核对预设配对均值，单种子无法估计波动。不能证明因果或显著性。",
            "请先核对被排除记录，勿用测试集调参。未启动训练。",
            "补齐后以同一方案摘要、更新的日志和剩余小时重算。",
        ]
    )
    return lines


def budget_report(args: list[str]) -> str:
    """核对预先声明的实验设计，或结合用户明确提供的日志规划单卡耗时。

    Parameters
    ----------
    args
        方案路径，或方案、日志、单卡小时与可选的原始方案 SHA256。
    """
    if len(args) not in {1, 3, 4}:
        raise ValueError(_USAGE)
    raw = _read(args[0], {".json"})
    digest = hashlib.sha256(raw).hexdigest()
    if len(args) == 4 and args[3].lower() != digest:
        raise ValueError("方案 SHA256 不一致，未读取实验日志。")
    try:
        plan = json.loads(
            raw.decode("utf-8-sig"),
            parse_float=Decimal,
            object_pairs_hook=_object,
            parse_constant=_reject_constant,
        )
        _check_strings(plan)
        _validate(plan)
    except (ValueError, TypeError, InvalidOperation, RecursionError):
        raise ValueError(
            "预设方案字段或区间无效，请核对方法版本、角色和重复种子。"
        ) from None
    lines = [
        f"方案 SHA256 {digest}",
        f"A · {plan['A']}\nB · {plan['B']}",
        f"{plan['dataset']} / {plan['dataset_version']} / {plan['split']} · "
        f"{plan['device']} · {plan['metric']} {plan['direction']} · 正改善表示更好",
    ]
    if len(args) == 1:
        lines.extend(_design(test) for test in plan["tests"])
        lines.append("请在查看结果前另行保留方案与摘要。未读取日志。")
    else:
        if not re.fullmatch(r"[0-9]{1,6}(?:\.[0-9]{1,6})?", args[2]):
            raise ValueError(_USAGE)
        lines.append(
            "方案摘要一致，不能证明登记时间。"
            if len(args) == 4
            else "未提供原始方案摘要，仅作探索。"
        )
        lines.extend(_report(plan, args[1], int(Decimal(args[2]) * 3600)))
    return "\n".join(lines)
