"""隔离数据集、划分和训练轮数，核查方法之间的配对差异。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, localcontext

from papertrail.experiment_log import Run
from papertrail.experiment_units import UNIT_WARNING, mixed_units


@dataclass(frozen=True)
class Pair:
    """同一设置和种子下唯一的两条实验记录。"""

    baseline: Run
    candidate: Run
    gain: Decimal


@dataclass(frozen=True)
class Comparison:
    """同一组实验条件的有效配对、排除原因和描述统计。"""

    dataset: str
    split: str
    epochs: int
    pairs: tuple[Pair, ...]
    excluded: tuple[str, ...]
    mean: Decimal | None
    sample_sd: Decimal | None
    warnings: tuple[str, ...]
    dataset_version: str = ""


def sample_stats(values: list[Decimal]) -> tuple[Decimal | None, Decimal | None]:
    r"""计算样本均值与样本标准差，仅一个值时不估计离散度。

    .. math::
        \bar d = \frac{1}{n}\sum_i d_i,\quad
        s_d = \sqrt{\frac{1}{n-1}\sum_i(d_i-\bar d)^2}.
    """
    if not values:
        return None, None
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, None
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return mean, variance.sqrt()


def _line_list(rows: list[Run]) -> str:
    """只显示有限个原始行号，避免大量重复记录淹没诊断。"""
    return ",".join(str(r.line) for r in rows[:5]) + ("…" if len(rows) > 5 else "")


def compare_runs(
    runs: list[Run], baseline: str, candidate: str, metric: str, direction: str
) -> list[Comparison]:
    r"""按条件分组，拒绝以重复行、跨种子或跨轮数记录凑对。

    Parameters
    ----------
    runs : list[Run]
        同一输入日志中的记录。
    baseline, candidate : str
        按原始名称精确选取的基线与候选方法。
    metric, direction : str
        指标及优化方向。max 越大越好，min 越小越好。

    Notes
    -----
    .. math::
        d_i = s (c_i-b_i),\quad s_{\max}=1,\quad s_{\min}=-1.
    """
    if baseline == candidate or direction not in {"min", "max"}:
        raise ValueError("请指定两个不同的方法，指标方向填 max 或 min。")
    methods = (baseline, candidate)
    groups: dict[tuple[str, str, str, int], dict[int, dict[str, list[Run]]]] = {}
    versions: dict[tuple[str, str], set[str]] = defaultdict(set)
    splits: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    epochs: dict[tuple[str, str, str, str], set[int]] = defaultdict(set)
    present = set()
    for run in runs:
        if run.metric != metric or run.method not in methods:
            continue
        present.add(run.method)
        version = run.version_key
        versions[run.dataset, run.method].add(version)
        key = (run.dataset, version, run.split, run.epochs)
        by_seed = groups.setdefault(key, {})
        by_seed.setdefault(run.seed, {}).setdefault(run.method, []).append(run)
        splits[run.dataset, version, run.method].add(run.split)
        epochs[run.dataset, version, run.split, run.method].add(run.epochs)
    if present != set(methods):
        raise ValueError("指定指标下缺少基线或候选记录，请检查名称及大小写。")
    mismatched = {
        dataset
        for dataset, method in list(versions)
        if method == baseline
        and (dataset, candidate) in versions
        and versions[dataset, baseline] != versions[dataset, candidate]
    }
    results = []
    for (dataset, version, split, count), seeds in sorted(groups.items()):
        pairs = []
        excluded = []
        warnings = []
        left_versions = versions[dataset, baseline]
        right_versions = versions[dataset, candidate]
        if dataset in mismatched:
            warnings.append("数据集版本不一致或单侧缺失，未跨版本配对")
        if not version:
            warnings.append("数据集版本未知，仅在双方均未知时配对，需核实版本")
        left_splits = splits[dataset, version, baseline]
        right_splits = splits[dataset, version, candidate]
        if left_splits != right_splits and (
            not left_versions or not right_versions or (left_splits and right_splits)
        ):
            warnings.append("数据集覆盖或划分不一致，未跨划分配对")
        left_counts = epochs[dataset, version, split, baseline]
        right_counts = epochs[dataset, version, split, candidate]
        if left_counts and right_counts and left_counts != right_counts:
            warnings.append("训练轮数覆盖不一致，未跨轮数配对")
        complete = []
        for seed, records in sorted(seeds.items()):
            errors = []
            for method in methods:
                rows = records.get(method, [])
                if not rows:
                    errors.append(f"缺少 {method}")
                elif len(rows) > 1:
                    errors.append(
                        f"{method} 重复 {len(rows)} 条，行 {_line_list(rows)}"
                    )
            if errors:
                origins = "、".join(
                    f"{m} 行 {_line_list(rows)}"
                    for m, rows in records.items()
                    if len(rows) == 1
                )
                if origins:
                    errors.append(origins)
                excluded.append(f"种子 {seed} · " + "；".join(errors))
                continue
            complete.append((records[baseline][0], records[candidate][0]))
        if mixed_units(metric, (r.value for pair in complete for r in pair)):
            warnings.append(UNIT_WARNING)
            excluded.extend(
                f"种子 {a.seed} · 组内单位待核 · {a.value}（行 {a.line}）"
                f" → {b.value}（行 {b.line}）"
                for a, b in complete
            )
            complete.clear()
        for left, right in complete:
            with localcontext() as ctx:
                ctx.prec = 256
                gain = (
                    right.value - left.value
                    if direction == "max"
                    else left.value - right.value
                )
            pairs.append(Pair(left, right, gain))
        for side, name in (("baseline", baseline), ("candidate", candidate)):
            for field, label in (("commit", "代码版本"), ("config_hash", "配置摘要")):
                values = {getattr(getattr(p, side), field) for p in pairs}
                if "" in values:
                    warnings.append(f"{name} 缺少{label}")
                if len(values - {""}) > 1:
                    warnings.append(f"{name} 跨种子的{label}不一致，可能存在混杂")
        with localcontext() as ctx:
            ctx.prec = 256
            mean, sd = sample_stats([pair.gain for pair in pairs])
        results.append(
            Comparison(
                dataset,
                split,
                count,
                tuple(pairs),
                tuple(excluded),
                mean,
                sd,
                tuple(warnings),
                version,
            )
        )
    return results
