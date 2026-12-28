"""在同一种子的完整配对中检查改善方向是否随条件改变。"""

from collections import defaultdict

from papertrail.experiment_compare import Comparison, Pair
from papertrail.experiment_units import UNIT_WARNING, mixed_units


def _describe(pair: Pair, axis: str) -> str:
    """保留条件、方向化差值以及两条原始日志行号。"""
    run = pair.baseline
    condition = f"{run.epochs} 轮" if axis == "轮数" else run.split
    return f"{condition} 改善 {pair.gain}（行 {run.line}/{pair.candidate.line}）"


def sensitivity(groups: list[Comparison], axis: str) -> list[str]:
    r"""固定数据集、种子及另一个条件，寻找严格跨零的配对差值。

    Parameters
    ----------
    groups : list[Comparison]
        同一方法对、指标及方向下的条件分组。
    axis : str
        轮数或划分。仅有一个有效条件的种子不参与判断。

    Notes
    -----
    .. math::
        \min_j d_{ij}<0<\max_j d_{ij}
    """
    if axis not in {"轮数", "划分"}:
        raise ValueError("请指定轮数或划分。")
    buckets: dict[tuple[str, str, int, str], list[Pair]] = defaultdict(list)
    for group in groups:
        fixed = group.split if axis == "轮数" else f"{group.epochs} 轮"
        for pair in group.pairs:
            key = (group.dataset, pair.baseline.version_key, pair.baseline.seed, fixed)
            buckets[key].append(pair)
    eligible = reversed_count = drift = unknown = blocked = 0
    examples = []
    for (dataset, version, seed, fixed), pairs in buckets.items():
        if len(pairs) < 2:
            continue
        if mixed_units(
            pairs[0].baseline.metric,
            (r.value for p in pairs for r in (p.baseline, p.candidate)),
        ):
            blocked += 1
            continue
        eligible += 1
        metadata = [
            {getattr(getattr(pair, side), field) for pair in pairs}
            for side in ("baseline", "candidate")
            for field in ("commit", "config_hash")
        ]
        changed = any(len(values - {""}) > 1 for values in metadata)
        missing = any("" in values for values in metadata)
        drift += int(changed)
        unknown += int(missing)
        low = min(pairs, key=lambda pair: pair.gain)
        high = max(pairs, key=lambda pair: pair.gain)
        if not low.gain < 0 < high.gain:
            continue
        reversed_count += 1
        if len(examples) < 3:
            notes = []
            if changed:
                notes.append("代码或配置也有变化")
            if missing:
                notes.append("版本信息不全")
            examples.append(
                " · ".join(
                    [
                        f"{axis}反转示例",
                        dataset,
                        f"数据集版本 {version or '未知'}",
                        fixed,
                        f"种子 {seed}",
                        _describe(low, axis),
                        _describe(high, axis),
                        *notes,
                    ]
                )
            )
    note = f"跨条件排除 {blocked} 组，{UNIT_WARNING}。" if blocked else ""
    if not eligible and blocked:
        return [f"{axis}敏感性 · 无法判断。{note}"]
    if not eligible:
        return [f"{axis}敏感性 · 无法判断，同种子没有两个条件的完整配对。"]
    return [
        f"{axis}敏感性 · 可比 {eligible} 组，改善方向反转 {reversed_count} 组，"
        f"版本或配置变化 {drift} 组，信息不全 {unknown} 组。"
        f"另有 {len(buckets) - eligible - blocked} 组只有一个有效条件。{note}",
        *examples,
    ]
