"""按缺项和轮数上限补齐配对，或按单卡实测耗时安排预设实验。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

from papertrail.experiment_log import Run

Job = tuple[str, int, int]  # 方法、轮数、种子；数据和设备由同一方案限定。


@dataclass(frozen=True)
class Option:
    """一个必须整体完成的实验，可能与其他实验共用训练任务。"""

    name: str
    role: str
    disjoint: bool
    missing: frozenset[Job]


def choose_experiments(
    options: list[Option], seconds: dict[Job, int], budget: int, focus: str
) -> tuple[tuple[Option, ...], int]:
    r"""枚举所有能完整做完的组合，共用训练只计一次。

    Parameters
    ----------
    options
        至多 12 个已有时间依据且无重复记录的待完成实验。
    seconds, budget
        每个待补任务的整数秒估计和单卡串行总秒数上限。
    focus
        矛盾时优先控制检查。其余场景先最大化区间分离的实验数，再优先
        挑战当前仍相容的解释，最后比较覆盖数、耗时和方案中的先后顺序。

    Notes
    -----
    .. math::
        C(S) = \sum_{j \in \cup_{i \in S} J_i} t_j \leq B.
    """
    if len(options) > 12 or budget < 0 or any(v <= 0 for v in seconds.values()):
        raise ValueError("实验数量或单卡时间无效。")
    best: tuple[Option, ...] = ()
    score = (0, 0, 0, 0)
    for size in range(1, len(options) + 1):
        for subset in combinations(options, size):
            jobs = set().union(*(item.missing for item in subset))
            cost = sum(seconds[job] for job in jobs)
            if cost > budget:
                continue
            distinct = sum(item.disjoint for item in subset)
            priority = sum(item.role == focus for item in subset)
            order = (priority, distinct) if focus == "control" else (distinct, priority)
            rank = (*order, size, -cost)
            if rank > score:
                best, score = subset, rank
    return best, -score[-1]


@dataclass(frozen=True)
class Repair:
    """补齐一个配对所需的方法和现有对照记录。"""

    missing: str
    observed: Run
    other_epochs: tuple[int, ...]


def repair_plan(
    runs: list[Run], baseline: str, candidate: str, metric: str, budget: int
) -> tuple[list[str], list[str]]:
    """按整次从头运行所需轮数升序列出单侧缺失项，不按结果挑选。

    Parameters
    ----------
    runs : list[Run]
        从同一文件读取的实验行。
    baseline, candidate : str
        待比较的两个方法。
    metric : str
        限定用于识别缺项的指标。
    budget : int
        非负的总训练轮数上限，不是 GPU 时间。

    Returns
    -------
    tuple[list[str], list[str]]
        总览和逐项操作建议。不会创建或提交实验任务。
    """
    if budget < 0 or baseline == candidate:
        raise ValueError("请指定两个不同的方法和非负轮数预算。")
    by_condition: dict[tuple[str, str, str, int], dict[int, dict[str, list[Run]]]] = {}
    methods = (baseline, candidate)
    found = set()
    for run in runs:
        if run.method not in methods or run.metric != metric:
            continue
        found.add(run.method)
        key = (run.dataset, run.version_key, run.split, run.seed)
        settings = by_condition.setdefault(key, {})
        settings.setdefault(run.epochs, {}).setdefault(run.method, []).append(run)
    if found != set(methods):
        raise ValueError("指定指标下缺少基线或候选记录。")
    repairs = []
    blocked = []
    for (dataset, version, split, seed), settings in sorted(by_condition.items()):
        known: dict[str, list[int]] = defaultdict(list)
        for epochs, records in sorted(settings.items()):
            for method, rows in records.items():
                if len(rows) == 1:
                    known[method].append(epochs)
        for epochs, records in sorted(settings.items()):
            if any(len(rows) != 1 for rows in records.values()):
                blocked.append(
                    f"先核对重复记录 · {dataset} / {split} / 种子 {seed} / {epochs} 轮"
                    f" / 数据集版本 {version or '未知'}"
                )
            elif len(records) == 1:
                missing = candidate if baseline in records else baseline
                observed = next(iter(records.values()))[0]
                repairs.append(Repair(missing, observed, tuple(known[missing][:3])))
    repairs.sort(
        key=lambda r: (
            r.observed.epochs,
            r.observed.dataset,
            r.observed.version_key,
            r.observed.split,
            r.observed.seed,
        )
    )
    spent = selected = 0
    lines = []
    for repair in repairs:
        run = repair.observed
        fits = spent + run.epochs <= budget
        if fits:
            selected += 1
            spent += run.epochs
        label = "预算内" if fits else "暂缓"
        reason = "优先核查缺失日志、种子和划分"
        if repair.other_epochs:
            values = "、".join(map(str, repair.other_epochs))
            reason = f"另一方法已有 {values} 轮，需排除训练时长影响"
        lines.append(
            f"{label} · {run.dataset} / {run.split} / 种子 {run.seed} / "
            f"{run.epochs} 轮 · 补 {repair.missing} 对照 {run.method}（行 {run.line}）"
            f" · 数据集版本 {run.version_key or '未知'} · {reason}"
        )
    header = [
        f"可补 {len(repairs)} 对 · 预算内 {selected} 对 · 估算 {spent}/{budget} 轮 "
        f"· 重复待查 {len(blocked)} 组",
        "按从头运行的轮数升序安排，不根据分数选种子。轮数不等于实际算力。",
        "先检查已有权重、日志与配置；划分是评估条件，禁止用测试集训练或调参。",
        "仅供规划，没有启动训练。补齐后仍应报告全部种子和缺失原因。",
    ]
    if any(not version for _, version, _, _ in by_condition):
        header.append("数据集版本未知的记录仅与未知组对齐，先核实实际版本再补实验。")
    return header, lines + blocked or [
        "现有日志中未发现单侧缺项，未检查双方均缺的种子。"
    ]
