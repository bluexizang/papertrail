"""两份本机分类计数的条件核查、误差分解和可选像素定位。"""

from __future__ import annotations

import hashlib
import heapq
import json
import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from papertrail.experiment_budget import _read
from papertrail.experiment_log import _object, _reject_constant

_USAGE = '用法：/experiment confusion "基线.json" "候选.json"'
_FIELDS = {"dataset", "dataset_version", "split", "seed", "labels", "matrix"}
_UNKNOWN = {
    "unknown",
    "none",
    "n/a",
    "na",
    "null",
    "unspecified",
    "未知",
    "不详",
    "未指定",
    "无",
    "-",
    "?",
}
Grid = list[list[str | None]]


@dataclass(frozen=True)
class _Run:
    """以类别名索引两个轴，行是真值，列是预测。"""

    settings: tuple[str, str, str, int]
    labels: list[str]
    counts: dict[str, dict[str, int]]
    support: dict[str, int]
    truth: Grid | None
    prediction: Grid | None
    digest: str


def _paths(argument: str) -> tuple[str, str]:
    """保留 Windows 反斜线，不做变量或通配符扩展。"""
    if (
        not isinstance(argument, str)
        or len(argument) > 4096
        or not argument.isprintable()
    ):
        raise ValueError(_USAGE)
    token = r'"[^"]+"|[^\s"]+'
    match = re.fullmatch(rf" *({token}) +({token}) *", argument)
    if not match:
        raise ValueError(_USAGE)
    a, b = (s.strip('"') for s in match.groups())
    for value in (a, b):
        if (
            value.startswith(("\\", "//"))
            or re.search(r"[<>*?|]", value)
            or ":" in re.sub(r"^[A-Za-z]:[\\/]", "", value)
        ):
            raise ValueError("仅支持显式本机 JSON 路径。")
    return a, b


def _number(value: str) -> int:
    """在转换整数前拒绝超长字面量。"""
    if len(value) > 19 or value.startswith("-"):
        raise ValueError
    return int(value)


def _name(value: Any) -> str:
    """限定可回显名称，拒绝占位版本和不可见分隔符。"""
    if (
        not isinstance(value, str)
        or not 1 <= len(value) <= 48
        or value.strip() != value
        or not value.isprintable()
        or unicodedata.normalize("NFKC", value).casefold() in _UNKNOWN
        or any(c in value for c in "[]|→")
    ):
        raise ValueError("数据集、版本、划分和类名需提供明确的可打印名称。")
    return value


def _maps(truth: Grid, pred: Grid, labels: list[str], matrix: list[list[int]]) -> None:
    """逐像素复算，忽略位要求两图同时为空。"""
    index = {name: i for i, name in enumerate(labels)}
    n = len(index)
    check = [[0] * n for _ in range(n)]
    if (
        not isinstance(truth, list)
        or not isinstance(pred, list)
        or not 1 <= len(truth) == len(pred) <= 4096
        or not isinstance(truth[0], list)
    ):
        raise ValueError("分类图须为同形的二维数组。")
    width = len(truth[0])
    if not 1 <= width <= 4096 or width * len(truth) > 262144:
        raise ValueError("分类图尺寸超出范围。")
    for actual, guesses in zip(truth, pred):
        if not all(
            isinstance(line, list) and len(line) == width for line in (actual, guesses)
        ):
            raise ValueError("分类图各行长度必须一致。")
        for a, b in zip(actual, guesses):
            if a is None and b is None:
                continue
            if not all(isinstance(label, str) and label in index for label in (a, b)):
                raise ValueError("分类图存在未知类或忽略位置不一致。")
            check[index[a]][index[b]] += 1
    if matrix != check:
        raise ValueError("分类图重算计数与混淆矩阵不符。")


def _load(name: str) -> _Run:
    """读取上限 8 MiB，仅解码 UTF-8 JSON。"""
    raw = _read(name, {".json"})
    try:
        obj = json.loads(
            raw.decode("utf-8-sig"),
            object_pairs_hook=_object,
            parse_constant=_reject_constant,
            parse_float=_reject_constant,
            parse_int=_number,
        )
    except (ValueError, RecursionError, OverflowError):
        raise ValueError("JSON 非法、字段重复或含非整数及越界数字。") from None
    if not isinstance(obj, dict) or set(obj) not in (
        _FIELDS,
        _FIELDS | {"truth", "prediction"},
    ):
        raise ValueError(
            "必填 dataset、dataset_version、split、seed、labels、matrix；"
            "可选 truth 与 prediction 须成对提供，不接收其他字段。"
        )
    seed = obj["seed"]
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed 须为非负 63 位范围内的整数。")
    settings = (
        _name(obj["dataset"]),
        _name(obj["dataset_version"]),
        _name(obj["split"]),
        seed,
    )
    labels = obj["labels"]
    if not isinstance(labels, list) or not 2 <= len(labels) <= 64:
        raise ValueError("labels 须列出 2 至 64 个类别。")
    labels = [_name(v) for v in labels]
    n = len(labels)
    if len({unicodedata.normalize("NFKC", v).casefold() for v in labels}) != n:
        raise ValueError("类别名称重复或存在混淆。")
    matrix = obj["matrix"]
    if (
        not isinstance(matrix, list)
        or len(matrix) != n
        or not all(
            isinstance(row, list)
            and len(row) == n
            and all(type(k) is int and 0 <= k < 2**63 for k in row)
            for row in matrix
        )
    ):
        raise ValueError("matrix 必须是按类别排列的非负整数方阵。")
    if "truth" in obj:
        _maps(obj["truth"], obj["prediction"], labels, matrix)
    return _Run(
        settings,
        labels,
        {k: dict(zip(labels, row)) for k, row in zip(labels, matrix)},
        {k: sum(row) for k, row in zip(labels, matrix)},
        obj.get("truth"),
        obj.get("prediction"),
        hashlib.sha256(raw).hexdigest(),
    )


def _regions(cells: set[tuple[int, int]]) -> Iterator[tuple[int, int, int, int, int]]:
    """按四邻域迭代提取退化连通块，返回面积与一基包围盒。"""
    while cells:
        y, x = cells.pop()
        top = bottom = y
        left = right = x
        todo = [(y, x)]
        size = 0
        while todo:
            y, x = todo.pop()
            top, bottom = min(y, top), max(y, bottom)
            left, right = min(x, left), max(x, right)
            size += 1
            for point in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if point in cells:
                    cells.remove(point)
                    todo.append(point)
        yield size, top, left, bottom, right


def _locations(a: _Run, b: _Run) -> list[str]:
    """真值对齐后区分正确转错、错误转对与始终错误。"""
    if a.truth is None or b.truth is None:
        return ["未提供两份完整分类图，无法确认逐样本配对或定位退化区域。"]
    assert a.prediction is not None and b.prediction is not None
    cells = set()
    recovered = 0
    for y, row in enumerate(a.truth):
        for x, value in enumerate(row):
            if value is None:
                continue
            was = a.prediction[y][x] == value
            now = b.prediction[y][x] == value
            if was and not now:
                cells.add((y + 1, x + 1))
            elif now and not was:
                recovered += 1
    lines = [f"真值及忽略位置逐像素相同。由对转错 {len(cells)}，由错转对 {recovered}。"]
    for size, y, x, end_y, end_x in heapq.nsmallest(
        3, _regions(cells), key=lambda v: (-v[0], *v[1:])
    ):
        lines.append(
            f"退化四连通区 {size} 像素，包围盒（从 1 起）"
            f"行 {y}–{end_y}，列 {x}–{end_x}。"
        )
    return lines


def _change(a: Fraction, b: Fraction) -> str:
    """先精确求差再格式化，避免极小变化显示成完全相同。"""
    delta = 100 * (b - a)
    shown = f"{float(delta):+.4f}"
    if delta and abs(delta) < Fraction(1, 10000):
        shown = f"{float(delta):+.3e}"
    return f"{float(100 * a):.4f}% → {float(100 * b):.4f}%（{shown} 个百分点）"


def confusion_report(argument: str, *, for_export: bool = False) -> str:
    r"""核对条件后按真实类别与预测类别分解两份结果。

    Parameters
    ----------
    argument : str
        基线与候选两个本机 JSON 路径。含空格时用双引号。
    for_export : bool
        导出预览和写入阶段须获得有效且可比的指标。

    Returns
    -------
    str
        条件冲突仅列原因。条件一致时返回描述统计，不作显著性推断。

    Raises
    ------
    ValueError
        输入不合法、不可读、分类图与矩阵不符，或尝试导出不可比的结果。

    Notes
    -----
    .. math::
        n_i=\sum_j C_{ij},\quad I=\{i:n_i>0\},\quad
        OA=\frac{\sum_i C_{ii}}{\sum_i n_i},\quad
        AA=\frac{1}{|I|}\sum_{i\in I}\frac{C_{ii}}{n_i}.
    """
    first, second = _paths(argument)
    a, b = _load(first), _load(second)
    lines = [
        "混淆矩阵诊断 · 真实行，预测列",
        f"基线 SHA256 {a.digest}",
        f"候选 SHA256 {b.digest}",
    ]
    conflicts = [
        k
        for k, u, v in zip(
            ("数据集", "数据版本", "划分", "种子"), a.settings, b.settings
        )
        if u != v
    ]
    if set(a.labels) != set(b.labels):
        conflicts.append("类别集合")
    elif a.support != b.support:
        conflicts.append("各类真值支持数")
    if a.truth is not None and b.truth is not None and a.truth != b.truth:
        conflicts.append("真值图或忽略位置")
    if conflicts:
        reason = "不可直接比较，以下条件不同：" + "、".join(conflicts) + "。"
        if for_export:
            raise ValueError(reason + "未导出。")
        return "\n".join([*lines, reason])
    dataset, version, split, seed = a.settings
    total = sum(a.support.values())
    labels = [k for k in a.labels if a.support[k]]
    lines.append(
        f"共同声明 {dataset} / {version} / {split} / seed {seed}，支持数一致。"
        f"总样本 {total}，有样本类 {len(labels)}/{len(a.labels)}。"
    )
    if not total:
        reason = "无有效真值样本，OA、AA 和所有类别召回率未定义，不比较。"
        if for_export:
            raise ValueError(reason + "未导出。")
        return "\n".join([*lines, reason])
    if a.labels != b.labels:
        lines.append("类别顺序不同，已按名称对齐行与列。")

    def metrics(run: _Run) -> tuple[Fraction, Fraction]:
        hits = sum(run.counts[k][k] for k in labels)
        macro = sum(
            (Fraction(run.counts[k][k], run.support[k]) for k in labels), Fraction()
        )
        return Fraction(hits, total), macro / len(labels)

    oa, aa = metrics(a)
    ob, ab = metrics(b)
    lines.extend(
        [
            f"OA {_change(oa, ob)}",
            f"AA {_change(aa, ab)}（仅有样本类）",
            "逐类召回率 · 基线 → 候选，差值为候选减基线",
        ]
    )
    for k in a.labels:
        n = a.support[k]
        if not n:
            lines.append(f"{k} · 支持 0，未定义，排除于 AA。")
            continue
        x, y = a.counts[k][k], b.counts[k][k]
        state = "退化" if y < x else "改善" if y > x else "持平"
        lines.append(
            f"{k} · 支持 {n} · {state} {_change(Fraction(x, n), Fraction(y, n))}"
        )
    errors = [
        (b.counts[k][j] - a.counts[k][j], k, j)
        for k in labels
        for j in a.labels
        if k != j and b.counts[k][j] != a.counts[k][j]
    ]
    lines.append(f"误判方向变化 {len(errors)} 项，按计数变化绝对值最多列 8 项。")
    for delta, k, j in sorted(errors, key=lambda v: (-abs(v[0]), -v[0], v[1:]))[:8]:
        lines.append(
            f"真实 {k} → 预测 {j}，{a.counts[k][j]} → {b.counts[k][j]}（{delta:+d}）"
        )
    lines.extend(_locations(a, b))
    lines.append("仅作单次描述。数据身份与空间配准依赖提供者，不推断原因或显著性。")
    return "\n".join(lines)
