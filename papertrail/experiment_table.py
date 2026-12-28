"""按明确给出的实验条件核查 LaTeX 表格的单列，不执行或修改文稿。"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from decimal import ROUND_HALF_UP, Decimal, localcontext
from pathlib import Path

from papertrail.experiment_compare import sample_stats
from papertrail.experiment_inputs import ReviewInputs
from papertrail.experiment_log import Run, parse_log
from papertrail.experiment_units import UNIT_WARNING, mixed_units
from papertrail.latex_cells import TableCell, parse_row

TABLE_HELP = (
    "/experiment table 表格.tex 日志 行号列表 列号 数据集 划分 轮数 指标 "
    "种子列表 小数位 raw|percent|ratio\n"
    "示例：/experiment table examples/results.tex examples/paired_runs.csv "
    "3,4 2 synthetic validation 50 accuracy 1,2 2 raw\n"
    "首列为方法，行列均从 1 起。raw 不带百分号，percent 已是百分数，"
    "ratio 先乘 100。带 ± 的单元格按样本标准差核查。"
)


def _integers(value: str, limit: int, minimum: int) -> list[int]:
    """限定列表规模与整数范围，避免重复计算同一行或种子。"""
    parts = value.split(",")
    if len(parts) > limit or any(not re.fullmatch(r"-?[0-9]{1,19}", p) for p in parts):
        raise ValueError(TABLE_HELP)
    numbers = list(map(int, parts))
    if len(set(numbers)) != len(parts) or not all(
        minimum <= n < 2**63 for n in numbers
    ):
        raise ValueError("行号、种子或列号重复或超出范围。")
    return numbers


def _compare_cell(
    cell: TableCell,
    records: dict[int, list[Run]],
    seeds: list[int],
    digits: int,
    unit: str,
) -> tuple[str, list[str]]:
    """仅用指定种子的唯一记录复算，舍入一次后与已发表数值直接比较。"""
    notes = []
    errors = []
    selected = []
    if cell.percent != (unit != "raw"):
        errors.append("表格百分号与指定单位不一致")
    for seed in seeds:
        rows = records.get(seed, [])
        if not rows:
            errors.append(f"缺种子 {seed}")
        elif len(rows) > 1:
            lines = ",".join(str(r.line) for r in rows[:5])
            errors.append(f"种子 {seed} 重复 {len(rows)} 条，日志行 {lines}")
        else:
            row = rows[0]
            selected.append(row)
            notes.append(f"日志行 {row.line} · 种子 {seed} · {row.value}")
    extra = sorted(set(records) - set(seeds))
    if extra:
        notes.append(f"未纳入另外 {len(extra)} 个种子 · {extra[:10]}")
    if cell.spread is not None and len(seeds) < 2:
        errors.append("单种子无法估计样本标准差")
    versions = {row.version_key for row in selected}
    if len(versions) > 1:
        errors.append("数据集版本不一致或单侧缺失，不合并种子")
    elif versions:
        notes.append(f"数据集版本 {selected[0].version_key or '未知，需核实'}")
        if mixed_units(selected[0].metric, (row.value for row in selected)):
            errors.append(UNIT_WARNING)
    if errors:
        return "无法核对", errors + notes
    for attr, label in (("commit", "代码版本"), ("config_hash", "配置摘要")):
        labels = {getattr(row, attr) for row in selected}
        if "" in labels:
            notes.append(f"{label}不全")
        if len(labels - {""}) > 1:
            notes.append(f"跨种子的{label}有变化，需人工确认可比性")
    with localcontext() as context:
        context.prec = 512
        scale = 100 if unit == "ratio" else 1
        mean, sd = sample_stats([r.value * scale for r in selected])
        step = Decimal(1).scaleb(-digits)
        fields = [("均值", cell.mean, mean)]
        if cell.spread is not None:
            fields.append(("样本标准差", cell.spread, sd))
        matched = True
        for name, printed, value in fields:
            assert value is not None
            expected = value.quantize(step, rounding=ROUND_HALF_UP)
            matched &= printed == expected
            notes.append(f"{name} · 原表 {printed} · 复算 {expected}")
    return "数值一致" if matched else "数值不符", notes


def table_report(args: list[str], *, _inputs: ReviewInputs | None = None) -> str:
    """只读指定行和列，报告每个单元格的数值来源及无法复核的原因。

    Parameters
    ----------
    args : list[str]
        table 后的参数，依次为两个文件、行列、条件、种子、精度与单位。
    """
    if not args:
        return TABLE_HELP
    if len(args) != 11 or not all(x.strip() for x in args):
        raise ValueError(TABLE_HELP)
    tex, log, lines, col, dataset, split, epochs, metric, ids, places, unit = args
    if Path(tex).suffix.lower() != ".tex" or unit not in {"raw", "percent", "ratio"}:
        raise ValueError(TABLE_HELP)
    rows = _integers(lines, 32, 1)
    column = _integers(col, 1, 2)[0]
    count = _integers(epochs, 1, 1)[0]
    seeds = _integers(ids, 64, -(2**63))
    digits = _integers(places, 1, 0)[0]
    if digits > 12:
        raise ValueError("小数位应在 0 到 12 之间。")
    inputs = _inputs or ReviewInputs()
    tex_path, log_path = Path(tex).absolute(), Path(log).absolute()
    if log_path.suffix.lower() not in {".csv", ".jsonl"}:
        raise ValueError("第 1 行：仅支持 CSV 或 JSONL 文件。")
    raw, table_digest = inputs.read(tex_path.parent, tex_path)
    try:
        text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeDecodeError:
        raise ValueError("表格文件需采用 UTF-8 编码。") from None
    selected = set(rows)
    source = {i: line for i, line in enumerate(text.split("\n"), 1) if i in selected}
    log_data, _ = inputs.read(log_path.parent, log_path)
    runs, digest = parse_log(log_data, log_path.suffix.lower())
    records: dict[str, dict[int, list[Run]]] = defaultdict(lambda: defaultdict(list))
    for run in runs:
        if (run.dataset, run.split, run.epochs, run.metric) == (
            dataset,
            split,
            count,
            metric,
        ):
            records[run.method][run.seed].append(run)
    results: Counter[str] = Counter()
    by_version: dict[str, list[Decimal]] = defaultdict(list)
    details = []
    for index in rows:
        location = f"原表行 {index} 列 {column}"
        try:
            cell = parse_row(source.get(index, ""), column)
        except ValueError:
            results["无法核对"] += 1
            details.append(f"{location} · 无法核对 · 行列不存在或格式不支持")
            continue
        status, notes = _compare_cell(cell, records[cell.method], seeds, digits, unit)
        if status != "无法核对":
            for seed in seeds:
                run = records[cell.method][seed][0]
                by_version[run.version_key].append(run.value)
        results[status] += 1
        details.append(f"{location} · {cell.method} · {status}")
        details.extend("  " + note for note in notes)
    warnings = [
        f"数据集版本 {version or '未知'} · {UNIT_WARNING}。"
        "仅列单元格复算，不可跨方法比较。"
        for version, values in by_version.items()
        if mixed_units(metric, values)
    ]
    report = "\n".join(
        [
            f"表格核查 · {dataset} / {split} / {count} 轮 / {metric} · 单位 {unit}",
            f"种子 {ids} · 四舍五入到 {digits} 位 · 仅核查指定单元格",
            f"原表 SHA256 {table_digest}",
            f"日志 SHA256 {digest}",
            f"数值一致 {results['数值一致']} · 数值不符 {results['数值不符']} "
            f"· 无法核对 {results['无法核对']}",
            "条件和单位由使用者指定，未验证表头、配置内容或训练过程。",
            *warnings,
            *details,
        ]
    )
    if _inputs is None:
        inputs.verify()
    return report
