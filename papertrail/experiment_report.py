"""本地实验结果对照入口，不向会话或模型写入日志内容。"""

from __future__ import annotations

import hashlib
import shlex
from collections.abc import Iterator
from decimal import Decimal
from itertools import islice
from pathlib import Path

from papertrail.experiment_compare import Comparison, compare_runs
from papertrail.experiment_inputs import ReviewInputs
from papertrail.experiment_lab import selection_report
from papertrail.experiment_log import Run, read_log
from papertrail.experiment_plan import repair_plan
from papertrail.experiment_provenance import verify_run
from papertrail.experiment_sensitivity import sensitivity
from papertrail.experiment_table import table_report
from papertrail.latex_review import latex_report
from papertrail.local_export import literal, write_markdown

_PAGE = 36
_HELP = (
    '用法：/experiment "文件路径" 基线方法 候选方法 指标 max或min [页码]\n'
    "CSV 或 JSONL 必填 method,dataset,split,seed,epochs,metric,value，"
    "可选 dataset_version,commit,config_hash。仅同版本或双方均未知时配对。\n"
    "合成小实验：/experiment lab selection 16 100 42\n"
    "对照论文与训练代码，试用 /experiment code demo，查看用法 /experiment code\n"
    "试用：/experiment examples/paired_runs.csv base trial accuracy max\n"
    "补实验：/experiment examples/paired_runs.csv base trial accuracy max plan 100\n"
    "单卡决策：/experiment budget 方案.json [日志.csv或jsonl 单卡小时 [方案SHA256]]\n"
    '分类诊断：/experiment confusion "基线.json" "候选.json"\n'
    "来源核验：/experiment verify 日志路径 行号 仓库根目录 配置路径 [日志SHA256]\n"
    "表格核查：/experiment table 查看用法与示例\n"
    "引用和环境：/experiment latex 文件.tex\n"
    "跨稿主张和日志：/experiment manuscript 查看参数及示例\n"
    "导出报告：/experiment export 后接原命令参数，先预览再确认"
)


def experiment_command(argument: str, folder: Path, thread: str) -> str:
    """预览或确认导出当前一页报告。确认时重新计算并核对内容。"""
    fields = argument.split(maxsplit=1)
    if not fields or fields[0] not in {"export", "export-save"}:
        return experiment_report(argument)
    save = fields[0] == "export-save"
    args = argument.split(maxsplit=2 if save else 1)
    if len(args) != (3 if save else 2):
        raise ValueError(_HELP)
    command = args[-1].strip()
    inputs = ReviewInputs()
    report = experiment_report(command, for_export=True, _inputs=inputs)
    if report == _HELP or report.startswith(
        ("/experiment table ", "/experiment code ", "/experiment manuscript ")
    ):
        raise ValueError("请指定要导出的实际报告。")
    rows = report.splitlines()
    if rows[-1].startswith("/experiment "):
        rows[-1] = "后续页未包含，请回到终端继续查看。"
    body = literal("\n".join(rows))
    text = (
        "# 实验与文稿核查记录\n\n"
        "仅保留本次报告页。提交、文件或数值可定位，不代表实验结论已经确认。\n\n"
        + body
        + "\n"
    )
    data = text.encode("utf8")
    digest = hashlib.sha256(data).hexdigest()
    key = f"{thread}\0{command}\0{digest}" + inputs.token_suffix()
    token = hashlib.sha256(key.encode()).hexdigest()[:16]
    name = f"report-{digest[:16]}.md"
    inputs.verify()
    if not save:
        return (
            f"{text}\n本地预览，未保存 · {name}\n"
            f"/experiment export-save {token} {command}"
        )
    if args[1] != token:
        raise ValueError("会话、命令或报告已变化，请重新预览。")
    return write_markdown(folder, name, data)


def _run(run: Run) -> str:
    """标出原始值和行号，有版本信息时一并展示。"""
    metadata = [v for v in (run.commit, run.config_hash) if v]
    suffix = (
        f" [{run.commit or '未知'}/{run.config_hash or '未知'}]" if metadata else ""
    )
    return f"{run.value}（行 {run.line}）{suffix}"


def _number(value: Decimal | None) -> str:
    """仅对显示值做舍入，单对实验不显示伪造的零标准差。"""
    return "不可估计" if value is None else format(value, ".10g")


def _details(groups: list[Comparison]) -> Iterator[str]:
    """按组输出描述统计及原始行号，每行保留所属条件以便翻页。"""
    for group in groups:
        name = f"{group.dataset} / {group.split} / {group.epochs} 轮"
        name += f" / 数据集版本 {group.dataset_version or '未知'}"
        n = len(group.pairs)
        title = f"{name} · 配对 {n} · 排除 {len(group.excluded)} 个种子"
        if n:
            note = "仅完整配对的" if group.excluded else "组内"
            yield (
                f"{title} · {note}平均改善 {_number(group.mean)} "
                f"· 差值样本标准差 {_number(group.sample_sd)}"
            )
        else:
            yield title + " · 无可比记录"
        for warning in group.warnings:
            yield f"{name} · 提示 · {warning}"
        for pair in group.pairs:
            yield (
                f"{name} · 种子 {pair.baseline.seed} · {_run(pair.baseline)} → "
                f"{_run(pair.candidate)} · 改善 {pair.gain}"
            )
        for reason in group.excluded:
            yield f"{name} · 排除 · {reason}"


def experiment_report(
    argument: str, *, for_export: bool = False, _inputs: ReviewInputs | None = None
) -> str:
    """只读用户明确指定的日志，按页返回同条件配对结果。

    Parameters
    ----------
    argument : str
        去掉 /experiment 命令前缀的参数，带空格路径使用双引号。
    for_export : bool
        混淆矩阵导出只接受有有效样本且条件一致的比较。
    """
    if not argument.strip():
        return _HELP
    command, *rest = argument.split(maxsplit=1)
    if command == "confusion":
        from papertrail.experiment_confusion import confusion_report

        return confusion_report(rest[0] if rest else "", for_export=for_export)
    tokens = shlex.split(argument, posix=False)
    values = [t[1:-1] if t[0] in {"'", '"'} and t[-1] == t[0] else t for t in tokens]
    if values[0] == "manuscript":
        from papertrail.manuscript_review import manuscript_report

        return manuscript_report(values[1:], _inputs=_inputs)
    if values[0] == "code":
        from papertrail.experiment_code_review import code_review

        return code_review(values[1:])
    if values[0] == "budget":
        from papertrail.experiment_budget import budget_report

        return budget_report(values[1:])
    if values[0] == "lab":
        return selection_report(values[1:])
    if values[0] == "table":
        return table_report(values[1:], _inputs=_inputs)
    if values[0] == "latex":
        if len(values) != 2:
            raise ValueError("用法：/experiment latex 文件.tex")
        return latex_report(Path(values[1]))
    planning = len(tokens) in (7, 8) and tokens[5] == "plan"
    if not planning and len(tokens) not in (5, 6):
        raise ValueError(_HELP)
    if values[0] == "verify":
        if (
            len(values) not in (5, 6)
            or not all(v.strip() for v in values)
            or not values[2].isdecimal()
            or len(values[2]) > 6
        ):
            raise ValueError(_HELP)
        return verify_run(
            Path(values[1]),
            int(values[2]),
            Path(values[3]),
            Path(values[4]),
            expected_log=values[5] if len(values) == 6 else None,
        )
    filename, baseline, candidate, metric, direction = values[:5]
    width = 7 if planning else 5
    raw_page = values[width] if len(values) > width else "1"
    if (
        not all(v.strip() for v in values)
        or not raw_page.isdecimal()
        or len(raw_page) > 6
    ):
        raise ValueError(_HELP)
    page = int(raw_page)
    if page < 1 or direction not in {"min", "max"} or baseline == candidate:
        raise ValueError(_HELP)
    runs, digest = read_log(Path(filename), strict_version=True)
    if planning:
        if not values[6].isdecimal() or len(values[6]) > 12:
            raise ValueError(_HELP)
        summary, tasks = repair_plan(runs, baseline, candidate, metric, int(values[6]))
        start = (page - 1) * _PAGE
        lines = tasks[start : start + _PAGE]
        if not lines:
            raise ValueError("页码超出补实验清单范围。")
        if start + _PAGE < len(tasks):
            lines.append("/experiment " + " ".join(tokens[:width]) + f" {page + 1}")
        return "\n".join(
            [
                f"补实验预览 · {baseline} → {candidate} · {metric} · 第 {page} 页",
                f"日志 SHA256 {digest}",
                *summary,
                *lines,
            ]
        )
    groups = compare_runs(runs, baseline, candidate, metric, direction)
    start = (page - 1) * _PAGE
    lines = list(islice(_details(groups), start, start + _PAGE + 1))
    if not lines:
        raise ValueError("页码超出实验报告范围。")
    pairs = sum(len(g.pairs) for g in groups)
    rejected = sum(len(g.excluded) for g in groups)
    formula = "候选减基线" if direction == "max" else "基线减候选"
    header = [
        f"本地实验对照 · {baseline} → {candidate} · {metric} · 第 {page} 页",
        f"日志 SHA256 {digest}",
        f"日志共 {len(runs)} 条 · 选中 {len(groups)} 组 · {pairs} 对 "
        f"· 排除 {rejected} 个组内种子",
        f"改善按{formula}计算，正值表示更好。方括号为代码版本/配置摘要。",
        "不同组不合并。统计仅描述完整配对，不证明因果、显著性或配置等效。",
        *sensitivity(groups, "轮数"),
        *sensitivity(groups, "划分"),
    ]
    if len(lines) > _PAGE:
        lines[-1] = "/experiment " + " ".join(tokens[:5]) + f" {page + 1}"
    return "\n".join([*header, *lines])
