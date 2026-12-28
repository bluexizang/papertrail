"""在主稿目录内只读串联 LaTeX 字面引用、跨文件主张和指定条件的实验日志。"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, localcontext
from pathlib import Path

from papertrail.experiment_compare import sample_stats
from papertrail.experiment_inputs import _BLOCKED, ReviewInputs
from papertrail.experiment_log import _CONTROL, Run, parse_log
from papertrail.experiment_table import _compare_cell, _integers
from papertrail.experiment_units import UNIT_WARNING, mixed_units
from papertrail.latex_cells import TableCell, _cells, parse_row
from papertrail.latex_review import _ENV, _REF, _TOKEN, _commands

MANUSCRIPT_HELP = (
    "/experiment manuscript 主稿.tex 日志.csv 方法 划分 轮数 指标 种子列表 小数位 "
    "raw|percent|ratio max|min [--version 数据版本]\n"
    "例如 /experiment manuscript main.tex runs.csv Ours test 50 OA 1,2 2 raw max\n"
    "路径从工作目录起算，日志和子稿必须在主稿目录内。只读检查，"
    "首列 Method 或方法，其余列为日志中的数据集名称。"
)
_INCLUDE = re.compile(
    r"\\(input|include|subfile|bibliography|addbibresource)\s*\{([^{}]{1,512})\}"
)
_DANGER = re.compile(
    r"\\(?:write|openout|openin|read|immediate|directlua|catcode|csname|import|includeonly|lstinputlisting|inputminted|usepackage\s*\{shellesc\})(?![A-Za-z@])"
)
_ALL = re.compile(
    r"(?:所有|全部|各个|每个|各)数据集.{0,32}(?:最优|最佳|第一|最高|最低)"
    r"|(?:最佳|最优).{0,32}(?:所有|全部)数据集"
    r"|(?:best|highest|lowest|outperform\w*|state.of.the.art)"
    r".{0,65}\ball (?:\w+ )?datasets"
    r"|\ball (?:\w+ )?datasets.{0,45}(?:best|highest|lowest)",
    re.I,
)
_NEG = re.compile(
    r"并非|未能|没有|不是|不一定|不都|并不|未必|不在|无法|不能|不如|非最|(?:\bnot\b|\bnever\b|\bfail\w*\b)",
    re.I,
)
_NUM = r"[+-]?(?:\d{1,16}(?:\.\d{1,16})?|\.\d{1,16})"
_MEAN = re.compile(
    r"(?:均值|平均(?:值|成绩|结果)?|\bmean\b|\baverage\b)\s*(?:为|是|[:=：]|was|is|of)?\s*("
    + _NUM
    + r")(\\?%|％)?",
    re.I,
)


@dataclass(frozen=True)
class _Spec:
    """本次核对的单一实验条件和显示口径。"""

    method: str
    split: str
    epochs: int
    metric: str
    seeds: list[int]
    digits: int
    unit: str
    direction: str
    version: str | None


@dataclass(frozen=True)
class _Line:
    """原始文件物理行，不使用展开后的伪行号。"""

    where: str
    text: str


def _clean(text: str) -> list[str]:
    """屏蔽注释和字面代码，保留转义百分号与物理行号。"""
    lines = []
    literal = ""
    for line in text.splitlines():
        if len(line) > 8192 or _CONTROL.search(line.replace("\t", " ")):
            raise ValueError("文稿含控制符或超过 8192 字符的长行。")
        parts = []
        pos = 0
        while pos < len(line):
            if literal:
                end = line.find(literal, pos)
                if end < 0:
                    break
                pos = end + len(literal)
                literal = ""
                continue
            token = _TOKEN.search(line, pos)
            if not token:
                parts.append(line[pos:])
                break
            parts.append(line[pos : token.start()])
            pos = token.end()
            if token[0] == "%":
                break
            if token[0] == r"\verb":
                pos += int(line.startswith("*", pos))
                if pos >= len(line) or (end := line.find(line[pos], pos + 1)) < 0:
                    raise ValueError("行内代码未闭合。")
                pos = end + 1
                continue
            if token[0] == r"\begin":
                arg = re.match(r"\s*\{([\w*]+)\}", line[pos:])
                if arg and arg[1] in _ENV:
                    literal = r"\end{" + arg[1] + "}"
                    pos += arg.end()
                    continue
            parts.append(token[0])
        lines.append("".join(parts))
    if literal:
        raise ValueError("代码环境未闭合。")
    return lines


def _sources(
    main: Path, log: Path, inputs: ReviewInputs
) -> tuple[list[_Line], dict[str, str], set[str], list[Run]]:
    """只展开同一根目录下的显式子稿及参考文献文件，按内容记录版本。"""
    root = main.parent
    digests: dict[str, str] = {}
    bib = set()
    lines = []
    total = 0

    def read(path: Path) -> bytes:
        nonlocal total
        if len(digests) >= 64:
            raise ValueError("最多检查 64 个文件。")
        raw, digest = inputs.read(root, path)
        total += len(raw)
        if total > 16 * 1024 * 1024:
            raise ValueError("合计超过 16 MiB。")
        digests[path.relative_to(root).as_posix()] = digest
        return raw

    def expand(path: Path, depth: int) -> None:
        if depth > 16 or not path.is_relative_to(root):
            raise ValueError(_BLOCKED)
        name = path.relative_to(root).as_posix()
        if name in digests:
            raise ValueError("存在循环或重复引用，无法唯一展开。")
        try:
            text = read(path).decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError("文稿需使用 UTF-8。") from None
        if path.suffix.lower() == ".bib":
            bib.update(re.findall(r"(?im)^\s*@\w+\s*[{(]\s*([\w:./+-]+)\s*,", text))
            return
        for number, line in enumerate(_clean(text), 1):
            where = f"{name}:{number}"
            if _DANGER.search(line):
                raise ValueError(f"{where} · 拒绝执行或展开高风险命令。")
            if not line.strip():
                continue
            match = _INCLUDE.fullmatch(line.strip())
            if not match:
                if re.search(
                    r"\\(?:input|include|subfile|bibliography|addbibresource)(?![a-zA-Z])",
                    line,
                ):
                    raise ValueError(f"{where} · 外部引用须独占一行并使用字面路径。")
                if len(lines) >= 50000:
                    raise ValueError("文稿超过五万非空行。")
                lines.append(_Line(where, line))
                continue
            suffix = (
                ".bib" if match[1] in {"bibliography", "addbibresource"} else ".tex"
            )
            for target in match[2].split(","):
                if (
                    not re.fullmatch(r"[\w .\-/]+", target)
                    or Path(target).anchor
                    or ".." in Path(target).parts
                    or not Path(target).name
                ):
                    raise ValueError(f"{where} · {_BLOCKED}")
                child = root / target
                if not child.suffix:
                    child = child.with_suffix(suffix)
                if child.suffix.lower() != suffix:
                    raise ValueError(f"{where} · 引用扩展名不符。")
                expand(child, depth + 1)

    expand(main, 0)
    runs, _ = parse_log(read(log), log.suffix.lower(), include_version=True)
    return lines, digests, bib, runs


def _references(lines: list[_Line], bib: set[str]) -> list[str]:
    """复用字面命令解析，跨文件核对前向引用、文献键与简单宏定义。"""
    labels = {}
    macros = {}
    uses = []
    citations = []
    stack = []
    issues = []
    for line in lines:
        loc, text = line.where, line.text
        notices: list[str] = []
        for _, name, key in _commands(text, notices):
            if name == "label":
                if key in labels:
                    issues.append(f"{loc} · 重复标签 {key}，首次 {labels[key]}")
                labels.setdefault(key, loc)
            elif name in _REF:
                uses.append((loc, key))
            elif name == "begin":
                stack.append((loc, key))
            elif name == "end":
                if not stack or stack[-1][1] != key:
                    issues.append(f"{loc} · 环境 {key} 不匹配")
                else:
                    stack.pop()
        if notices:
            issues.append(f"{loc} · 存在复杂命令，需人工复核")
        for match in re.finditer(
            r"\\(cite[pt]?|bibitem)(?:\[[^\]]{0,200}\]){0,2}\{([^{}]+)\}", text
        ):
            for key in match[2].split(","):
                if match[1] == "bibitem":
                    bib.add(key.strip())
                else:
                    citations.append((loc, key.strip()))
        for match in re.finditer(
            r"\\(?:re)?newcommand\s*\{\\(\w+)\}\s*\{([^{}]+)\}", text
        ):
            prior = macros.setdefault(match[1], (loc, match[2]))
            if prior[1] != match[2]:
                issues.append(f"{loc} · 符号宏 {match[1]} 与 {prior[0]} 定义不同")
    issues.extend(f"{loc} · 环境 {key} 未闭合" for loc, key in stack)
    issues.extend(f"{loc} · 未定义标签 {key}" for loc, key in uses if key not in labels)
    issues.extend(
        f"{loc} · 未找到文献键 {key}" for loc, key in citations if key not in bib
    )
    return issues


def _table(
    lines: list[_Line],
) -> tuple[list[dict[str, dict[str, tuple[str, TableCell]]]], list[_Line], list[str]]:
    """支持方法在首列、数据集为独立列名的水平单行表。"""
    columns = []
    tables = []
    prose = []
    issues = []
    count = 0
    for line in lines:
        loc, text = line.where, line.text.strip()
        if text.startswith((r"\end{tabular", r"\begin{tabular", r"\end{table")):
            columns = []
        if "&" not in text:
            prose.append(line)
            continue
        text = re.sub(r"^\\(?:toprule|midrule|hline)\s*", "", text)
        try:
            cells = _cells(text)
        except ValueError:
            issues.append(f"{loc} · 表格标记复杂，未核对")
            continue
        if cells[0].casefold() in {
            "method",
            "methods",
            "model",
            "approach",
            "方法",
            "模型",
            "算法",
        }:
            columns = cells[1:]
            if (
                not all(columns)
                or len(set(columns)) != len(columns)
                or len(columns) > 32
            ):
                raise ValueError(f"{loc} · 表头含空列、重复数据集或超过 32 列。")
            tables.append({name: {} for name in columns})
            continue
        if not columns or len(cells) != len(columns) + 1:
            issues.append(f"{loc} · 未匹配数据集表头或列数")
            continue
        for i, dataset in enumerate(columns, 2):
            where = f"{loc} 列 {i}"
            count += 1
            if count > 2000:
                raise ValueError("已超出 2000 个候选单元格。")
            try:
                value = parse_row(text, i)
            except ValueError:
                issues.append(f"{where} · 数值格式不支持")
                continue
            values = tables[-1][dataset]
            if value.method in values:
                raise ValueError(f"{where} · 同表方法重名。")
            values[value.method] = (where, value)
    return tables, prose, issues


def _compare(
    loc: str, dataset: str, cell: TableCell, rows: list[Run], spec: _Spec, log: str
) -> tuple[str, str, bool]:
    r"""按唯一种子复算，复用表格工具的样本标准差、单位和舍入定义。

    Notes
    -----
    .. math::
        \bar{x}=n^{-1}\sum_i x_i,\quad
        s=\sqrt{\sum_i(x_i-\bar{x})^2/(n-1)}.
    """
    title = f"{loc} · {dataset} / {cell.method} · {cell.mean}"
    selected = defaultdict(list)
    for row in rows:
        selected[row.seed].append(row)
    status, notes = _compare_cell(cell, selected, spec.seeds, spec.digits, spec.unit)
    detail = f"{title} · {log} · " + "；".join(notes)
    if rows and not rows[0].version_key:
        detail += "；数据版本未知"
    if any(
        len({getattr(row, k) for row in rows}) > 1
        for k in ("commit", "config_hash", "version_key")
    ):
        return (
            "条件混杂，无法核对",
            f"{title} · {log} · "
            + "；".join(
                f"日志行 {r.line} 版本 {r.dataset_version or '未知'}" for r in rows[:12]
            ),
            False,
        )
    if status == "无法核对":
        return status, detail, False
    if len(rows) < 2:
        return "仅有单次结果，不能核实多次均值", detail, False
    with localcontext() as context:
        context.prec = 512
        values = [r.value * (100 if spec.unit == "ratio" else 1) for r in rows]
        mean, _ = sample_stats(values)
        step = Decimal(1).scaleb(-spec.digits)
        assert mean is not None
        if mean.quantize(step, rounding=ROUND_HALF_UP) != cell.mean:
            hits = [
                str(r.line)
                for r, x in zip(rows, values, strict=True)
                if x.quantize(step, rounding=ROUND_HALF_UP) == cell.mean
            ]
            if hits:
                status = f"疑似单次结果误作均值，仅与日志行 {','.join(hits)} 的值相符"
    return status, detail, status == "数值一致"


def _review(
    lines: list[_Line], runs: list[Run], spec: _Spec, log: str, bib: set[str]
) -> list[str]:
    """每张表单独找严格优于指定方法的比较项，不把并列当成反例。"""
    tables, prose, issues = _table(lines)
    issues += _references(lines, bib)
    index: dict[tuple[str, str], list[Run]] = defaultdict(list)
    seeds = set(spec.seeds)
    for r in runs:
        if (
            (r.split, r.epochs, r.metric) == (spec.split, spec.epochs, spec.metric)
            and r.seed in seeds
            and (spec.version is None or r.dataset_version == spec.version)
        ):
            index[r.dataset, r.method].append(r)
    claims = []
    details = []
    counter = []
    datasets = {d for d, m in index if m == spec.method}
    methods = {m for _, m in index}
    if len(datasets) > 1000 or len(methods) > 1000:
        raise ValueError("数据集或方法超过一千个，请限定日志。")
    covered = set()
    for table in tables:
        for dataset, values in table.items():
            if spec.method not in values:
                issues.append(f"表内缺少 {dataset} / {spec.method}，不能验证最优")
                continue
            covered.add(dataset)
            valid = {}
            for method, (where, cell) in values.items():
                records = index[dataset, method]
                status, detail, ok = _compare(where, dataset, cell, records, spec, log)
                valid[method] = ok
                (details if ok else issues).append(f"{status} · {detail}")
            primary, own = values[spec.method]
            if len(values) < 2:
                issues.append(f"{primary} · {dataset} 缺少比较方法")
            for method, (where, cell) in values.items():
                if method == spec.method:
                    continue
                if mixed_units(spec.metric, (own.mean, cell.mean)) or mixed_units(
                    spec.metric,
                    (
                        r.value
                        for key in (method, spec.method)
                        for r in index[dataset, key]
                    ),
                ):
                    issues.append(
                        f"{primary} 与 {where} · {dataset} · {spec.method} 与 {method} "
                        f"{UNIT_WARNING}，未判断优劣"
                    )
                    continue
                higher = (
                    cell.mean > own.mean
                    if spec.direction == "max"
                    else cell.mean < own.mean
                )
                if not higher or own.percent != cell.percent:
                    continue
                versions = {
                    r.version_key
                    for key in (method, spec.method)
                    for r in index[dataset, key]
                }
                state = (
                    "日志复算一致"
                    if (
                        valid[method]
                        and valid[spec.method]
                        and len(versions) == 1
                        and "" not in versions
                    )
                    else "仅表内反例，日志或版本需复核"
                )
                references = []
                for key in (spec.method, method):
                    numbers = ",".join(str(r.line) for r in index[dataset, key][:64])
                    references.append(f"{key} 日志行 {numbers or '缺失'}")
                counter.append(
                    f"{dataset} · {primary} {spec.method}={own.mean}，"
                    f"{where} {method}={cell.mean} 更优 · {state} · {log} · "
                    + "；".join(references)
                )
    if not covered:
        issues.append("缺少符合约定的表头或目标方法，未完成表格核查")
    if datasets - covered:
        issues.append(
            "日志中另有数据集未在表格覆盖："
            + "、".join(sorted(datasets - covered)[:16])
        )

    def mentioned(names: set[str], text: str) -> list[str]:
        """限制字母数字边界，避免短编号 A 误匹配 OA。"""
        return [
            name
            for name in names
            if name in text
            and re.search(
                r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])", text
            )
        ]

    for line in prose:
        text = line.text
        for clause in re.split(r"[。！？!?；;]", text):
            if not clause.strip():
                continue
            if _ALL.search(clause) and not _NEG.search(clause):
                named = mentioned(methods, clause)
                if named and named != [spec.method]:
                    issues.append(f"{line.where} · 全称主张涉及其他方法，需核对主语")
                else:
                    claims.append(line.where)
            for match in re.finditer(
                r"(?:训练(?:轮数)?(?:为|了)?\s*(\d{1,7})\s*轮|(\d{1,7})\s*epochs?\b)",
                clause,
                re.I,
            ):
                count = int(match[1] or match[2])
                if count != spec.epochs:
                    issues.append(
                        f"{line.where} · 训练条件需核对，正文 {count} 轮，"
                        f"指定 {spec.epochs} 轮"
                    )
            mean = _MEAN.search(clause)
            if (
                not mean
                or spec.metric.casefold() not in clause.casefold()
                or _NEG.search(clause)
            ):
                continue
            if _MEAN.search(clause, mean.end()):
                issues.append(f"{line.where} · 同句多个均值，无法唯一归属")
                continue
            named = mentioned(methods, clause)
            if named and named != [spec.method]:
                issues.append(f"{line.where} · 均值涉及其他方法，需核对主语")
                continue
            found = mentioned(datasets, clause)
            if len(found) != 1:
                issues.append(f"{line.where} · 均值缺少唯一可定位的数据集")
                continue
            cell = TableCell(spec.method, Decimal(mean[1]), None, bool(mean[2]))
            dataset = found[0]
            status, detail, ok = _compare(
                line.where, dataset, cell, index[dataset, spec.method], spec, log
            )
            (details if ok else issues).append(f"{status} · {detail}")
    if claims:
        where = "、".join(claims[:20])
        if counter:
            issues[:0] = [f"{where} · 全部最优存在反例 · {item}" for item in counter]
        else:
            details.append(f"{where} · 所查表内未定位严格反例，不能证明所有数据集最优")
    return [
        f"全称主张 {len(claims)} 处 · 需核对 {len(issues)} 项 · "
        f"数值与范围说明 {len(details)} 项",
        *issues[:100],
        *(["另有疑点未列出，请缩小范围"] if len(issues) > 100 else []),
        *details[:100],
        *(["另有数值记录未列出，请缩小范围"] if len(details) > 100 else []),
    ]


def manuscript_report(args: list[str], *, _inputs: ReviewInputs | None = None) -> str:
    """跨稿核对指定条件下的数值与主张，仅读取本地文件。

    Parameters
    ----------
    args : list[str]
        主稿、日志、方法、划分、轮数、指标、种子列表、小数位、单位、方向，
        可另以 --version 指定数据版本。

    Returns
    -------
    str
        含文件摘要、原始行号、反例和日志计算记录的本机报告。
    """
    if not args or args == ["--help"]:
        return MANUSCRIPT_HELP
    if len(args) not in {10, 12} or (len(args) == 12 and args[10] != "--version"):
        raise ValueError(MANUSCRIPT_HELP)
    if any(not a.strip() or _CONTROL.search(a) for a in args):
        raise ValueError(MANUSCRIPT_HELP)
    main, log = Path(args[0]).absolute(), Path(args[1]).absolute()
    if (
        main.suffix.lower() != ".tex"
        or log.suffix.lower() not in {".csv", ".jsonl"}
        or args[8] not in {"raw", "percent", "ratio"}
        or args[9] not in {"max", "min"}
    ):
        raise ValueError(MANUSCRIPT_HELP)
    epochs = _integers(args[4], 1, 1)[0]
    seeds = _integers(args[6], 64, -(2**63))
    digits = _integers(args[7], 1, 0)[0]
    if digits > 12:
        raise ValueError(MANUSCRIPT_HELP)
    spec = _Spec(
        args[2],
        args[3],
        epochs,
        args[5],
        seeds,
        digits,
        args[8],
        args[9],
        args[11] if len(args) > 10 else None,
    )
    inputs = _inputs or ReviewInputs()
    lines, digests, bib, runs = _sources(main, log, inputs)
    version = spec.version or "按日志检查版本一致性"
    report = "\n".join(
        [
            f"跨稿证据核查 · {len(digests)} 个文件 · 未编译、未改稿、未联网",
            f"{spec.method} · {spec.split} · {spec.epochs} 轮 · "
            f"{spec.metric} · 种子 {args[6]} · "
            f"{digits} 位 · {spec.unit} · {spec.direction} · {version}",
            "只按指定方法与条件解释显式主张和数据集列表。表头指标、宏、条件分支和语义须人工核对。",
            *_review(lines, runs, spec, log.relative_to(main.parent).as_posix(), bib),
            *(f"SHA256 {name} · {digest}" for name, digest in digests.items()),
        ]
    )
    if _inputs is None:
        inputs.verify()
    return report
