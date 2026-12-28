"""在终端本机比较旧失败与本次条件，不读取存储、不推断实验结果。"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from papertrail.experiment_log import dataset_version_key

_NUMERIC = {
    "显存": (r"单卡显存|显存|VRAM", r"GiB|MiB|GB|MB"),
    "内存": (r"内存|RAM", r"GiB|MiB|GB|MB"),
    "卡数": (r"卡数|GPU数量|GPU数", r"张|块|卡"),
    "时限": (r"时限|时间预算|可用时间", r"小时|分钟|秒|h|min|s"),
    "样本数": (r"样本数|样本量", r"个|条|份"),
    "标注量": (r"标注量|标注数|标注样本数", r"个|条|份"),
    "批大小": (r"批大小|batch[_ ]?size", r"条|个"),
    "训练轮数": (r"训练轮数|epochs?", r"轮"),
}
_UNITS = {
    "gib": ("MiB", 1024),
    "mib": ("MiB", 1),
    "gb": ("MB", 1000),
    "mb": ("MB", 1),
    "h": ("秒", 3600),
    "小时": ("秒", 3600),
    "min": ("秒", 60),
    "分钟": ("秒", 60),
    "秒": ("秒", 1),
    "s": ("秒", 1),
}
_LABELS = ("数据集", "数据版本", "数据划分", "划分版本", "标注版本", "设备", "模型版本")
_PREFIX = (
    r"(?:(?:这次|本次|当前|现在|实际|原先|当时|此前|之前|上次|原来|可用|只有|仅有)\s*)*"
)
_OP = (
    r"\s*(?P<op>>=|<=|≥|≤|至少|至多|不超过|不少于|等于|已有|只有|仅有|"
    r"已改为|改为|已增至|增至|提升至|降至|为|有|是|=|:)?\s*"
)
_COUNT = ("卡数", "样本数", "标注量", "批大小", "训练轮数")
_PATTERNS = {
    name: re.compile(
        _PREFIX
        + rf"(?:{field})"
        + _OP
        + r"(?P<number>\d{1,12}(?:\.\d{1,6})?)\s*"
        + rf"(?P<unit>{units})"
        + ("?" if name in _COUNT else ""),
        re.I,
    )
    for name, (field, units) in _NUMERIC.items()
}
_LABEL = re.compile(
    _PREFIX
    + r"(?P<label>"
    + "|".join(_LABELS)
    + r"|条件\.[\w-]{1,24})\s*(?:=|:|改为|已改为|为)\s*(?P<value>[\w./+-]{1,64})"
)
_LIMITS = {">=": "≥", "至少": "≥", "不少于": "≥", "<=": "≤", "至多": "≤", "不超过": "≤"}
_UNKNOWN = re.compile(
    r"未知|不详|不确定|未定|不变|不清楚|待定|未说明|可能|假设|如果|计划|"
    r"是否|不再|改成|重试|再试|能否|或者|还是|^(?:unknown|n/a|none|null|tbd|[-./]+)$",
    re.I,
)
_PAST = re.compile(r"^(?:原先|当时|此前|之前|上次|原来|旧条件|原条件|历史实测|旧实测)")
_PRESENT = re.compile(r"^(?:本次|这次|新条件|当前|现在)")
_WITHDRAWAL = re.compile(
    r"^(?:以上|上述|这些|前述|前面|上面|这是|那是|这组|那组).*?"
    r"(?:旧值|旧数据|旧配置|旧条件|历史|上次|之前|当时|原先|未确认|未核实|"
    r"(?:不是|并非)(?:本次|这次|当前|实际)|举例|示例|假设|作废|不算)"
    r"|^(?:上次|之前|此前|刚才|前面|上面|以上|上述|这些|刚刚).*?"
    r"(?:填错|写错|记错|误报|录错|有误|不准确|不正确)"
    r"|^(?:实际|本次|这次|当前)(?:没有|达不到|不足)(?:这么多|那么多|这个数)"
)
_REASON_LIMIT = re.compile(
    r"[=<>≥≤]|门槛|要求|需要|须|审批|限制|至少|至多|不超过|不少于|大于|小于|等于"
)
_HEADER = re.compile(
    r"^(重试门槛|门槛|限制|重试要求|旧条件|原条件|历史实测|旧实测|条件|新条件|本次条件|本次|这次)\s*:\s*"
)
_HYPOTHETICAL = re.compile(
    r"如果|假如|假设|可能|打算|计划|拟将|能否改|是否改|要是|若|预计|预期|准备改"
)
_CONDITION = re.compile(
    r"[=<>≥≤]|至少|至多|不超过|不少于|限制|门槛|条件|要求|必须|需要|须|审批|"
    + "|".join(field for field, _ in _NUMERIC.values())
    + "|"
    + "|".join(_LABELS),
    re.I,
)


@dataclass(frozen=True)
class _Value:
    """保留原有单位用于展示，另存比较量及其量纲。"""

    label: str = field(compare=False)
    value: Decimal | str
    unit: str
    limit: str = ""


def _parse(clause: str) -> tuple[str, _Value] | None:
    """仅解析独立的字段声明，疑问、假设、范围和否定保留为未知。"""
    label = _LABEL.fullmatch(clause)
    if label and not _UNKNOWN.search(label["value"]):
        value = label["value"]
        if label["label"] in _LABELS and not dataset_version_key(value):
            return None
        return label["label"], _Value(value, value, "文本")
    for name, pattern in _PATTERNS.items():
        match = pattern.fullmatch(clause)
        if not match:
            continue
        raw, unit, op = match["number"], match["unit"] or "", match["op"]
        if (name in _COUNT and "." in raw) or unit.endswith("b"):
            return None
        dimension, scale = _UNITS.get(unit.casefold(), ("计数", 1))
        limit = _LIMITS.get(op, op if op in ("≥", "≤") else "")
        return name, _Value(limit + raw + unit, Decimal(raw) * scale, dimension, limit)
    return None


@dataclass
class _Declarations:
    """分开保留实测和要求。未识别文本不参与计算。"""

    actual: dict[str, list[_Value]] = field(default_factory=dict)
    limits: dict[str, list[_Value]] = field(default_factory=dict)
    incomplete: bool = False


def _fields(text: str, *, current: bool) -> _Declarations:
    """只接受完整声明，不从重试问题中倒推门槛或历史实测。"""
    result = _Declarations()
    withdrawn = False
    for sentence in re.split(r"[。!]", unicodedata.normalize("NFKC", text)):
        requirement = False
        past_section = False
        hypothetical = current and bool(_HYPOTHETICAL.search(sentence))
        for segment in re.split(r"[;\n]", sentence):
            if not current and _HYPOTHETICAL.search(segment):
                result.incomplete = True
                continue
            for raw in re.split(r"(?<!\d),|,(?!\d)|、", segment):
                clause = raw.strip()
                if not clause:
                    continue
                # 撤回可能指向上一句。无法可靠判定受影响字段，整组作废，
                # 直到出现明确的本次声明。“实际”本身不说明测量时间。
                if current and _WITHDRAWAL.match(clause):
                    result.actual.clear()
                    withdrawn = True
                    continue
                if hypothetical:
                    result.incomplete = True
                    continue
                if current and _PRESENT.match(clause):
                    withdrawn = False
                    past_section = requirement = False
                if withdrawn:
                    continue
                historical = _PAST.match(clause)
                if historical:
                    if current:
                        past_section = True
                        continue
                    requirement = False
                if current and past_section:
                    continue
                header = _HEADER.match(clause)
                if header:
                    requirement = header[1] in {"重试门槛", "门槛", "限制", "重试要求"}
                    clause = clause[header.end() :]
                if current and (requirement or _PAST.match(clause)):
                    result.incomplete = True
                    continue
                parsed = _parse(clause)
                if not parsed:
                    if not current and re.match(r"^(?:失败原因|原因):", clause):
                        # 不从原因叙述中推导边界，也不能吞掉其中未解析的要求。
                        if _REASON_LIMIT.search(clause):
                            result.incomplete = True
                        requirement = False
                        continue
                    if (
                        requirement
                        or header
                        or _CONDITION.search(clause)
                        or (not current and not clause.endswith("失败"))
                    ):
                        result.incomplete = True
                    continue
                key, value = parsed
                if historical and value.limit:
                    result.incomplete = True
                    continue
                if requirement and not value.limit:
                    if not re.search(r"=|等于", clause):
                        result.incomplete = True
                        continue
                    value = _Value("=" + value.label, value.value, value.unit, "=")
                target = result.limits if value.limit and not current else result.actual
                if value not in target.setdefault(key, []):
                    target[key].append(value)
    return result


def _status(old: list[_Value], new: list[_Value]) -> str:
    """单值、同量纲才可比较，旧边界仅表示条件，不表示历史实测。"""
    if len(old) > 1 or len(new) > 1:
        return "多项声明，需核对"
    if not old or not new:
        return "缺少旧值" if not old else "缺少本次值"
    before, after = old[0], new[0]
    if before.unit != after.unit or after.limit:
        return "无法直接比较"
    if before.limit:
        if before.limit == "=":
            passed = after.value == before.value
        elif before.limit == "≥":
            passed = after.value >= before.value
        else:
            passed = after.value <= before.value
        return "达到所列门槛" if passed else "未达到所列门槛"
    return "未变" if before.value == after.value else "有变化"


def _describe(values: list[_Value]) -> str:
    """多值只提示核对，不截取部分数值来比较。"""
    if len(values) > 1:
        return "多项"
    return values[0].label if values else "不明"


def _compare(old: _Declarations, new: _Declarations) -> list[dict[str, str]]:
    """同名实测与门槛分别成行，避免把旧门槛误解为资源变化。"""
    rows = []
    for name in dict.fromkeys([*old.actual, *old.limits, *new.actual]):
        after = new.actual.get(name, [])
        for group in (old.actual, old.limits):
            before = group.get(name, [])
            if not before and (group is old.limits or name in old.limits):
                continue
            measured = group is old.actual and name in old.limits
            rows.append(
                {
                    "field": name + ("（历史实测）" if measured else ""),
                    "previous": _describe(before),
                    "current": _describe(after),
                    "status": _status(before, after),
                }
            )
    return rows


def compare_conditions(previous: str, query: str) -> list[dict[str, str]]:
    """比较明确声明的旧条件与本次条件。

    Parameters
    ----------
    previous, query : str
        分别取自当前有效手记和用户问题。字段以逗号、分号或换行分隔。
        自定义条件可写作“条件.采样策略=分层”。不同标识只说明声明有别。

    Returns
    -------
    list of dict
        每项含 field、previous、current 和 status。同字段的历史实测与门槛
        分两行展示。无可识别条件时返回空表。
    """
    return _compare(_fields(previous, current=False), _fields(query, current=True))


def retry_hint(rows: Sequence[Mapping[str, Any]], query: str) -> str:
    """从已选中的手记生成本机重试提示，不追加新来源或授权数据。

    Parameters
    ----------
    rows : sequence of mapping
        已筛选可见且正文完整显示的手记，含 id、version、kind 和 text。
    query : str
        此次问题原文。

    Returns
    -------
    str
        按来源版本列出的条件对照。没有旧失败记录时不添加提示。
    """
    if not any(row["kind"] == "failure" for row in rows):
        return ""
    lines = ["重试核对 · 仅据本次问题和所选手记，未核实实际资源或数据文件"]
    statuses: set[str] = set()
    current = _fields(query, current=True)
    incomplete = current.incomplete
    known: set[str] = set()
    seen: dict[tuple[str, bool], set[_Value]] = {}
    for row in rows:
        if row["kind"] not in {"failure", "constraint"}:
            continue
        label = "旧失败" if row["kind"] == "failure" else "已记录约束"
        lines.append(f"{label} {row['id']} v{row['version']} · 原因与限制见手记原文")
        reason = re.search(
            r"(?:^|[。；;\n])\s*(?:失败原因|原因)[:：]\s*([^。；;\n]+)", row["text"]
        )
        if reason and len(reason[1]) <= 100:
            lines.append(f"  记录的原因  {reason[1]}")
        old = _fields(row["text"], current=False)
        incomplete |= old.incomplete or not (old.actual or old.limits)
        for group in (old.actual, old.limits):
            for name, values in group.items():
                known.add(name)
                seen.setdefault((name, group is old.limits), set()).update(values)
        comparisons = [
            pair for pair in _compare(old, current) if pair["status"] != "缺少旧值"
        ]
        statuses.update(pair["status"] for pair in comparisons)
        if not comparisons:
            lines.append("未识别可比较条件。请分行列出旧值与本次值，如“显存=24GB”。")
        for pair in comparisons[:8]:
            lines.append(
                f"  {pair['field']}  {pair['previous']} → {pair['current']}"
                f"（{pair['status']}）"
            )
        if len(comparisons) > 8:
            incomplete = True
            lines.append("仍有未展示条件，请核对完整原文。")
    unknown = [name for name in current.actual if name not in known]
    if unknown:
        lines.append("缺少旧值，无法核对本次新增字段：" + "、".join(unknown[:8]))
    if incomplete:
        lines.append(
            "部分条件未解析或未完整展示，请逐项核对原文，补全明确的字段、数值与单位。"
        )
    conflict = any(len(values) > 1 for values in seen.values())
    if conflict:
        lines.append("同一字段有多项实测或门槛声明，请核对适用的来源与版本。")
    if "未达到所列门槛" in statuses:
        lines.append("仍有门槛未达到。先核实该限制是否适用，暂缓沿用原方案。")
    elif (
        conflict
        or incomplete
        or unknown
        or statuses - {"未变", "有变化", "达到所列门槛"}
    ):
        lines.append("尚无可确认的完整对照。存在缺失、冲突或不可比条件，暂缓判断。")
    elif "达到所列门槛" in statuses:
        lines.append("所列门槛均已达到。仍须核实失败原因是否消除，并独立确认停止判据。")
    elif "有变化" in statuses:
        lines.append("只确认声明有变化，无法判断是否改善。请补充重试门槛和停止判据。")
    else:
        lines.append("尚无可确认的条件变化。请补充本次改变了什么及其依据。")
    return "\n".join(lines)
