"""仅识别语境完整、对象明确的训练事实和分数归属冲突。"""

from __future__ import annotations

import re
from dataclasses import dataclass

from papertrail.number_review import unmatched_numbers
from papertrail.statement_values import (
    MODEL_NAME,
    inconsistent_score,
    named_model,
    score_conflict,
    statement_pair,
)

# 仅把可直接对译的实验标签归一。未知名称保留原样，不推断反义词。
_LABELS = {
    "训练": "training",
    "验证": "validation",
    "测试": "test",
    "室内": "indoor",
    "室外": "outdoor",
    "白天": "daytime",
    "夜间": "nighttime",
    "干燥": "dry",
    "湿润": "wet",
    "源域": "source",
    "目标域": "target",
    "晴天": "sunny",
    "雨天": "rainy",
    "清晰": "clear",
    "模糊": "blurry",
}
_NAME = MODEL_NAME
_FACT_SECTIONS = {"研究结论", "事实", "实验结果", "实验设置", "Facts", "Results"}
_COUNT = r"(?P<count>[1-9][0-9]{0,7})"
_LABEL = r"(?P<label>[A-Za-z][A-Za-z0-9_-]{0,31}|[\u4e00-\u9fff]{1,6})"
_SUBSET = rf"(?:the )?{_LABEL} subset"
_TRAIN = rf"{_NAME} (?:was trained|has been trained|trained) for {_COUNT} epochs?"
_CN_TRAIN = rf"(?:共|总共)?训练了?\s*{_COUNT}\s*(?:轮|个?\s*epochs?)"
_CN_ON = rf"(?:在|使用|用)\s*{_LABEL}\s*子集(?:上)?\s*"
_TRAINING = tuple(
    re.compile(pattern)
    for pattern in (
        rf"{_TRAIN}(?: on {_SUBSET})?",
        rf"On {_SUBSET}, {_TRAIN}",
        rf"We trained {_NAME} for {_COUNT} epochs?(?: on {_SUBSET})?",
        rf"{_NAME}\s*(?:{_CN_ON})?{_CN_TRAIN}",
        rf"{_NAME}\s*的?训练轮数(?:为|是)\s*{_COUNT}\s*轮?",
    )
)
_DENIAL = tuple(
    re.compile(pattern)
    for pattern in (
        rf"The {_LABEL} subset was (?:not|never) used(?: for training)?",
        rf"(?:未|未曾|没有|并未)使用\s*{_LABEL}\s*子集(?:进行训练|训练)?",
        rf"{_LABEL}\s*子集(?:未|没有|并未)被(?:使用|用于训练)",
    )
)
_EXPLICIT_DENIAL = (
    re.compile(rf"{_NAME} (?:did not use|never used) {_SUBSET} for training"),
    re.compile(rf"{_NAME}\s*(?:未|并未|没有)使用\s*{_LABEL}\s*子集(?:进行训练|训练)"),
)
_USE = (
    re.compile(rf"{_NAME} used {_SUBSET} for training"),
    re.compile(rf"{_NAME}\s*使用了?\s*{_LABEL}\s*子集(?:进行训练|训练)"),
)


@dataclass(frozen=True)
class _Training:
    """单一训练事件；子集和轮数只保留句内明确给出的内容。"""

    name: str
    count: str | None
    label: str | None


def _parse(sentence: str, patterns: tuple[re.Pattern[str], ...]) -> _Training | None:
    """整句匹配白名单，拒绝把局部短语从范围、预测或比较中取出。"""
    for pattern in patterns:
        match = pattern.fullmatch(sentence)
        if not match:
            continue
        name = match["name"]
        if not named_model(name):
            return None
        label = match.groupdict().get("label")
        return _Training(name, match.groupdict().get("count"), label)
    return None


def _same_subset(first: str | None, second: str | None) -> bool:
    """只连接同名标签或有明确中英对照的标签。"""
    if first is None or second is None:
        return first is second
    return _LABELS.get(first, first) == _LABELS.get(second, second)


def _denied(sentence: str, claim: _Training) -> bool:
    """接受指明对象的否定，或紧随单次训练陈述之后的明确否定。"""
    direct = _parse(sentence, _EXPLICIT_DENIAL)
    if direct:
        return direct.name == claim.name and _same_subset(direct.label, claim.label)
    parts = re.split(r"\. |。\s*", sentence)
    if len(parts) != 2:
        return False
    source = _parse(parts[0], _TRAINING)
    if not source or source.name != claim.name or not source.label:
        return False
    if source.count != claim.count or _same_subset(source.label, claim.label):
        return False
    return any(
        (match := pattern.fullmatch(parts[1]))
        and _same_subset(match["label"], claim.label)
        for pattern in _DENIAL
    )


def answer_conflict(message: str, fact: str, *, passage: str, section: str) -> bool:
    """核对一条独立正文断言与同一回答中有完整本地出处的事实。

    Parameters
    ----------
    message, fact
        自由正文和结构化事实。只解析两边都可独立识别的单一陈述。
    passage, section
        调用者已核实范围、逐字匹配且整段引用的原文和事实章节。
    """
    if section not in _FACT_SECTIONS or max(len(message), len(fact)) > 1500:
        return False
    free, cited, source = (
        re.sub(r"[。.]$", "", " ".join(text.split()))
        for text in (message, fact, passage)
    )
    first, second = _parse(free, _TRAINING), _parse(cited, _TRAINING)
    if not first or not second:
        return inconsistent_score(free, cited, source)
    if (
        first.name != second.name
        or not _same_subset(first.label, second.label)
        or first.count == second.count
    ):
        return False
    parts = statement_pair(source) or (source,)
    records = [_parse(part, _TRAINING) for part in parts]
    if any(record is None for record in records):
        return False
    own = [
        record
        for record in records
        if record
        and record.name == second.name
        and _same_subset(record.label, second.label)
    ]
    return len(own) == 1 and own[0].count == second.count


def detect_fact_conflict(
    text: str, quotes: list[str], *, passage: str, section: str = "研究结论"
) -> dict[str, str] | None:
    """检查单条本地事实与完整文本证据之间少量可直接定位的矛盾。

    Parameters
    ----------
    text : str
        事实正文，不接受推测、比较或复合句。
    quotes : list[str]
        该事实全部已通过出处和逐字检查的摘录。
    passage : str
        完整原始片段，防止短摘录遗漏上下界或另一实验。
    section : str
        事实所属章节，未识别的章节不做强判定。

    Returns
    -------
    dict or None
        命中时给出错误码和具体矛盾；无结果不表示结论正确。
    """
    if section not in _FACT_SECTIONS:
        return None
    if len(quotes) != 1 or not passage or not quotes[0] or not text:
        return None
    original = " ".join(passage.split())
    if original != " ".join(quotes[0].split()):
        return None
    statement = re.sub(r"[。.]$", "", " ".join(text.split()))
    sentence = re.sub(r"[。.]$", "", original)
    claim = _parse(statement, _TRAINING + _USE)
    if not claim:
        return score_conflict(statement, sentence)
    source = _parse(sentence, _TRAINING)
    if not source and claim.count and (pair := statement_pair(sentence)):
        first, second = (_parse(part, _TRAINING) for part in pair)
        if first and second and first.name.casefold() != second.name.casefold():
            own, other = (
                (first, second) if first.name == claim.name else (second, first)
            )
            if (
                own.name == claim.name
                and _same_subset(own.label, other.label)
                and _same_subset(own.label, claim.label)
                and own.count != claim.count == other.count
            ):
                return {
                    "reason": "training_epochs_conflict",
                    "message": (
                        f"正文把 {other.name} 的 {other.count} 轮归给了 {own.name}。"
                        f"原文中 {own.name} 训练了 {own.count} 轮，请核对对象。"
                    ),
                }
    if (
        source
        and source.name == claim.name
        and claim.count
        and source.count
        and _same_subset(claim.label, source.label)
        and unmatched_numbers(claim.count, [source.count])
    ):
        return {
            "reason": "training_epochs_conflict",
            "message": (
                f"{claim.name} 的训练轮数冲突，正文为 {claim.count} 轮，"
                f"原文为 {source.count} 轮。请核对训练设置。"
            ),
        }
    if claim.label and _denied(sentence, claim):
        return {
            "reason": "excluded_subset_conflict",
            "message": (
                f"正文称 {claim.name} 训练时使用了 {claim.label} 子集，"
                "原文明确说明未使用该子集。请核对训练条件。"
            ),
        }
    return None
