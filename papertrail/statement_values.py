"""核对完整实验摘录中两个明确对象或两个数据划分的分数归属。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal

_NAME = r"(?:[A-Z][A-Za-z0-9_-]{0,47}|模型[甲乙丙丁戊己庚辛壬癸])"
MODEL_NAME = rf"(?P<name>{_NAME})"
_VALUE = r"(?P<value>(?:[0-9]{1,3}(?:\.[0-9]{1,10})?|\.[0-9]{1,10}))"
_SCORE = rf"{_VALUE}(?:\s*(?P<percent>[%％]|percent))?"
_SPLIT = r"(?P<split>validation|test|training) (?:set|split)"
_ZH_SPLIT = r"(?P<split>验证集|测试集|训练集)"
_LABELS = {"validation": "验证集", "test": "测试集", "training": "训练集"}
_FEATURE = r"(?:门控|注意力|残差|蒸馏|对比损失|[A-Z][A-Za-z0-9_-]{0,31})(?:模块)?"
_SWITCH = rf"(?P<switch>启用|移除|关闭|去掉)\s*(?P<feature>{_FEATURE})"
_ACCURACY = tuple(
    re.compile(pattern)
    for pattern in (
        rf"{MODEL_NAME} (?:achieved|reached|obtained) {_SCORE} accuracy"
        rf"(?: on (?:the )?{_SPLIT})?",
        rf"{MODEL_NAME}(?:'s|’s)? accuracy(?: on (?:the )?{_SPLIT})? was {_SCORE}",
        rf"{MODEL_NAME}\s*(?:在\s*{_ZH_SPLIT}(?:上)?)?\s*的?准确率"
        rf"(?:为|是|达到)?\s*{_SCORE}",
        rf"{MODEL_NAME}\s*{_SWITCH}(?:时|后)\s*的?准确率(?:为|是|达到)?\s*{_SCORE}",
    )
)

_F1 = (
    r"(?i:(?:(?:macro|micro|weighted|宏平均|微平均|加权)[ -]?)?"
    r"F[1₁](?:[ -]?(?:score|分数|得分))?)"
)
_BEST = r"(?:(?i:(?:our |the )?best model)|最佳模型)"
_SUBJECT = rf"(?P<name>{_BEST}|{_NAME})"
_VERB = r"(?:achieved|reached|obtained)"
_METRIC = rf"(?P<metric>{_F1})"
_MEAN = (
    r"(?P<average>(?:[1-9]\d?|two|three|four|five|six|seven|eight|nine|ten)"
    r"[- ]fold (?:mean|average) )?"
)
_F1_PATTERNS = tuple(
    re.compile(pattern)
    for pattern in (
        rf"{_SUBJECT}\s*在\s*{_ZH_SPLIT}上?的?\s*{_METRIC}\s*(?:为|是|达到)\s*{_SCORE}",
        rf"{_SUBJECT} {_VERB} {_SCORE} {_METRIC} on (?:the )?{_SPLIT}",
        rf"{_SUBJECT}(?:'s|’s)? {_METRIC} on (?:the )?{_SPLIT} was {_SCORE}",
        rf"{_SUBJECT} {_VERB} (?:an? )?{_MEAN}{_METRIC} of {_SCORE} "
        rf"on (?:the )?{_SPLIT}",
        rf"{_SUBJECT} {_VERB} (?:an? )?{_SPLIT} {_METRIC} of {_SCORE}",
    )
)
_F1_CLAUSES = re.compile(
    rf"{_SUBJECT} {_VERB} (?P<first>[^,;]{{1,180}}?)"
    r"(?: (?:as )?shown in (?:Figure|Table) [A-Z]*\d+)?"
    r",? (?:and|but|whereas) (?P<second>[^,;]{1,180}?)"
    rf"(?: [-–—] a (?:drop|decrease) of {_SCORE} in {_METRIC}"
    r"(?: (?:for|on) (?:the )?(?:true )?(?:out-of-sample|held-out) data)?)?"
)


def _metric(label: str) -> str:
    """保留宏、微、加权口径，不把未指明的 F1 推定为任一变体。"""
    prefix = label.casefold().split("f", 1)[0].rstrip("- ")
    prefix = {"宏平均": "macro", "微平均": "micro", "加权": "weighted"}.get(
        prefix, prefix
    )
    return f"{prefix}-F1" if prefix else "F1"


def named_model(name: str) -> bool:
    """排除代词、集合称谓及无法单独指认的基线名称。"""
    return name.casefold() not in {
        "it",
        "we",
        "i",
        "you",
        "they",
        "he",
        "she",
        "this",
        "that",
        "model",
        "both",
        "all",
        "each",
        "one",
        "none",
        "baseline",
        "ours",
        "another",
        "other",
        "either",
        "neither",
        "these",
        "those",
    }


_ZH_NAMES = rf"({_NAME})\s*(?:和|与|、)\s*({_NAME})\s*"
_ZH_SET = r"(验证集|测试集|训练集)"
_MARK = r"((?:\d{1,3}(?:\.\d{1,10})?|\.\d{1,10})\s*[%％]?)"
_ZH_MARKS = rf"分别(?:为|是|达到)\s*{_MARK}\s*(?:和|与|、)\s*{_MARK}"
_EN_NAMES = rf"({_NAME}) and ({_NAME}) "
_EN_SET = r"(validation|test|training)"
_EN_END = r",? respectively"


def _parallel(sentence: str) -> tuple[str, str] | None:
    """只展开有显式对应词、两个对象和两个数值的完整陈述。"""
    if match := re.fullmatch(
        rf"{_SUBJECT}\s*在\s*{_ZH_SET}(?:和|与|、){_ZH_SET}上?的?\s*"
        rf"{_METRIC}\s*" + _ZH_MARKS,
        sentence,
    ):
        return (
            f"{match[1]}在{match[2]}的{match[4]}为{match[5]}",
            f"{match[1]}在{match[3]}的{match[4]}为{match[6]}",
        )
    if match := re.fullmatch(
        rf"{_SUBJECT} {_VERB} {_MARK} and {_MARK} {_METRIC} on the "
        rf"{_EN_SET} and {_EN_SET} sets" + _EN_END,
        sentence,
    ):
        return (
            f"{match[1]} reached {match[2]} {match[4]} on the {match[5]} set",
            f"{match[1]} reached {match[3]} {match[4]} on the {match[6]} set",
        )
    if match := re.fullmatch(
        _ZH_NAMES + r"分别训练了?\s*([1-9]\d{0,7})\s*轮?\s*(?:和|与|、)\s*"
        r"([1-9]\d{0,7})\s*轮",
        sentence,
    ):
        return f"{match[1]}训练了{match[3]}轮", f"{match[2]}训练了{match[4]}轮"
    if match := re.fullmatch(
        _EN_NAMES + r"(?:were trained|trained) for ([1-9]\d{0,7})(?: epochs?)? and "
        r"([1-9]\d{0,7}) epochs?" + _EN_END,
        sentence,
    ):
        return (
            f"{match[1]} trained for {match[3]} epochs",
            f"{match[2]} trained for {match[4]} epochs",
        )
    if match := re.fullmatch(
        _ZH_NAMES + rf"(?:在\s*{_ZH_SET}上?)?的?准确率" + _ZH_MARKS, sentence
    ):
        split = f"在{match[3]}" if match[3] else ""
        return (
            f"{match[1]}{split}准确率为{match[4]}",
            f"{match[2]}{split}准确率为{match[5]}",
        )
    if match := re.fullmatch(
        rf"({_NAME})\s*在\s*{_ZH_SET}(?:和|与|、){_ZH_SET}上?的?准确率" + _ZH_MARKS,
        sentence,
    ):
        return (
            f"{match[1]}在{match[2]}准确率为{match[4]}",
            f"{match[1]}在{match[3]}准确率为{match[5]}",
        )
    if match := re.fullmatch(
        _EN_NAMES + rf"(?:achieved|reached) {_MARK} and {_MARK} accuracy"
        rf"(?: on the {_EN_SET} set)?" + _EN_END,
        sentence,
    ):
        split = f" on the {match[5]} set" if match[5] else ""
        return (
            f"{match[1]} reached {match[3]} accuracy{split}",
            f"{match[2]} reached {match[4]} accuracy{split}",
        )
    if match := re.fullmatch(
        rf"({_NAME}) (?:achieved|reached) {_MARK} and {_MARK} accuracy on the "
        rf"{_EN_SET} and {_EN_SET} sets" + _EN_END,
        sentence,
    ):
        return (
            f"{match[1]} reached {match[2]} accuracy on the {match[4]} set",
            f"{match[1]} reached {match[3]} accuracy on the {match[5]} set",
        )
    return None


def statement_pair(sentence: str) -> tuple[str, str] | None:
    """只拆两个完整分句，保留十进制小数点，不提取长段中的局部证据。"""
    parts = re.split(r"\. |[。；;，]\s*", sentence, maxsplit=2)
    if len(parts) == 2:
        return parts[0], parts[1]
    return _parallel(sentence) if len(parts) == 1 else None


@dataclass(frozen=True)
class _Score:
    """同一条陈述中的模型、数据划分和分数，保留原始显示精度。"""

    model: str
    split: str
    ratio: Decimal
    raw: str
    condition: str = ""
    metric: str = "准确率"
    averaged: bool = False

    @property
    def subject(self) -> str:
        """返回包含已知划分的可读对象名称。"""
        return f"{self.model} {self.split or self.condition}".strip()


def _parse(sentence: str) -> _Score | None:
    """仅接受百分比或显式小数比例，拒绝裸整数和越界数值。"""
    for pattern in _ACCURACY + _F1_PATTERNS:
        match = pattern.fullmatch(sentence)
        if not match or not named_model(match["name"]):
            continue
        value = match["value"]
        unit = match["percent"] or ""
        if not unit and "." not in value:
            return None
        ratio = Decimal(value).scaleb(-2 if unit else 0)
        if not 0 <= ratio <= 1:
            return None
        split = match.groupdict().get("split") or ""
        condition = ""
        if match.groupdict().get("switch"):
            condition = match["switch"] + match["feature"]
        label = match.groupdict().get("metric")
        name = match["name"]
        return _Score(
            "最佳模型" if re.fullmatch(_BEST, name) else name,
            _LABELS.get(split, split),
            ratio,
            value + unit,
            condition,
            _metric(label) if label else "准确率",
            bool(match.groupdict().get("average")),
        )
    return None


def _pair(sentence: str) -> tuple[_Score, _Score] | None:
    r"""解析两个分句，显式绝对降幅须满足 \(d=r_1-r_2\)。"""
    pair = statement_pair(sentence)
    if pair:
        first, second = map(_parse, pair)
        if first and first.condition and not second and "，" in sentence:
            second = _parse(f"{first.model} {pair[1]}")
    elif match := _F1_CLAUSES.fullmatch(sentence):
        first = _parse(f"{match['name']} reached {match['first']}")
        second = _parse(f"{match['name']} reached {match['second']}")
        if not first or not second or first.metric == "准确率":
            return None
        if match["value"]:
            # 百分比可能表示相对变化。
            if (
                match["percent"]
                or _metric(match["metric"]) != first.metric
                or Decimal(match["value"]) != first.ratio - second.ratio
            ):
                return None
    else:
        return None
    if not first or not second or first.metric != second.metric:
        return None
    if first.metric != "准确率" and (
        first.model != second.model or first.split == second.split
    ):
        return None
    if first.condition or second.condition:
        if (
            first.model != second.model
            or not first.condition
            or not second.condition
            or first.condition[2:] != second.condition[2:]
            or first.condition.startswith("启用") == second.condition.startswith("启用")
        ):
            return None
    return first, second


def _different(first: _Score, second: _Score) -> bool:
    """按两项分数中较粗的显示精度判断差异，临界点保守放行。"""
    precision = Decimal(1).scaleb(
        max(first.ratio.as_tuple().exponent, second.ratio.as_tuple().exponent)
    )
    return abs(first.ratio - second.ratio) > precision / 2


def inconsistent_score(message: str, fact: str, sentence: str) -> bool:
    """仅当正文与已由完整摘录直接支持的同一项分数矛盾时返回真。"""
    free, cited = _parse(message), _parse(fact)
    if (
        not free
        or not cited
        or free.subject != cited.subject
        or free.metric != cited.metric
    ):
        return False
    source = _parse(sentence)
    values = (source,) if source else _pair(sentence) or ()
    if free.metric != "准确率":
        # F1 仅处理双划分间的数值挪用，不将单项差异视为矛盾。
        if free.averaged or cited.averaged or len(values) != 2:
            return False
        if not any(v.subject != free.subject and v.ratio == free.ratio for v in values):
            return False
    own = [
        value
        for value in values
        if value.subject == cited.subject
        and value.metric == cited.metric
        and not value.averaged
    ]
    return (
        len(own) == 1
        and own[0].ratio == cited.ratio
        and _different(free, own[0])
        and _different(free, cited)
    )


def score_conflict(statement: str, sentence: str) -> dict[str, str] | None:
    r"""识别同划分换模型、同模型换划分的明确分数错配。

    Parameters
    ----------
    statement
        一条事实陈述，已去除末尾句号。
    sentence
        完整本地摘录，只有两个分句都明确给出结果才参与判断。

    Returns
    -------
    dict or None
        错误码及可回查的两个原始分数。无法消除歧义时不阻断。

    Notes
    -----
    百分数按 \(r=p/100\) 换算。设正文和本对象原值的十进制末位单位
    为 \(u_c,u_s\)。只有正文精确命中另一对象，而且
    \(|r_c-r_s|>\max(u_c,u_s)/2\) 时才报告冲突。
    """
    claim = _parse(statement)
    pair = _pair(sentence) if claim else None
    if not claim or not pair or claim.metric != pair[0].metric or claim.averaged:
        return None
    first, second = pair
    for own, other in ((first, second), (second, first)):
        if own.subject != claim.subject or own.averaged:
            continue
        if other.ratio != claim.ratio:
            continue
        if not _different(own, claim):
            return None
        if own.condition:
            reason = "accuracy_ablation_conflict"
        elif (
            own.split == other.split and own.model.casefold() != other.model.casefold()
        ):
            reason = "accuracy_model_conflict"
        elif (
            own.model == other.model
            and own.split
            and other.split != own.split
            and other.split
        ):
            reason = (
                "accuracy_split_conflict"
                if own.metric == "准确率"
                else "f1_split_conflict"
            )
        else:
            return None
        return {
            "reason": reason,
            "message": (
                f"正文把 {claim.raw} 归给了 {own.subject}。"
                f"原文中 {own.subject} 的{own.metric}为 {own.raw}，"
                f"{other.subject} 的{'交叉验证平均' if other.averaged else ''}"
                f"{other.metric}为 {other.raw}，请核对归属。"
            ),
        }
    return None
