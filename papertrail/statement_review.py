"""事实句与已定位摘录的局部条件、数值及因果措辞对照。"""

from __future__ import annotations

import re

from papertrail.claim_alignment import alignment_warnings
from papertrail.number_review import unmatched_numbers

_GROUPS = (
    {
        "训练集": r"训练集|\btrain(?:ing)? (?:set|split|data)\b",
        "验证集": r"验证集|\b(?:val|validation|dev) (?:set|split|data)\b",
        "测试集": r"测试集|\btest(?:ing)? (?:set|split|data)\b",
    },
    {
        "源域": r"源域|\bsource[ -]domain\b",
        "目标域": r"目标域|\btarget[ -]domain\b",
    },
    {
        "零样本": r"零样本|\bzero[ -]shot\b",
        "少样本": r"少样本|小样本|\bfew[ -]shot\b",
    },
)


def statement_warnings(text: str, quotes: list[str]) -> list[str]:
    """列出原文未复现的数字、对立实验条件与因果升级线索。

    Parameters
    ----------
    text : str
        单条结构化事实的原始陈述。
    quotes : list[str]
        仅限该条事实经逐字校验的摘录，不从其他事实借用。

    Returns
    -------
    list[str]
        非阻断的复核提示，空列表不表示语义通过。
    """
    warnings = []
    absent = unmatched_numbers(text, quotes)
    if absent:
        warnings.append("引文未复现数值或百分比类型 · " + "、".join(absent))
    for group in _GROUPS:
        claimed = {k for k, p in group.items() if re.search(p, text, re.I)}
        found = {
            k for k, p in group.items() if any(re.search(p, q, re.I) for q in quotes)
        }
        if found and claimed - found:
            warnings.append(
                "条件需核对 · 正文写到 "
                + "、".join(sorted(claimed - found))
                + "，引文提到 "
                + "、".join(sorted(found))
                + "。请补充对应条件下的证据，或核对正文中的条件。"
            )
        if len(claimed) == 1 and claimed <= found and not absent:
            term = next(iter(claimed))
            aligned = [q for q in quotes if re.search(group[term], q, re.I)]
            elsewhere = unmatched_numbers(text, aligned)
            if elsewhere:
                warnings.append(
                    f"数值与条件分属不同引文 · {term} 对应摘录未见 "
                    + "、".join(elsewhere)
                )
    warnings.extend(alignment_warnings(text, quotes, _GROUPS))
    return warnings
