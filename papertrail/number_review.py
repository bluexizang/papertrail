"""对照事实句和引文中的显式数值，提供本地复核提示。"""

from __future__ import annotations

import re
from collections.abc import Iterator
from decimal import Decimal, InvalidOperation

# 只略去整数型文献编号。方括号中的整数向量也可能被误认为引用。
_REFERENCE = re.compile(r"\[\s*\d+(?:\s*[,，;；–—-]\s*\d+)*\s*\]")
_TOKEN = re.compile(
    r"(?<![A-Za-z0-9_.])(?<![A-Za-z_][+-])"
    r"(?P<number>[+−-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
    r"(?:[eE][+−-]?\d+)?)"
    r"(?:\s*(?P<points>(?:个\s*)?百分点|percentage\s+points?|p\.?p\.?)(?![a-z_])"
    r"|\s*(?P<percent>[%％]|percent(?:age)?(?![a-z_])))?"
    r"(?![a-z_0-9]|\.\d)",
    re.IGNORECASE | re.ASCII,
)


def _tokens(text: str) -> Iterator[tuple[str, Decimal, str]]:
    """提取原始写法、十进制数值和百分比类型。"""
    for match in _TOKEN.finditer(_REFERENCE.sub(" ", text)):
        number = match["number"].replace(",", "").replace("−", "-")
        try:
            value = Decimal(number)
        except InvalidOperation:
            # 超出 Decimal 可表示范围的指数不参与本地比较。
            continue
        unit = match.lastgroup or "number"
        yield match[0], value, unit


def unmatched_numbers(text: str, quotes: list[str]) -> list[str]:
    """列出事实句中未在任一引文复现的显式数值。

    Parameters
    ----------
    text : str
        需要复核的事实句。
    quotes : list[str]
        该条事实对应的原始文本引文。

    Returns
    -------
    list[str]
        按首次出现顺序保留原始写法及百分比或百分点后缀，重复写法仅返回一次。

    Notes
    -----
    只比较十进制数值和百分比类型，不进行比例换算或推算差值。英文逗号
    视作千分符。尽量跳过英文标识符和方括号引文编号。未处理汉字数字、
    隐含单位、复杂公式和图片。数值相同无法证明指标、对象或实验条件相同。
    """
    observed = {(value, unit) for quote in quotes for _, value, unit in _tokens(quote)}
    return list(
        dict.fromkeys(
            raw for raw, value, unit in _tokens(text) if (value, unit) not in observed
        )
    )
