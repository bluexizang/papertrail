"""按受限语法读取 LaTeX 表格行，不执行 TeX 或展开自定义宏。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

_WRAPPER = re.compile(r"\\(?:textbf|mathbf|underline|mathrm|text)[ \t]*\{")
_PLUS_MINUS = re.compile(r"\\pm(?![a-zA-Z])")
_NUMBER = r"[+−-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+−-]?[0-9]+)?"
_VALUE = re.compile(
    rf"(?P<mean>{_NUMBER})\s*(?P<unit>%)?"
    rf"(?:\s*±\s*(?P<spread>{_NUMBER})\s*(?P<end_unit>%)?)?"
)
_CONTROL = re.compile(r"[\x00-\x08\x0a-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff]")
_END = re.compile(r"\\\\\s*(?:\\hline\s*)?(?:%.*)?")
_ESCAPES = {r"\&": "&", r"\%": "%", r"\_": "_", r"\,": " ", r"\;": " "}


@dataclass(frozen=True)
class TableCell:
    """方法名称、原始均值、可选样本标准差和显式百分号标记。"""

    method: str
    mean: Decimal
    spread: Decimal | None
    percent: bool


def _cells(line: str) -> list[str]:
    """单次扫描分列，限制嵌套并拒绝未识别的控制序列。"""
    cells: list[str] = []
    current: list[str] = []
    closers: list[str] = []
    i = 0
    while i < len(line):
        char = line[i]
        pair = line[i : i + 2]
        if char == "%":
            break
        if pair == r"\\":
            if not _END.fullmatch(line, i):
                raise ValueError("仅支持单行表格。")
            break
        if char == "&":
            if closers:
                raise ValueError("不支持跨列格式。")
            cells.append("".join(current).strip())
            current.clear()
            i += 1
            continue
        if pair in _ESCAPES:
            current.append(_ESCAPES[pair])
            i += 2
            continue
        if _PLUS_MINUS.match(line, i):
            current.append("±")
            i += 3
            continue
        wrapper = _WRAPPER.match(line, i)
        if wrapper:
            closers.append("}")
            i = wrapper.end()
        elif char == "}" or pair == r"\)" or (char == "$" and "$" in closers):
            closer = pair if char == "\\" else char
            if not closers or closers.pop() != closer:
                raise ValueError("表格标记未配对。")
            i += len(closer)
        elif char == "$" or pair == r"\(":
            if "$" in closers or r"\)" in closers or pair == "$$":
                raise ValueError("不支持嵌套数学环境。")
            closers.append("$" if char == "$" else r"\)")
            i += 1 if char == "$" else 2
        else:
            if char in "\\{#^_":
                raise ValueError("表格含不支持的标记或命令。")
            current.append(" " if char == "~" else char)
            i += 1
            continue
        if len(closers) > 16:
            raise ValueError("表格格式嵌套过深。")
        if cells:
            # 不允许相邻的格式块把两个数拼成一个数。
            current.append(" ")
    if closers:
        raise ValueError("表格标记未配对。")
    cells.append("".join(current).strip())
    return cells


def _decimal(value: str) -> Decimal:
    """保留十进制精度并限制有效位与调整指数。"""
    if len(value) > 128:
        raise ValueError("表格数值过长。")
    try:
        number = Decimal(value.replace("−", "-"))
    except InvalidOperation:
        raise ValueError("表格数值无效。") from None
    if (
        not number.is_finite()
        or len(number.as_tuple().digits) > 40
        or abs(number.adjusted()) > 100
    ):
        raise ValueError("表格数值超出精度或指数范围。")
    return number


def parse_row(line: str, column: int) -> TableCell:
    """从单行 LaTeX 表格中提取首列方法名和指定列数值。

    Parameters
    ----------
    line : str
        最长 8192 字符的物理行。裸百分号开始注释，显示百分号必须转义。
    column : int
        从 1 开始计数，首列是方法名，因此数值列最小为 2。

    Returns
    -------
    TableCell
        保留表中数值，不做百分比换算。约定正负号后为样本标准差，
        其实际含义仍需按表注复核。

    Raises
    ------
    ValueError
        列号或内容不合法、格式不受支持、数值超过 40 位有效数字或
        调整指数绝对值超过 100。错误不回显输入内容。
    """
    if type(column) is not int or column < 2:
        raise ValueError("数值列号须为从 2 开始的整数。")
    if not isinstance(line, str) or len(line) > 8192:
        raise ValueError("表格行无效或过长。")
    line = line.removesuffix("\n").removesuffix("\r")
    if _CONTROL.search(line):
        raise ValueError("表格必须为单行且不能含控制字符。")
    cells = _cells(line)
    if not cells[0] or column > len(cells):
        raise ValueError("方法名为空或指定列不存在。")
    match = _VALUE.fullmatch(cells[column - 1])
    if not match:
        raise ValueError("指定列需为均值或均值加减标准差。")
    spread = _decimal(match["spread"]) if match["spread"] else None
    if spread is not None and spread < 0:
        raise ValueError("样本标准差不可为负数。")
    return TableCell(
        method=cells[0],
        mean=_decimal(match["mean"]),
        spread=spread,
        percent=bool(match["unit"] or match["end_unit"]),
    )
