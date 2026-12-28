"""在当前论文范围内按目的精读，选区通过无正文的定位码重新打开。"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from itertools import islice
from textwrap import indent
from typing import Any

from papertrail.projects import ProjectStore

_PURPOSES = {
    "速读": (
        ("任务", r"\b(?:task|problem|propose|aim)\w*|任务|问题|提出|旨在"),
        ("结果", r"\b(?:outperform|achiev|improv|result)\w*|提升|结果|达到|%"),
        "这段解决哪个任务？找出比较对象和指标，用一句话写下结果及适用范围。",
    ),
    "入门": (
        (
            "定义",
            r"\b(?:denotes?|defined?|refers? to|means?|where)\b|表示|称为|定义|其中",
        ),
        (
            "输入输出",
            r"\b(?:inputs?|outputs?|predict\w*|features?)\b|输入|输出|特征|预测",
        ),
        "先找选中符号或名词的定义，再给出一个输入和预期输出。哪些单位仍不清楚？",
    ),
    "方法": (
        ("目标", r"\b(?:loss|objective|optimi\w+|minimi\w+)\b|损失|目标|优化|最小化"),
        ("运算", r"[=∑∂]|\\(?:sum|frac)|梯度|更新|计算|gradient|update"),
        "沿选区标出输入、运算和输出，逐项核对形状、求和维度与梯度流向。",
    ),
    "复现": (
        (
            "数据与划分",
            r"\b(?:dataset|split|validation|train set)\w*|数据集|划分|验证集",
        ),
        (
            "训练参数",
            r"\b(?:epochs?|seeds?|batch|learning rate|adam\w*)\b|轮数|种子|批量|学习率",
        ),
        "把上面的数据、划分和训练参数抄入配置。核对选区系数、归一化及随机种子，"
        "缺项先查附录。用同一种子对照启用与关闭该项的结果。",
    ),
    "批判": (
        (
            "假设",
            r"\b(?:assum\w*|suppose|require\w*|independent|only)\b|假设|仅限|依赖|要求",
        ),
        (
            "限制或对照",
            r"\b(?:limit\w*|fail\w*|ablat\w*|baseline\w*|without)\b|限制|局限|失败|消融|基线|未验证",
        ),
        "改变上面的假设后，选区对应的结论还成立吗？检查是否有同预算对照、"
        "跨划分结果和反例。未命中线索不能证明作者遗漏。",
    ),
    "创新": (
        (
            "瓶颈",
            r"\b(?:challenge\w*|limit\w*|difficult\w*|future|fail\w*)\b|挑战|瓶颈|局限|失败|未来",
        ),
        (
            "替代方案",
            r"\b(?:instead|alternative\w*|replac\w*|variant\w*|ablat\w*)\b|替代|替换|变体|消融",
        ),
        "只替换选中的一个环节，保留其他条件。写出新预测、最小对照和否定预测的结果。",
    ),
    "写作": (
        (
            "论点",
            r"\b(?:conclud\w*|claim\w*|show\w*|demonstrat\w*)\b|表明|证明|发现|结论",
        ),
        (
            "证据",
            r"\b(?:table|fig(?:ure)?|results?|accuracy)\b|如图|表\s*\d|结果|准确率|%",
        ),
        "按论点、证据和边界组织转述，逐字引文标明页码。核对选区是否足以支撑措辞。",
    ),
}
_MODES = "、".join(_PURPOSES)
_HELP = (
    "用法：/project study 论文ID 片段序号 阅读目的 [起:止或精确原文]\n"
    "/project study open 选区码 [阅读目的] [推导|例子|上下文]\n"
    f"阅读目的：{_MODES}。片段从 1 开始，字符从 0 开始，含起点不含终点。"
)
_STALE = "选区、会话或论文索引已变化，请重新选取。"
_RANGE = re.compile(r"([0-9]{1,8}):([0-9]{1,8})")
_WEIGHT = re.compile(
    r"(?<!\w)(?:λ|\\lambda|lambda)\s*(?:[·*×]|\\cdot)?\s*"
    r"(?:L|loss)(?:_(?:\{[a-z0-9]+\}|[a-z0-9]+))?(?!\w)",
    re.I,
)
_UNSAFE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u2028-\u202e\u2066-\u2069]")
Row = dict[str, Any]


def _hash(data: Any) -> str:
    """定位码只用于检测变化，访问权限仍从当前会话读取。"""
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()[:24]


def _quote(row: Row, number: int, start: int, end: int) -> str:
    """原文均作缩进，不把行首的正文指令混入可执行命令。"""
    location = f"页 {row['page']}"
    if row["page"] == 0:
        lines = re.search(r":l(\d+)-(\d+):c\d+$", row["chunk_id"])
        location = (
            f"文本行块 {int(lines[1])}–{int(lines[2])}" if lines else "无物理页码"
        )
    return f"{location} · #{number} · {row['chunk_id']} · [{start},{end})\n" + indent(
        row["text"][start:end], "│ ", lambda _: True
    )


def _cue(
    rows: list[Row], number: int, begin: int, stop: int, label: str, pattern: str
) -> str:
    """按选区坐标、相交句、同词和片段距离定位阅读线索。

    Parameters
    ----------
    rows, number
        当前有序论文片段与从 1 开始的选中片段号。
    begin, stop
        选中片段内左闭右开的字符区间。
    label, pattern
        阅读目的对应的线索名称和关键词表达式。
    """
    selected = rows[number - 1]["text"][begin:stop]
    regex = re.compile(pattern, re.I)
    best = None
    result = f"{label} · 入库文本未命中此类线索，需另查。"
    for index, row in enumerate(rows, 1):
        text = row["text"]
        for match in re.finditer(r"[^\n]+?(?:[。！？!?]|\.(?=\s)|(?=\n|$))", text):
            sentence = match.group()
            overlaps = index == number and bool(
                text[max(begin, match.start()) : min(stop, match.end())].strip()
            )
            for cue in regex.finditer(sentence):
                center = match.start() + cue.start()
                right = match.start() + cue.end()
                start = max(match.start(), center - 110)
                end = min(match.end(), center + 150)
                if overlaps and center < stop and begin < right:
                    return f"{label} · " + _quote(row, index, start, end)
                if overlaps:
                    rank = (0, max(begin - right, center - stop))
                else:
                    rank = (1 if selected in sentence else 2, abs(index - number))
                if best is None or rank < best:
                    best = rank
                    result = f"{label} · " + _quote(row, index, start, end)
                if not overlaps:
                    break
    return result


def _exercise(selected: str, action: str) -> str:
    r"""演算仅使用辨认出的完整简单项，假设及例值与文章证据分开。

    .. math::
        T=\lambda L,\quad \frac{\partial T}{\partial L}=\lambda,\quad
        \frac{\partial T}{\partial\lambda}=L,\qquad
        \frac{\partial (x-y)^2}{\partial x}=2(x-y).
    """
    term = selected.strip().strip("$").strip()
    derivation = action == "推导"
    if _WEIGHT.fullmatch(term):
        loss = re.search(r"(?:loss|L)(?:_\S+)?$", term, re.I)
        assert loss is not None
        symbol = loss.group()
        if derivation:
            return (
                f"令 T = λ × {symbol}，两因子独立且为标量。固定 λ 时，"
                f"∂T/∂{symbol} = λ；固定 {symbol} 时，∂T/∂λ = {symbol}。"
                f"若只有 {symbol} 依赖 θ，则 ∇θT = λ∇θ{symbol}。"
            )
        return (
            f"假设 λ = 0.2，{symbol} = 3，则 T = 0.2 × 3 = 0.6。"
            "把 λ 改为 0，观察该项贡献降到 0。"
        )
    if re.fullmatch(r"\(x[-−]y\)(?:\^2|\^\{2\}|²)", re.sub(r"\s", "", term)):
        return (
            "令 u = x − y，T = u²。固定 y 时，∂T/∂x = 2u × 1 = 2(x − y)。"
            if derivation
            else "假设 x = 5，y = 3，则 T = (5 − 3)² = 4，∂T/∂x = 4。"
        )
    if re.fullmatch(r"[-−]\s*\\?ln\s*(?:p|\(p\))", term):
        return (
            "若 p > 0，令 T = −ln p，按自然对数求导得 ∂T/∂p = −1/p。"
            if derivation
            else "假设 p = 0.5，则 T = −ln(0.5) ≈ 0.6931，∂T/∂p = −2。"
        )
    return (
        "无法可靠解析该选区。请先核实定义、括号和求和范围，单独选取完整项"
        "（如 λ L_aux、(x-y)^2 或 -ln p）。未生成该式的推导或数值。"
    )


def _follow_up(rows: list[Row], selected: str, mode: str) -> list[str]:
    """仅提示具体需补查的证据；未找到对应词时不声称论文没有做实验。"""
    if mode not in {"批判", "复现"}:
        return []
    questions = []
    if _WEIGHT.fullmatch(selected.strip().strip("$").strip()):
        questions.append("保留同一初值和训练预算，令 λ = 0 后增益是否仍存在？")
    checks = (
        {
            "消融或去除该项的对照": r"消融|去掉|移除|\bablat\w*|\bwithout\b",
            "运行波动": r"标准差|置信区间|±|standard deviation|confidence interval",
        }
        if mode == "批判"
        else {
            "种子": r"种子|\bseeds?\b",
            "批量大小": r"批量|\bbatch\b",
            "停止条件": r"早停|提前停止|轮数|\d+\s*轮|early.stop|\bepochs?\b",
        }
    )
    for label, pattern in checks.items():
        regex = re.compile(pattern, re.I)
        if not any(regex.search(row["text"]) for row in rows):
            questions.append(f"未命中“{label}”相关词，附录或补充材料中能否核实？")
    return ["待查问题 · " + question for question in questions]


def _spans(text: str, selector: str | None) -> list[tuple[int, int]]:
    """精确匹配含重叠出现的短语，歧义时最多给出五个候选。"""
    if selector is None:
        return [(0, len(text))]
    if match := _RANGE.fullmatch(selector):
        start, end = map(int, match.groups())
        if not 0 <= start < end <= len(text) or not text[start:end].strip():
            raise ValueError("字符区间越界或为空。")
        return [(start, end)]
    if not selector.strip() or len(selector) > 512:
        raise ValueError(_HELP)
    hits = re.finditer("(?=" + re.escape(selector) + ")", text)
    spans = [(m.start(), m.start() + len(selector)) for m in islice(hits, 5)]
    if not spans:
        raise ValueError("本片段没有完全相同的原文，请检查大小写或改用字符区间。")
    return spans


def reading_passages(
    store: ProjectStore, paper: str, allowed: list[str] | None
) -> list[Row]:
    """按现时授权读取单篇有序片段，拒绝混篇、异常定位和终端控制符。"""
    from papertrail.project_lookup import _read

    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", paper):
        raise ValueError("论文编号无效。")
    if allowed is not None and paper not in allowed:
        raise ValueError("论文不在当前资料范围内。")
    rows = _read(store.path.with_name("library.sqlite3"), paper)
    if any(
        row["paper_id"] != paper
        or type(row["page"]) is not int
        or row["page"] < 0
        or not isinstance(row["text"], str)
        or _UNSAFE.search(row["text"])
        or not isinstance(row["chunk_id"], str)
        or not row["chunk_id"].strip()
        or not row["chunk_id"].isprintable()
        for row in rows
    ):
        raise ValueError("入库片段定位或文本异常，无法精读。")
    if len({row["chunk_id"] for row in rows}) != len(rows):
        raise ValueError("入库片段定位重复，无法精读。")
    return rows


def selection_command(
    version: str, paper: str, number: int, begin: int, stop: int, purpose: str
) -> str:
    """生成带本次索引版本的可回读命令，重开仍须独立验证授权。"""
    locator = f"{paper}:{number}:{begin}:{stop}:{purpose}"
    return f"/project study open {locator}:{_hash([version, locator])}"


def reading_command(
    store: ProjectStore, thread_id: str, args: list[str], allowed: list[str] | None
) -> str:
    """仅从当前授权论文的本机索引打开精读选区，不保存原文或触发问答。

    Parameters
    ----------
    store, thread_id
        当前项目库及已绑定的会话。
    args
        已分词的 study 命令。重开时定位码末段用于核对会话与论文内容。
    allowed
        当前获准读取的论文，None 表示未限定，空列表禁止读取。

    Returns
    -------
    str
        选区原文、目的相关线索、待查问题及可复制的重开命令。
    """
    project = store.current(thread_id)
    if not project:
        raise ValueError("请先绑定研究项目。")
    if args == ["study"]:
        return _HELP
    if len(args) < 3 or args[0] != "study":
        raise ValueError(_HELP)
    reopen = args[1] == "open"
    action = ""
    selector = None
    if reopen:
        parts = args[2].split(":")
        if len(parts) != 6 or len(args) > 5:
            raise ValueError(_HELP)
        paper, position, start, end, original, checksum = parts
        selector = f"{start}:{end}"
        if not _RANGE.fullmatch(selector) or original not in _PURPOSES:
            raise ValueError(_HELP)
        extra = args[3:]
        if extra and extra[-1] in {"推导", "例子", "上下文"}:
            action = extra.pop()
        if len(extra) > 1:
            raise ValueError(_HELP)
        mode = extra[0] if extra else original
    else:
        if len(args) < 4:
            raise ValueError(_HELP)
        paper, position, mode = args[1:4]
        original = mode
        if len(args) > 4:
            selector = " ".join(args[4:])
    if (
        mode not in _PURPOSES
        or not re.fullmatch(r"[1-9][0-9]{0,7}", position)
        or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", paper)
    ):
        raise ValueError(_HELP)
    rows = reading_passages(store, paper, allowed)
    number = int(position)
    if number > len(rows):
        raise ValueError(_STALE if reopen else "片段序号超出本篇入库范围。")
    version = _hash([project["id"], thread_id, rows])
    row = rows[number - 1]
    text = row["text"]
    if not text.strip():
        raise ValueError("当前片段没有可用的文字。")

    def command(begin: int, stop: int) -> str:
        """保持首次阅读目的，切换后仍可一条命令返回。"""
        return selection_command(version, paper, number, begin, stop, original)

    if reopen and _hash([version, args[2].rsplit(":", 1)[0]]) != checksum:
        raise ValueError(_STALE)
    spans = _spans(text, selector)
    if len(spans) > 1:
        lines = ["原文出现多次，请选择位置（最多显示五处）。"]
        for begin, stop in spans:
            lines.extend(
                [
                    f"选区 [{begin},{stop}) · "
                    + _quote(
                        row, number, max(0, begin - 30), min(len(text), stop + 30)
                    ),
                    command(begin, stop),
                ]
            )
        return "\n".join(lines)
    begin, stop = spans[0]
    selected = text[begin:stop]
    back = command(begin, stop)
    first, second, question = _PURPOSES[mode]
    lines = [
        f"{mode}精读 · 论文 {paper} · 仅本机索引",
        "直接原文 · " + _quote(row, number, begin, stop),
    ]
    if action == "上下文":
        for i in range(max(1, number - 1), min(len(rows), number + 1) + 1):
            passage = rows[i - 1]
            lines.append("上下文原文 · " + _quote(passage, i, 0, len(passage["text"])))
    if action in {"推导", "例子"}:
        lines.append(
            f"教学{action}（额外假设，非论文实测）\n" + _exercise(selected, action)
        )
    lines.append("同篇原文线索（按关键词定位，相关性需核对）")
    for label, pattern in (first, second):
        lines.append(_cue(rows, number, begin, stop, label, pattern))
    lines.extend(
        [
            f"待查问题 · {question}",
            *_follow_up(rows, selected, mode),
            f"返回原选区（{original}）或在命令末尾加阅读目的：{_MODES}",
            back,
            shlex.join(["/project", "read", paper, position]),
            *(f"{back} {mode} {item}" for item in ("推导", "例子", "上下文")),
        ]
    )
    return "\n".join(lines)
