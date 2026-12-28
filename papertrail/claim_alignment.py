"""在局部分句中对齐对象、实验条件和谓词，只提供可追溯的复核提示。"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

from papertrail.number_review import unmatched_numbers

_BOUNDARY = re.compile(
    r"[。！？!?\n;；，]|,(?!\d)|\.(?=\s|$)|\b(?:but|whereas|while)\b|"
    r"\band\s+(?=(?:latency|throughput|memory|peak memory|response time)\b)",
    re.I,
)
_DATASET = re.compile(
    r"(?:数据集|\bdata[ -]?set\b)\s*[:：]?\s*[‘“\"']?([a-z][a-z0-9_-]*)", re.I
)
_GROUP_LABEL = re.compile(
    r"(?<![a-zA-Z0-9_-])([A-Z][a-zA-Z0-9_-]{0,15})\s*组(?!合|成|件|装|织)"
)
_METRIC = {
    "准确率": r"准确率|精度|\baccuracy\b",
    "耗时": r"耗时|训练时间|\b(?:runtime|training time)\b",
    "召回率": r"召回率|\brecall\b",
    "损失": r"损失|\bloss\b",
    "延迟": r"延时|延迟|时延|响应时间|\b(?:latency|response time)\b",
    "吞吐量": r"吞吐量?|\bthroughput\b",
    "内存": r"内存|显存|\bmemory\b",
    "加速比": r"加速比|\bspeedup\b",
}
_STAT = {
    "平均值": r"平均|均值|\b(?:mean|average)\b",
    "中位数": r"中位数|\bmedian\b|(?<![a-z0-9])p50(?![a-z0-9])",
    **{
        f"P{n}": rf"(?<![a-z0-9])(?:p{n}|{n}th percentile)(?![a-z0-9])|第?{n}百分位"
        for n in (90, 95, 99)
    },
}
_DEVICE = re.compile(
    r"(?<![a-z0-9])(?:cpu|gpu|tpu|a(?:10|30|40|100|800)|h(?:100|200|800)|v100)"
    r"(?![a-z0-9])",
    re.I,
)
_SINGLE = re.compile(
    r"只(?:运行|测试|测量)了?(?:一|1)次|仅(?:做了?)?一次|"
    r"\b(?:only one|a single) (?:run|trial|measurement)\b",
    re.I,
)
_REPEATED = re.compile(
    r"多次(?:运行|测量|测试)|重复(?:运行|测试)|"
    r"\b(?:repeated|multiple) (?:runs|trials|measurements)\b",
    re.I,
)
_UP = re.compile(
    r"提高|提升|增加|上升|\b(?:increas|improv|rais)(?:e|es|ed|ing)\b", re.I
)
_DOWN = re.compile(
    r"下降|降低|减少|下滑|\b(?:decreas|reduc|declin)(?:e|es|ed|ing)\b|\bdrop(?:s|ped)?\b",
    re.I,
)
_NEG = re.compile(
    r"未(?!来)|没有|并非|不曾|不(?:显著|明显|再)?(?:提高|提升|下降|增加|降低)|"
    r"\b(?:not(?! only)|never|no)\b",
    re.I,
)
_CAUSE = re.compile(
    r"导致|引起|造成|因果效应|\b(?:causes?|caused|leads? to|led to|causal effect)\b",
    re.I,
)
_HEDGE = re.compile(
    r"未能|不能|不会|无法|不足以|不代表|不意味|不一定|可能|未必|并非|没有证据|"
    r"\b(?:cannot|may|might|could|no evidence)\b",
    re.I,
)
_ASSOCIATION = re.compile(
    r"相关性|相关联|呈.{0,3}相关|与.{1,25}相关|\b(?:correlat\w*|associat\w*)\b",
    re.I,
)
_ALL = re.compile(r"全部|所有|各个|每个|\b(?:all|every)\b", re.I)
_BEST = re.compile(r"最优|最佳|优于基线|\b(?:best|outperforms?)\b", re.I)
_EXCEPTION = re.compile(
    r"低于基线|差于基线|未(?:能)?超过基线|不是最优|并非最优|"
    r"\b(?:underperforms?|below (?:the )?baseline|not (?:the )?best)\b",
    re.I,
)
_RESULT = re.compile(
    r"百分之[零一二三四五六七八九十百\d]|\d\s*(?:[%％]|(?:个)?百分点|"
    r"(?:percent(?:age)?(?:\s+points?)?|pct|p\.?p\.?)"
    r"(?![a-z0-9_]))",
    re.I,
)
_MILLISECONDS = re.compile(
    r"\d\s*(?:毫秒|(?:ms|msecs?|milliseconds?)(?![a-z0-9_]))", re.I
)
_TIME_METRIC = re.compile(
    r"延迟|时延|延时|耗时|推理时间|响应时间|运行时间|"
    r"\b(?:latency|runtime|inference time|response time|elapsed time)\b|"
    r"(?<![a-z0-9])p(?:50|90|95|99)(?![a-z0-9])",
    re.I,
)
_INTENT = re.compile(
    r"希望|计划|打算|目标(?:是|为)|偏好|喜欢|倾向于|请.{0,20}(?:设为|调到|设置)|"
    r"\b(?:prefer|preference|aim(?:ing)? (?:to|for)|plan to|goal is|hope to)\b",
    re.I,
)
_PROGRESS = re.compile(
    r"读完|已读|已完成|进度|预算(?:只)?(?:剩|余|已)|下载(?:了|到)|"
    r"\b(?:progress|budget remaining)\b|[%％]\s*(?:done|complete)\b",
    re.I,
)
_OBSERVED = re.compile(
    r"测得|实测|论文(?:中)?报告|复现的结果|"
    r"(?:采用|复核|复用|对比|参考).{0,25}(?:达到|为)\s*\d+(?:\.\d+)?\s*[%％]"
    r"\s*的(?:基线|模型|方法)|"
    r"\b(?:measured|reported|observed|paper reports)\b",
    re.I,
)
_MEASUREMENT = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)\s*"
    r"(毫秒|ms|msecs?|milliseconds?|秒|s|seconds?|[gmk]i?b|requests/s|tokens/s|"
    r"qps|fps|倍|x|×)(?![a-z0-9_])",
    re.I | re.ASCII,
)
_ALIASES = {
    "毫秒": "ms",
    "msec": "ms",
    "msecs": "ms",
    "milliseconds": "ms",
    "millisecond": "ms",
    "秒": "s",
    "second": "s",
    "seconds": "s",
    "倍": "x",
    "×": "x",
}
_FROM_TO = re.compile(r"(?:从|\bfrom\b).{1,50}(?:降至|升至|变为|到|\bto\b)", re.I)


def _measurements(text: str) -> list[tuple[str, str]]:
    """统一显式单位别名，不对不同量纲、单位或倍数做数值换算。"""
    return [
        (m[1], _ALIASES.get(m[2].lower(), m[2].lower()))
        for m in _MEASUREMENT.finditer(text)
    ]


def _devices(part: str) -> set[str]:
    """有显卡型号时避免用通用 GPU 标签混同不同型号。"""
    devices = {m[0].lower() for m in _DEVICE.finditer(part)}
    if devices - {"gpu", "cpu", "tpu"}:
        devices.discard("gpu")
    return devices


def _compatible_device(device: str, other: set[str]) -> bool:
    """通用显卡称呼可与具体型号匹配，CPU 和 TPU 保持独立。"""
    graphics = other - {"cpu", "tpu"}
    return bool(
        device in other
        or (device == "gpu" and graphics)
        or ("gpu" in graphics and device not in {"cpu", "tpu"})
    )


def _parts(text: str) -> Iterator[tuple[int, str]]:
    """按文本顺序产生分句，保留从零开始的原始位置。"""
    start = 0
    for m in _BOUNDARY.finditer(text):
        if m.start() > start:
            yield start, text[start : m.start()]
        start = m.end()
    if start < len(text):
        yield start, text[start:]


def _universal(text: str) -> bool:
    """仅标记显式全称最优断言。"""
    return bool(
        _ALL.search(text)
        and _BEST.search(text)
        and not re.search(
            r"并非|不一定|不是|未必|无法|不能|没有|不在|除外|除了|"
            r"\b(?:not|never|no|except)\b",
            text,
            re.I,
        )
    )


def _cause(text: str) -> str | None:
    """取明确因果谓词前的局部主语，排除临近否定和保留词。"""
    for m in _CAUSE.finditer(text):
        prefix = text[max(0, m.start() - 60) : m.start()]
        if not (_HEDGE.search(prefix) or _NEG.search(prefix) or prefix.endswith("不")):
            return prefix.strip().casefold()
    return None


def unbound_notes(text: str) -> list[str]:
    """标注需要出处的候选位置，不借用其他事实的引用。

    Notes
    -----
    进度与偏好只在局部分句内过滤，保留同句提及的已报告结果。毫秒值
    还需有时间指标，避免把普通定时器设置标成实验结果。
    """
    notes = []
    for start, part in _parts(text):
        if (_INTENT.search(part) or _PROGRESS.search(part)) and not _OBSERVED.search(
            part
        ):
            continue
        if (
            _RESULT.search(part)
            or (_MILLISECONDS.search(part) and _TIME_METRIC.search(part))
            or (
                _MEASUREMENT.search(part)
                and re.search(
                    r"吞吐|显存|内存|加速|延迟|耗时|\b(?:throughput|memory|speedup|latency|runtime)\b",
                    part,
                    re.I,
                )
            )
            or _universal(part)
            or _cause(part) is not None
            or (
                (_UP.search(part) or _DOWN.search(part))
                and any(re.search(p, part, re.I) for p in _METRIC.values())
            )
        ):
            notes.append(f"未绑定出处 · 正文字符 {start + 1} 起 · {part.strip()[:90]}")
            if len(notes) >= 6:
                break
    return notes


def _trend(text: str) -> tuple[int, bool] | None:
    """只解析单一增减谓词，避免把多重比较压成一个方向。"""
    # “没有导致提高”否定的是因果关系，不等于“没有提高”。
    if _CAUSE.search(text) and _cause(text) is None:
        return None
    matches = [(s, m) for s, p in ((1, _UP), (-1, _DOWN)) for m in p.finditer(text)]
    if len(matches) != 1:
        return None
    direction, m = matches[0]
    prefix = text[max(0, m.start() - 22) : m.start()]
    return direction, bool(
        _NEG.search(prefix) or re.search(r"不(?:显著|明显|再)?$", prefix)
    )


@dataclass(frozen=True)
class _Clause:
    """存储单条摘录内的分句位置及可见条件。"""

    location: str
    text: str
    tags: tuple[set[str], ...]
    trend: tuple[int, bool] | None
    cause: str | None


def alignment_warnings(
    text: str, quotes: list[str], groups: tuple[dict[str, str], ...]
) -> list[str]:
    """仅在可比的局部条件和谓词之间检查冲突。

    Parameters
    ----------
    text : str
        单条结构化结论。
    quotes : list[str]
        已逐字核对的本条摘录。
    groups : tuple
        共享的实验条件模式，组内为互斥取值。

    Returns
    -------
    list[str]
        含正文和摘录位置的提示，位置从一开始，空列表不表示证明成立。
    """

    def tags(part: str) -> tuple[set[str], ...]:
        datasets = {
            m[1].casefold()
            for m in _DATASET.finditer(part)
            if m[1].casefold()
            not in {"was", "is", "has", "on", "with", "and", "the", "of"}
        }
        return (
            datasets,
            _devices(part),
            *(
                {k for k, p in group.items() if re.search(p, part, re.I)}
                for group in (_STAT, *groups, _METRIC)
            ),
            {m[1] for m in _GROUP_LABEL.finditer(part)},
        )

    clauses = [
        _Clause(f"引文{i}字符{start + 1}", part, tags(part), _trend(part), _cause(part))
        for i, q in enumerate(quotes, 1)
        for start, part in _parts(q)
    ]
    warnings = []
    for start, part in _parts(text):

        def warn(reason: str, source: _Clause) -> None:
            warnings.append(
                f"{reason} · 正文字符{start + 1} / {source.location} · "
                f"{source.text.strip()[:90]}"
            )

        if _universal(part):
            counter = next((c for c in clauses if _EXCEPTION.search(c.text)), None)
            if counter:
                warn("全称结论需核对，摘录存在例外", counter)
        if _REPEATED.search(part) and not (_HEDGE.search(part) or _NEG.search(part)):
            single = next((c for c in clauses if _SINGLE.search(c.text)), None)
            if single and not any(_REPEATED.search(c.text) for c in clauses):
                warn("重复实验需核对，摘录仅提及单次运行", single)
        trend = _trend(part)
        subject = _cause(part)
        if subject is not None:
            assoc = [c for c in clauses if _ASSOCIATION.search(c.text)]
            # 相关性句若已点名同一主语，其他主语的因果句不能抵消提示。
            targeted = [c for c in assoc if subject and subject in c.text.casefold()]
            if assoc and not any(
                c.cause is not None
                and (not trend or trend == c.trend)
                and (not targeted or subject in c.cause)
                for c in clauses
            ):
                warn("因果措辞需核对，引文提到相关性", (targeted or assoc)[0])

        local = clauses
        for index, keys in enumerate(tags(part)):
            if len(keys) != 1:
                continue
            named = [c for c in local if c.tags[index]]
            if not named:
                continue
            matched = [c for c in named if keys & c.tags[index]]
            if index == 1 and not matched:
                device = next(iter(keys))
                matched = [
                    c for c in named if _compatible_device(device, c.tags[index])
                ]
            if not matched:
                if index <= 2:
                    warn(
                        ("数据集名称", "硬件条件", "统计口径")[index] + "需核对",
                        named[0],
                    )
                local = []
                break
            local = matched
        if not local:
            continue
        values = _measurements(part)
        if values:
            seen = [(c, _measurements(c.text)) for c in local]
            for value, unit in values:
                peers = [c for c, items in seen if any(v == value for v, _ in items)]
                if peers and not any((value, unit) in items for _, items in seen):
                    warn(f"数值 {value} 的单位需核对", peers[0])
                    break
            if len(values) == 2 and values[0] != values[1] and _FROM_TO.search(part):
                ordered = [(c, items) for c, items in seen if _FROM_TO.search(c.text)]
                if ordered and all(items == values[::-1] for _, items in ordered):
                    warn("变化起点与终点顺序相反", ordered[0][0])
        if len(local) < len(clauses):
            missing = unmatched_numbers(part, [c.text for c in local])
            if missing and not unmatched_numbers(part, quotes):
                warn("对象或条件对应分句未见 " + "、".join(missing), local[0])
        if trend and not _HEDGE.search(part):
            peers = [c for c in local if c.trend]
            if peers and all(c.trend != trend for c in peers):
                if all(c.trend[0] == trend[0] for c in peers):
                    warn("增减断言的否定措辞需核对", peers[0])
                elif not trend[1] and all(not c.trend[1] for c in peers):
                    warn("增减方向需核对", peers[0])
    return warnings
