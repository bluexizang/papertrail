"""在当前获准的本地论文中检索可推翻主张的原文线索。"""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from textwrap import indent

from papertrail.project_matrix_auto import _target
from papertrail.project_reading import _UNSAFE
from papertrail.projects import ProjectStore

_HELP = "用法：/project challenge 原主张（请包含具体机制或方法名）"
_MECHANISMS = {
    "教师滑动平均": (
        r"均值教师|动量教师|指数滑动平均教师|教师权重指数平均|EMA\s*教师",
        r"\b(?:mean teacher|momentum teacher|ema teacher)\b",
        r"teacher.{0,40}exponential moving average|"
        r"exponential moving average.{0,40}teacher",
    ),
    "类别中心": (
        r"类(?:别)?原型|原型对齐|原型匹配|原型学习",
        r"类(?:别)?(?:中心|质心|均值)|按类取均值",
        r"\b(?:class[ -](?:prototypes?|centroids?|means?)|prototype alignment)\b",
        r"\bper[ -]class (?:mean|average) (?:features?|embeddings?)\b",
    ),
    "对比目标": (
        r"对比学习|对比损失",
        r"\bcontrastive (?:learning|loss|objective)\b",
        r"\b(?:info[ -]?nce|nt[ -]?xent)\b",
        r"拉近正样本.{0,16}推远负样本",
    ),
    "梯度反转": (
        r"梯度反转|梯度逆转",
        r"\b(?:gradient reversal|grl)\b",
        r"(?:反向传播|回传).{0,12}梯度取负",
    ),
    "样本插值": (
        r"\bmixup\b",
        r"样本(?:线性|凸组合)?插值|样本和标签.{0,12}线性组合",
        r"linear interpolation of (?:training )?(?:examples|samples)",
    ),
    "分布均值匹配": (
        r"最大均值差异|最大平均差异",
        r"\b(?:maximum mean discrepancy|mmd)\b",
        r"核均值嵌入.{0,12}距离",
    ),
    "低秩适配": (
        r"低秩适配|低秩微调",
        r"\blora\b",
        r"\blow[ -]rank (?:adaptation|updates?)\b",
    ),
}
_CONDITIONAL = "消融与对照条件"
_REQUIRE = {
    "异名近似机制": "核对公开时间、输入、更新式和监督信号。"
    "更早工作在相同条件下等价时撤回首创。",
    "标签或选模泄漏": "隔离目标标签和最终测试集，仅用源域验证集选模。"
    "若增益消失，撤回无泄漏增益结论。",
    "预算或划分不一致": "固定数据划分、训练步数和调参次数重跑。"
    "若优势消失，撤回公平比较下的优势。",
    "反例": "复现摘录中的数据条件与指标。若同条件下增益不为正，撤回普遍提升的说法。",
    "更简单解释": "同预算仅保留简单替代项。"
    "若结果在预先约定的容差内持平，撤回复杂机制必要性的结论。",
    _CONDITIONAL: "仅适用于摘录中的组件配置，不能据此否定完整模型。"
    "固定划分、训练预算和其他组件，分别复测完整配置、消融配置及基线。",
}
_SENTENCE = re.compile(r".+?(?:[。！？!?]|\.(?=\s|$)|$)", re.S)
_NEGATIVE = re.compile(
    r"并非|未(?:使用|采用|用|参与|进行|用于|利用|依据|根据|按|选择)|不(?:用|使用|采用|参与|涉及|依据|根据|按)|没有(?:用|使用|采用|根据|利用)|"
    r"无需|是否|假设|可能|禁止|\b(?:without|never|not|no|if|may|might)\b",
    re.I,
)
_TRAIN = re.compile(
    r"训练|微调|监督|选模|选择模型|调参|"
    r"\b(?:train\w*|fine[ -]?tun\w*|select\w*|tun\w*)\b",
    re.I,
)
_TEST = re.compile(
    r"测试集|测试准确率|目标域验证集|"
    r"\b(?:test (?:accuracy|set|data|labels?)|target validation set)\b",
    re.I,
)
_SELECT = re.compile(
    r"选模|选择(?:最佳|模型|检查点|超参数)|调参|早停|\b(?:model selection|"
    r"select\w* (?:the )?(?:best|checkpoint|model)|tun\w*|early stopping)\b",
    re.I,
)
_CONTROL = re.compile(
    r"基线|对照组|对比方法|\b(?:baseline|control group|compared (?:with|to))\b", re.I
)
_BUDGET = re.compile(r"(?<![\d.])(\d{1,8})\s*(轮|步|epochs?\b|steps?\b)", re.I)
_PARALLEL_BUDGET = re.compile(
    r"(?:分别训练了?\s*([0-9]{1,8})\s*([轮步])?\s*(?:和|与|、)\s*"
    r"([0-9]{1,8})\s*([轮步])"
    r"|(?:were trained|trained|ran) for ([0-9]{1,8})(?: (epochs?|steps?))? "
    r"and ([0-9]{1,8}) (epochs?|steps?),? respectively)[。.]?$",
    re.I,
)
_DIFFERENT = re.compile(
    r"(?:预算|划分|训练轮数)(?:并)?不(?:同|一致|相同)|不同的?(?:预算|划分)|"
    r"\b(?:different|unequal|larger|smaller) (?:training )?(?:budgets?|splits?)\b",
    re.I,
)
_FAIL = re.compile(
    r"未(?:能)?(?:提升|改善|超过|优于)|没有(?:提升|改善|增益)|不如基线|"
    r"(?:精度|准确率|性能|得分)(?:反而)?下降|"
    r"\b(?:fail(?:ed|s)? to|did not|does not) (?:improve|outperform)|"
    r"\b(?:no (?:gain|improvement)|underperform\w*|accuracy (?:fell|dropped))\b",
    re.I,
)
_WORSE = re.compile(
    r"(?:精度|准确率|得分)(?:仅?为\s*\d{1,3}(?:\.\d+)?\s*[%％]?\s*[,，]?\s*)?"
    r"低于(?:普通)?基线|"
    r"\b(?:perform(?:ed|s)? worse than|accuracy (?:was|is) lower than) "
    r"(?:the )?baseline\b",
    re.I,
)
_LABEL_DENIAL = re.compile(
    r"\s*(?:(?:不|未|没有)使用(?:目标域?|测试集)标签\s*[,，]\s*(?:但|却|仍)"
    r"|(?:did not|does not) use target labels,\s*but\b)\s*"
    r"(?=(?:仍|却)?(?:在|根据|训练|性能|准确率|精度|未能|使用)|"
    r"(?:trained|used|tuned|performed|failed)\b)",
    re.I,
)
_SIMPLE = re.compile(
    r"仅用|只用|单独使用|简单(?:的)?(?:基线|模型|方法)|移除|去掉|"
    r"\b(?:simpler|alone|only using|using only|removing)\b",
    re.I,
)
_PARITY = re.compile(
    r"持平|相当|复现增益|同等效果|达到相同|"
    r"\b(?:matches|matched|on par|equally well|same accuracy)\b",
    re.I,
)
_CHANGE = re.compile(
    r"移除|去掉|关闭|去除|禁用|消融|删去|不启用|"
    r"\b(?:without|remov(?:e[ds]?|ing)|disabl(?:e[ds]?|ing)|ablat(?:e[ds]?|ing))\b",
    re.I,
)
_PART_EN = (
    r"(?:the |an? )?(?:[\w-]+ ){0,2}(?:module|gate|gating|router|adapter|"
    r"branch|encoder|attention layer|regularizer|loss term)"
)
_COMPONENT = re.compile(
    r"(?:移除|去掉|关闭|去除|禁用|消融|删去|不启用)(?:了)?"
    r"(?:另一个|该|原有的?)?[\w-]{0,12}?"
    r"(?:模块|路由器|门控|分支|适配器|注意力层|编码器|正则项|损失项|增强策略)"
    r"(?=之后|以后|后|时|[,，])|"
    rf"\b(?:without|removing|disabling|ablating) {_PART_EN}\b|"
    rf"\b(?:with|when|after) {_PART_EN} (?:(?:is|was) )?(?:removed|disabled|ablated)\b",
    re.I,
)
_IMPROVED = re.compile(
    r"(?:精度|准确率|性能|得分)(?:有所|反而)?(?:提升|提高|上升)|"
    r"(?:超过|优于)基线|\b(?:outperformed (?:the )?baseline|accuracy improved)\b",
    re.I,
)
_UNCONFIRMED = re.compile(
    r"是否|假设|如果|若|可能|并非|未发现|否认|未下降|没有下降|不低于|未低于|"
    r"(?:未|没有|不曾|不)(?:移除|去掉|关闭|去除|禁用|消融|删去)|"
    r"\b(?:if|may|might|could|would|never|no evidence|not true|did not fail|"
    r"not (?:perform worse|underperform|without|remov\w*|disabl\w*|ablat\w*))\b",
    re.I,
)


def _ablation(text: str, anchor: re.Match[str]) -> str:
    """保留其他组件被移除后的表现，区分原主张和变体。

    Parameters
    ----------
    text, anchor
        同一原句及其中已匹配的机制。只处理单个明确条件。

    Returns
    -------
    str
        原文中的操作与表现方向。没有足够依据或去掉的是机制本身时返回空串。
    """
    if text.endswith(("?", "？")) or _UNCONFIRMED.search(text):
        return ""
    conditions = list(_COMPONENT.finditer(text))
    if len(conditions) != 1 or len(_CHANGE.findall(text)) != 1:
        return ""
    condition = conditions[0]
    if condition.start() < anchor.end() and anchor.start() < condition.end():
        return ""
    if re.search(r"[；;]|但|而完整|\b(?:whereas|while|but)\b", text, re.I):
        return ""
    # 同句中基线作为失败主体时不倒置方向。持平的“与基线”属于比较宾语。
    for pattern, label in (
        (_FAIL, "未获优势或下降"),
        (_WORSE, "未获优势或下降"),
        (_PARITY, "持平"),
        (_IMPROVED, "提升"),
    ):
        result = pattern.search(text, anchor.end())
        if not result:
            continue
        prefix = text[anchor.end() : result.start()]
        if pattern is _PARITY:
            prefix = re.sub(r"(?:与|和|跟)基线$", "", prefix)
        if _CONTROL.search(prefix) or re.search(
            r"未|没有|不(?!启用)|无法|不能|\bnot\b", prefix, re.I
        ):
            return ""
        return f"{condition[0]} · {label}"
    return ""


def _topics(claim: str) -> dict[str, re.Pattern[str]]:
    """按主张激活机制族，另保留可以逐字定位的专名。"""
    topics = {}
    for name, forms in _MECHANISMS.items():
        pattern = re.compile("|".join(forms), re.I)
        if pattern.search(claim):
            topics[name] = pattern
    for term in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,63}", claim):
        if (
            sum(c.isupper() for c in term) < 2 and not any(c.isdigit() for c in term)
        ) or term.upper() in {
            "SOTA",
            "GPU",
            "CPU",
            "CNN",
            "RGB",
            "PCA",
            "HSI",
            "ACC",
            "NLP",
            "THE",
            "OUR",
        }:
            continue
        if not any(p.search(term) for p in topics.values()):
            topics[term] = re.compile(
                r"(?<![a-z0-9_])" + re.escape(term) + r"(?![a-z0-9_])", re.I
            )
        if len(topics) >= 12:
            break
    return topics


def _unequal(text: str, anchor: re.Match[str]) -> bool:
    """仅比较同单位且分别归属方法与基线的训练量。"""
    base = _CONTROL.search(text)
    if not base:
        return False
    if _DIFFERENT.search(text):
        return True
    if pair := _PARALLEL_BUDGET.search(text):
        left, right = sorted((anchor, base), key=lambda m: m.start())
        if (
            not re.fullmatch(
                r"\s*(?:和|与|、|and (?:the )?)\s*",
                text[left.end() : right.start()],
                re.I,
            )
            or text[right.end() : pair.start()].strip()
            or right.end() > pair.start()
        ):
            return False
        first, unit_a, second, unit_b = (
            pair.groups()[:4] if pair[1] else pair.groups()[4:]
        )
        return (
            not unit_a or unit_a.lower().rstrip("s") == unit_b.lower().rstrip("s")
        ) and int(first) != int(second)
    amounts = list(_BUDGET.finditer(text))
    if len(amounts) != 2:
        return False
    a, b = amounts
    return (
        (
            a.end() <= base.start() < b.start()
            or (
                base.end() <= a.start()
                and re.search(
                    r"而|相比|对比|versus|\bvs\b|while", text[a.end() : b.start()], re.I
                )
                is not None
            )
        )
        and a[2].lower().rstrip("s") == b[2].lower().rstrip("s")
        and int(a[1]) != int(b[1])
    )


def _signals(text: str, anchor: re.Match[str]) -> list[str]:
    """对有机制锚点的短句分别检验限制条件与否定表达。"""
    if text.endswith(("?", "？")):
        return []
    # 只移除明确限定“未使用标签”的让步从句。保留主语和其他否定限定。
    if denial := _LABEL_DENIAL.match(text, anchor.end()):
        text = text[: anchor.end()] + " " + text[denial.end() :]
    found = []
    failure = _FAIL.search(text, anchor.end()) or _WORSE.search(text, anchor.end())
    if (
        failure
        and not _CHANGE.search(text)
        and not _CONTROL.search(text, anchor.end(), failure.start())
        and not re.search(
            r"并非|没有下降|未下降|未发现|否认|不使用|未使用|没有使用|"
            r"是否|假设|可能|不低于|未低于|not true|no evidence|did not fail|"
            r"\b(?:did|does) not perform worse\b|"
            r"\b(?:may|might|if|not using)\b",
            text,
            re.I,
        )
    ):
        found.append("反例")
    if _NEGATIVE.search(text):
        return found
    for clause in re.split(r"[，,;；]|\b(?:then|and report)\b", text, flags=re.I):
        if (
            _TRAIN.search(clause) and (_target(clause) or {}).get("usage") == "used"
        ) or (
            _TEST.search(clause)
            and _SELECT.search(clause)
            and not re.search(
                r"源域验证|source validation|仅(?:用于|供)测试|仅报告|"
                r"仅评估|报告测试|report test",
                clause,
                re.I,
            )
        ):
            found.append("标签或选模泄漏")
            break
    if _unequal(text, anchor):
        found.append("预算或划分不一致")
    if _SIMPLE.search(text) and _PARITY.search(text):
        found.append("更简单解释")
    return found


@dataclass(frozen=True)
class _Hit:
    """保留最小回读坐标和原文，不缓存整篇论文。"""

    paper: str
    number: int
    chunk: str
    page: int
    start: int
    quote: str
    topic: str
    condition: str = ""

    def display(self) -> str:
        """生成与精读相同的半开字符区间。"""
        span = f"{self.start}:{self.start + len(self.quote)}"
        note = f"消融条件 · {self.condition}\n" if self.condition else ""
        return (
            f"{self.topic} · {self.paper} · 页 {self.page}"
            f" · {self.chunk} · 字符 {span}\n"
            + note
            + indent(self.quote, "│ ")
            + f"\n/project study {self.paper} {self.number} 批判 {span}"
        )


def _scan(
    path: Path,
    allowed: list[str] | None,
    claim: str,
    topics: dict[str, re.Pattern[str]],
) -> dict[str, list[_Hit]]:
    """按授权范围顺序扫描，保留每类有限条不同原文。"""
    results: dict[str, list[_Hit]] = {key: [] for key in _REQUIRE}
    if allowed == [] or not topics:
        return results
    where = (
        ""
        if allowed is None
        else "WHERE c.paper_id IN (" + ",".join("?" for _ in allowed) + ")"
    )
    try:
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            rows = db.execute(
                """SELECT c.paper_id,c.chunk_id,c.page,c.text FROM passages c
                   JOIN papers p USING(paper_id) """
                + where
                + " ORDER BY c.paper_id,c.page,c.chunk_id",
                allowed or [],
            )
            previous = None
            number = 0
            for paper, chunk, page, text in rows:
                if (
                    not isinstance(paper, str)
                    or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", paper)
                    or paper == "open"
                    or not isinstance(chunk, str)
                    or not chunk.strip()
                    or not chunk.isprintable()
                    or type(page) is not int
                    or page < 0
                    or not isinstance(text, str)
                    or _UNSAFE.search(text)
                ):
                    raise ValueError("入库片段定位或文本异常，无法回读。")
                number = number + 1 if previous == paper else 1
                previous = paper
                for match in _SENTENCE.finditer(text):
                    sentence = match[0].strip()
                    if not 4 <= len(sentence) <= 512:
                        continue
                    for name, pattern in topics.items():
                        anchor = pattern.search(sentence)
                        if not anchor:
                            continue
                        signals = _signals(sentence, anchor)
                        condition = (
                            _ablation(sentence, anchor)
                            if _CHANGE.search(sentence)
                            else ""
                        )
                        if condition:
                            signals = [key for key in signals if key != "更简单解释"]
                            signals.append(_CONDITIONAL)
                        if (
                            name in _MECHANISMS
                            and anchor[0].casefold() not in claim.casefold()
                            and not _NEGATIVE.search(sentence)
                            and not sentence.endswith(("?", "？"))
                            and re.search(
                                r"使用|采用|构造|提出|更新|计算|实现|训练|\b(?:use[ds]?|propos\w*|train\w*|update\w*|compute\w*|introduc\w*)\b",
                                sentence,
                                re.I,
                            )
                        ):
                            signals.append("异名近似机制")
                        for category in signals:
                            items = results[category]
                            if len(items) < 3 and all(
                                h.quote != sentence for h in items
                            ):
                                items.append(
                                    _Hit(
                                        paper,
                                        number,
                                        chunk,
                                        page,
                                        match.start() + match[0].index(sentence),
                                        sentence,
                                        name,
                                        condition if category == _CONDITIONAL else "",
                                    )
                                )
    except sqlite3.Error as exc:
        raise ValueError("本地文献索引不可读，请检查入库状态。") from exc
    return results


def challenge_command(
    store: ProjectStore, thread_id: str, args: list[str], allowed: list[str] | None
) -> str:
    """仅凭原主张检索本机文献中的反证候选。

    Parameters
    ----------
    store, thread_id
        当前项目库与会话。
    args
        challenge 和原主张，可包含多个词。
    allowed
        当前允许读取的论文编号。空列表拒绝读取，None 表示未限定。

    Returns
    -------
    str
        各类候选的逐字摘录、回读命令与待验证条件。
    """
    if not store.current(thread_id):
        raise ValueError("请先绑定研究项目。")
    if args == ["challenge"]:
        return _HELP
    claim = " ".join(args[1:]).strip()
    if (
        not claim
        or args[0] != "challenge"
        or len(claim) > 2000
        or _UNSAFE.search(claim)
    ):
        raise ValueError(_HELP)
    topics = _topics(claim)
    hits = _scan(store.path.with_name("library.sqlite3"), allowed, claim, topics)
    lines = [
        "主动反证 · 仅限当前授权的本地索引，每类最多三条。"
        "原文为待核实候选，请核对任务、划分和适用条件。"
    ]
    if not topics:
        lines.append("未识别具体机制，请补充方法专名或机制描述。")
    if not any(hits.values()):
        lines.append("未找到可定位的反证，结论未知。空检索不能证明首创或主张成立。")
    for category, items in hits.items():
        lines.append(f"【{category}】" + (f"{len(items)} 条候选" if items else "未知"))
        lines.extend(item.display() for item in items)
        label = "复核条件" if category == _CONDITIONAL else "推翻条件"
        lines.append(f"{label} · " + _REQUIRE[category])
    return "\n".join(lines)
