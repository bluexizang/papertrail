"""只读检索其他领域的方法原文，并输出待检验的变量对应关系。"""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from textwrap import indent

from papertrail.project_reading import _UNSAFE
from papertrail.projects import ProjectStore

_FIELDS = {
    "遥感": r"遥感|高光谱|卫星影像|地球观测|"
    r"\b(?:remote sensing|hyperspectral|satellite imagery|earth observation|HSI)\b",
    "语言处理": (
        r"语言处理|机器翻译|文本|阅读理解|问答|对话|情感分析|命名实体|语言模型|"
        r"\b(?:nlp|natural language|translation|language model\w*|text\w*|dialogues?|"
        r"dialogs?|question answering|machine reading|reading comprehension|"
        r"named entity|sentiment analysis|summarization|parsing|word embeddings?|"
        r"semantic role|coreference|linguistic\w*|sentence\w*|relation extraction)\b"
    ),
    "视觉": r"视觉|图像|视频|目标检测|"
    r"\b(?:cv|computer vision|images?|video|object detection)\b",
    "语音": r"语音|音频|\b(?:speech|audio|acoustic)\b",
    "推荐": r"推荐|\b(?:recommender|recommendation)\b",
    "医学": r"医学|医疗|临床|\b(?:medical|clinical|biomedical)\b",
    "时间序列": r"时间序列|时序预测|\btime[ -]series\b",
    "图学习": r"图学习|图神经网络|\b(?:graph neural|graph learning|gnn)\b",
    "机器人": r"机器人|\brobot(?:ics|s)?\b",
}
_FIELD_PATTERNS = {k: re.compile(v, re.I) for k, v in _FIELDS.items()}
_HELP = (
    "用法：/project analogy 排除领域 目标问题（多领域用逗号分隔）\n"
    "例如 /project analogy 遥感 高光谱分类中标注样本稀缺怎么办\n"
    "可识别领域：" + "、".join(_FIELDS)
)
_AUTHOR = re.compile(
    r"\bwe (?:also |further |first |then |specifically |here )?"
    r"(?:use|apply|adopt|introduce|develop|design|employ|propose|present|incorporate|implement|perform|train|explore|augment)\b|"
    r"\bour (?:model|approach|method|system|framework) (?:uses|includes|employs|"
    r"adopts|incorporates|is based on)|"
    r"(?:我们|本文|本方法)(?:进一步|还)?(?:使用|提出|采用|设计|引入|实现|利用)",
    re.I,
)
_DENY = re.compile(
    r"\b(?:not|never|without|future work|could|might|may|previous work|prior work|"
    r"instead of|rather than|unlike|compared (?:to|with))\b|"
    r"未采用|未使用|不使用|没有|不同于|对比|未来|可能|计划|不含|以往|已有",
    re.I,
)
_SENTENCES = re.compile(r".+?(?:[。！？!?]|\.(?=\s|$)|$)", re.S)


@dataclass(frozen=True)
class _Rule:
    """问题、原文方法锚点及迁移检验。"""

    problem: str
    method: str
    name: str
    mapping: str
    failure: str
    test: str


_FEW = (
    r"少样本|小样本|低资源|标注.{0,8}(?:少|不足|有限|缺|贵)|缺少标注|标签稀缺|"
    r"few[ -]shot|low[ -]resource|scarce labels"
)
_LONG = r"长序列|长距离|长时依赖|远距离|跨波段|长程|long[ -](?:range|sequence|distance)"
_RULES = (
    _Rule(
        _FEW,
        r"数据增强|样本增强|\bdata augmentation\b",
        "数据增强",
        "源样本和不变标签 → 目标训练样本与原标签。只对训练样本施加保留类别的扰动。",
        "若扰动改变类别或产生物理上不可能的样本，标签不再有效。",
        "固定划分、种子与更新步数，对比原样本重复采样和轻度扰动，核对独立验证集宏 F1。",
    ),
    _Rule(
        _FEW,
        r"伪标签|自训练|\b(?:self[ -]training|pseudo[ -]label(?:s|ing|ling)?)\b",
        "自训练",
        "源模型预测与置信度 → 目标任务可用未标注训练样本的临时标签和筛选阈值。",
        "缺少获准的未标注训练样本或置信度失准时，误标会被放大。",
        "固定少量标注样本和更新步数，仅增加一轮高置信伪标签，"
        "核对验证集宏 F1 与少数类召回。",
    ),
    _Rule(
        _LONG,
        r"自注意力|\bself[ -]attention\b",
        "自注意力",
        "源序列位置与注意权重 → 目标序列位置与跨位置依赖。"
        "用每个位置的内容加权汇合远处信息。",
        "若推理只能看到过去，未加因果掩码会泄漏未来。序列过长也可能超出显存。",
        "同参数量比较局部窗口和全局注意力，按距离分组核对验证误差与峰值内存。",
    ),
    _Rule(
        r"长尾|类别不平衡|类不均衡|少数类|class imbalance|long[ -]tail",
        r"类别权重|加权交叉熵|\b(?:class weights?|weighted cross[ -]entropy|"
        r"class weighting)\b",
        "类别重加权",
        "源类别频率与损失权重 → 目标训练集类别计数与每类损失系数，"
        "降低高频类别主导程度。",
        "少数类主要是错标时，提高权重会放大噪声。",
        "同划分对比等权与按训练频率反比加权，核对宏 F1 和分组召回。",
    ),
    _Rule(
        r"分布偏移|域偏移|跨域|域迁移|domain shift|distribution shift",
        r"域对抗|梯度反转|\b(?:domain[ -]adversarial|gradient reversal)\b",
        "域对抗",
        "源域标识与表征 → 目标任务训练环境编号与特征，引入对抗域分类头抑制环境信息。",
        "环境与类别强相关时，去除环境信息可能同时损害分类。",
        "固定分类器与步数，对比有无域分类头的留一训练环境验证准确率。",
    ),
)


def _fields(value: str) -> set[str]:
    """识别多领域交叉标题或排除词中的领域。"""
    return {
        name for name, p in _FIELD_PATTERNS.items() if name == value or p.search(value)
    }


@dataclass(frozen=True)
class _Candidate:
    """保留逐字证据及回读位置。"""

    paper: str
    title: str
    fields: str
    chunk: str
    page: int
    number: int
    start: int
    quote: str
    rule: _Rule

    def display(self, problem: str) -> str:
        """把作者原句与规则推演分开。"""
        span = f"{self.start}:{self.start + len(self.quote)}"
        target = ""
        if re.search(r"高光谱|\bhyperspectral\b", problem, re.I):
            target = {
                "数据增强": " 将像元光谱视作样本，按传感器噪声范围微扰，保持地物类别。",
                "自训练": " 将获准训练区域的未标注像元映射到地物伪标签，隔离测试区域。",
                "自注意力": " 将光谱波段视作位置，检验相距较远波段间的依赖。",
                "类别重加权": " 用各地物类别的训练像元数确定权重。",
                "域对抗": " 用训练场景编号作域标识，保留地物分类特征。",
            }[self.rule.name]
        return "\n".join(
            [
                f"【{self.rule.name}】来源领域（按题名推定）"
                f"· {self.fields} · {self.title}",
                f"方法原文 · {self.paper} · 页 {self.page}"
                f" · {self.chunk} · 字符 {span}",
                indent(self.quote, "│ "),
                f"/project study {self.paper} {self.number} 方法 {span}",
                (
                    "同句命中问题词与方法词。仍需核对源任务与实验条件。"
                    if re.search(self.rule.problem, self.quote, re.I)
                    else "仅命中方法词。源任务是否面临相同问题仍未知。"
                ),
                "变量映射（待验证）· " + self.rule.mapping + target,
                "失效条件 · " + self.rule.failure,
                "最小验证 · " + self.rule.test + "若主指标没有改善，拒绝本次迁移假设。",
            ]
        )


def _search(
    path: Path, allowed: list[str] | None, excluded: set[str], rules: list[_Rule]
) -> list[_Candidate]:
    """限定检索范围后，每种策略保留首个作者明确陈述的方法。"""
    if allowed == [] or not rules:
        return []
    where = (
        ""
        if allowed is None
        else "WHERE c.paper_id IN (" + ",".join("?" for _ in allowed) + ")"
    )
    hits: dict[str, _Candidate] = {}
    try:
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            rows = db.execute(
                """SELECT c.paper_id,p.title,c.chunk_id,c.page,c.text
                   FROM passages c JOIN papers p USING(paper_id) """
                + where
                + " ORDER BY c.paper_id,c.page,c.chunk_id",
                allowed or [],
            )
            previous = None
            number = 0
            fields: set[str] = set()
            for paper, title, chunk, page, text in rows:
                if previous != paper:
                    fields = (
                        _fields(title)
                        if isinstance(title, str) and title.isprintable()
                        else set()
                    )
                    previous = paper
                    number = 0
                number += 1
                if not fields or fields & excluded:
                    continue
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
                    raise ValueError("片段定位或原文异常，无法提供可回读的证据。")
                for match in _SENTENCES.finditer(text):
                    sentence = match[0].strip()
                    if (
                        not 8 <= len(sentence) <= 512
                        or not _AUTHOR.search(sentence)
                        or _DENY.search(sentence)
                        or sentence.endswith(("?", "？"))
                    ):
                        continue
                    for rule in rules:
                        if (
                            rule.name in hits
                            or not re.search(rule.method, sentence, re.I)
                            or _fields(sentence) & excluded
                        ):
                            continue
                        hits[rule.name] = _Candidate(
                            paper,
                            title,
                            "、".join(sorted(fields)),
                            chunk,
                            page,
                            number,
                            match.start() + match[0].index(sentence),
                            sentence,
                            rule,
                        )
                        if len(hits) == len(rules):
                            return list(hits.values())
    except sqlite3.Error as exc:
        raise ValueError("本地文献库不可读，请检查入库状态。") from exc
    return list(hits.values())


def analogy_command(
    store: ProjectStore, thread_id: str, args: list[str], allowed: list[str] | None
) -> str:
    """从问题和排除领域生成有外部领域原句依据的迁移候选。

    Parameters
    ----------
    store, thread_id
        绑定的项目库和会话。
    args
        analogy、逗号分隔的排除领域、目标问题。
    allowed
        当前获准论文。None 为未限定，空列表禁止读取。

    Returns
    -------
    str
        原文、变量映射、失效条件和最小验证。证据不足时返回未知。
    """
    if not store.current(thread_id):
        raise ValueError("请先绑定研究项目。")
    if args == ["analogy"]:
        return _HELP
    problem = " ".join(args[2:]).strip()
    if (
        not problem
        or len(problem) > 2000
        or args[0] != "analogy"
        or len(args[1]) > 256
        or _UNSAFE.search(problem + args[1])
    ):
        raise ValueError(_HELP)
    excluded = _fields(problem)
    for term in re.split(r"[,，、]", args[1]):
        fields = _fields(term.strip())
        if not fields:
            raise ValueError("无法识别排除领域，未进行检索。\n" + _HELP)
        excluded.update(fields)
    rules = [rule for rule in _RULES if re.search(rule.problem, problem, re.I)]
    hits = _search(store.path.with_name("library.sqlite3"), allowed, excluded, rules)
    lines = [
        "跨领域迁移 · 排除 " + "、".join(sorted(excluded)) + " · 仅限当前授权的本地索引"
    ]
    if not hits:
        lines.append(
            "未知。未找到符合条件的外领域方法原文。请核对问题描述、题名和授权范围。"
        )
    else:
        lines.extend(hit.display(problem) for hit in hits)
    return "\n".join(lines)
