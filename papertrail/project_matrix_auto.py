"""从单篇已授权原文中定位显式实验条件，不联网、不写入项目。

规则只覆盖中英文实验描述、简单键值行和明确标有本文方法的竖线表。不从代词或其他论文
推断数值，不换算指标，不按结果大小或出现频次消解冲突。缺失仅表示本次
传入文本没有可确定的值，不能据此断言整篇论文未报告。
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from decimal import Decimal
from typing import Any

_TARGET = (
    r"目标(?:域)?(?:的)?(?:训练|真实|真值|有标注|有标签)?(?:标签|标注|标记|带标签样本)"
    r"|目标(?:域)?(?:的)?(?:有标签|有标注|带标签|带标注)样本"
    r"|(?:有标签|有标注|标注|带标签)的?目标域样本|目标域人工标注(?:样本)?"
    r"|target[ -](?:domain[ -])?(?:training |ground[ -]truth )?labels?"
    r"|\blabel+ed target(?:[ -]domain)? (?:samples?|examples?|data)"
)
_METRICS = {
    "oa": (
        r"(?<![a-z])OA(?![a-z])|总体(?:分类)?(?:精度|准确率)"
        r"|整体准确率|overall accuracy"
    ),
    "aa": r"(?<![a-z])AA(?![a-z])|平均(?:分类)?(?:精度|准确率)|average accuracy",
    "accuracy": r"准确率|分类精度|\baccuracy\b|\bacc\b",
}
_COLUMN = {
    "epochs": r"(?:训练|微调).*(?:轮|epoch)|轮数|epochs?",
    "target_labels": _TARGET + r"|目标域.*(?:标注|标签)|target.*label|target_labels",
    "split": r"划分|切分|\bsplits?\b",
    **_METRICS,
}
_COUNT_FIELD = re.compile(
    r"数量|个数|几个|多少|样本数|标签数|how many|count|number", re.I
)
_NEGATED = re.compile(
    r"并非|不是|不为|未达到|未训练|假设|例如|可能|预计|计划|"
    r"\b(?:not|never|instead of|hypothetical|may|might|would|e\.g\.)\b",
    re.I,
)
_OMITTED = re.compile(
    r"(?:未|没有|不)(?:明确|给出|公开)?(?:说明|提及|报告|披露|公布|提供|给出)"
    r"|未知|不详|未注明|\b(?:not (?:reported|specified|given)|unknown|unreported)\b",
    re.I,
)
_OTHER = re.compile(
    r"基线|对照组|消融|前人|先前工作|已有方法|相关工作|"
    r"\b(?:baselines?|prior work|previous methods?|ablati(?:on|ng)|ablated|et al)\b",
    re.I,
)
_OURS = re.compile(
    r"本文|本方法|我们|所提(?:出)?方法|\b(?:ours?|we|proposed method)\b", re.I
)
_SENTENCE = re.compile(r"[。！？；;!?\r\n]+|\.(?=\s|$)")
_CLAUSE = re.compile(
    r"[，,]|而(?=本文|本方法|我们|基线)|(?:然后|再)(?=微调)|"
    r"\band (?=(?:our|we|fine[ -]?tun|test|validation|no target)\b)|"
    r"\b(?:whereas|while|but|(?:and )?then)\b",
    re.I,
)
_SET = r"(?:设置为|设为|达到(?:了)?|取得了|为|是|共|达|取|了|[:：=]|is|was|of|equals?)?"
_EPOCH = re.compile(
    r"(?:训练轮数|训练周期数|(?:training\s+)?epochs|number of epochs)"
    rf"\s*{_SET}\s*(?P<key>\d{{1,7}}(?:\s*(?:epochs?|轮))?)"
    r"|(?P<unit>(?<![a-z0-9_])\d{1,7}\s*epochs?(?![a-z]))"
    r"|(?:训练|微调)(?:了|共|持续|进行)?\s*(?P<cn>\d{1,7}\s*轮)",
    re.I,
)
_COLUMN_EPOCH = re.compile(r"epochs?|轮|周期数", re.I)
_SETTING_ROLE = "待复核设置"
_MODEL_PARAMETERS = re.compile(
    r"\b(?:network|classifier|model|transformer|lstm|cnn)\s*\(([^()]{1,180})\)",
    re.I,
)
_ALTERNATIVE_DURATION = re.compile(
    r"\s*\(instead of [1-9]\d{0,6}(?: epochs?)?(?: as)? for [\w-]+\)\s*$",
    re.I,
)
_EXCLUDED_SETTING = re.compile(
    r"\b(?:reject\w*|discard\w*|exclud\w*|unused|frozen|teacher|auxiliary|upstream|"
    r"external|candidate|previous|prior|example|comparison|contrast|separately|"
    r"initiali[sz]\w*|hypothetical|instead of|rather than|without|only|no)\b|n['’]t\b",
    re.I,
)
_GROUPED_INTEGER = re.compile(r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?!\d|[.,]\d)")
_EPOCH_KEY = re.compile(
    r"\b(?:number of (?:training )?epochs|training epochs|epochs)\s*"
    r"(?:(?:(?:is|was|are|were)\s+)?(?:set|fixed)\s+(?:to|at)|"
    r"is|was|are|were|of|to|[=:])\s*(?=\d)",
    re.I,
)
_AMBIGUOUS_COUNT = re.compile(
    r"(?:epochs?|轮数|周期数)\s*(?:is|was|are|were|of|to|[=:为是]|设(?:置)?为)?\s*"
    r"\d+(?:[.,]\d|e[+-]?\d|\s*(?:[-–~至到/]|\b(?:to|or|and)\s+\d))|"
    r"\d+\s*epochs?\s+for\b.{1,120},\s*(?:and\s+)?\d+\s*epochs?\s+for\b|"
    r"\d+\s*epochs?\s*,\s*(?:and\s+)?(?:for\s+)?\d+\s+epochs?\b|"
    r"\d+\s*epochs?\s*(?:to|or|[-–~])\s*\d+\b|"
    r"\d+\s*(?:to|or|[-–~])\s*\d+\s*(?:epochs?|轮)",
    re.I,
)
_CLOCK_QUALIFIER = re.compile(
    r"\b(?:less than|more than|approximately|roughly|about|around|nearly|up to)\s+"
    r"(?:(?:takes?|took)\s+)?\d+(?:\.\d+)?\s*(?:seconds?|minutes?|hours?|days?|weeks?)\b|"
    r"\bup to\s+\d+\s+(?:sequences?|samples?|examples?|tokens?)\s+per\b",
    re.I,
)
_BATCH_DURATION = re.compile(
    r"\bbatch\s*size\s+(?:of\s+)?\d+(?:\s+samples?)?\s*,?\s*"
    r"and\s+(?:for\s+)?(?=\d+\s+epochs?\b)",
    re.I,
)
_AUXILIARY_RUN = re.compile(
    r"\b(?:upstream|auxiliary|external)\s+(?:language\s+)?(?:model|network|classifier)"
    r"\s+(?:was|is)\s+trained\b|"
    r"\b(?:corpus|texts?|reviews?|documents?|sentences?)\s+(?:that |which )?"
    r"(?:are|were|is|was)\s+fine[- ]?tuned\b|"
    r"\boptimi[sz]ation\s+over\s+(?:the\s+)?(?:auxiliary\s+)?losses\b",
    re.I,
)
_INIT_PROVIDER = re.compile(
    r"\b(?:embeddings?|features?|vectors?|weights?)\s+(?:produced by|from|of)\s+"
    r"(?P<name>[\w-]+)\s+to\s+initiali[sz]e\b",
    re.I,
)
_LANGUAGE_OBJECTIVE = re.compile(
    r"\b(?:with|using)\s+(?:the |an? )?(?:(?:masked )?language model(?:ing)?|MLM)"
    r"\s+objective\b",
    re.I,
)
_NAMED_TRAINING = re.compile(r"\btrain(?:ed)?\s+([\w-]+)\s+for\b", re.I)
_TRAINED_PART = (
    r"(?:encoder|decoder|classifier|(?!(?:the|our|an?|this|that|same)\b)"
    r"[\w-]+ (?:network(?: model)?|model|classifier))"
)
_OBJECT_ACTION = r"(?:train(?:ed)?|optimi[sz]e[ds]?|fine[ -]?tun(?:e|ed))"
_TRAINED_OBJECT = re.compile(
    rf"^\s*(?:we {_OBJECT_ACTION} (?:our |the |an? )?({_TRAINED_PART}) "
    rf"(?:for|using|with)|(?:the |our |an? )?({_TRAINED_PART}) "
    rf"(?:is|was) {_OBJECT_ACTION})\b",
    re.I,
)
_NEXT_FINE_TUNE = re.compile(
    r"^\s*(?:(?:and )?then\s+(?:we\s+)?fine[ -]?tun(?:e|ed)\b|"
    r"(?:然后|随后|接着|再)微调)",
    re.I,
)
_STOP_ROLE = "按验证表现停止"
_NUMBER_WORDS = "one two three four five six seven eight nine ten eleven twelve".split()
_WORD_DURATION = re.compile(
    r"\b(for|with|over)\s+(" + "|".join(_NUMBER_WORDS) + r")\s+(epochs?)\b", re.I
)
_STEP_WARMUP = re.compile(
    r"\bwarm[- ]?up\s+steps?\s*(?:are|is|were|was|[:=])\s*\d+(?:,\d{3})*"
    r"(?=\s*(?:,\s*|and\s+)(?:we\s+)?train(?:ed)?\b)",
    re.I,
)
_PHASE_COMPARISON = re.compile(
    r"\b(?:identical to|similar to|same as)\s+"
    r"(?:(?:those|these)\s+(?:in|for)\s+)?(?:the\s+)?pre[- ]?training\b"
    r"(?=(?: stages?)? except\b)",
    re.I,
)
_RATE_SUFFIX = re.compile(
    r",\s*(?:where |with )?(?:the )?(?:initial )?learning rate\b"
    r"(?=[^,]*\b(?:decay|anneal)\w*\b)",
    re.I,
)
_SCOPED_EPOCHS = re.compile(
    r"\bepochs?\s+(?:per layer|(?:or )?until)\b|"
    r"\bepochs?\b.{0,80}\bthen\s+for\s+\d+\s+epochs?\b|"
    r"\b(?:evaluat|validat|monitor|test)\w*\s+for\s+\d+\s+epochs?\b|"
    r"\b(?:train(?:ing|ed)?|fine[- ]?tun(?:e|ed|ing))\s+(?:of\s+)?"
    r"(?:(?:each|every)\s+(?:single\s+)?layer|a single layer|"
    r"only (?:the )?(?:last layer|classifier head|output layer))\b|"
    r"\b(?:layer[- ]wise|per[- ]layer)\s+(?:training|fine[- ]?tuning)\b|"
    r"\b(?:each|every) layer (?:is|was) (?:trained|fine[- ]?tuned)\b|"
    r"\b(?:models?|systems?)\s+compared\b.{0,100}\bevaluated after\b|"
    r"\b(?:additional|another|extra)\s+\d+\s+epochs?\b|"
    r"\b(?:vectors?|embeddings?)\b.{0,90}\b(?:skip[- ]?gram|cbow)\b|"
    r"逐层(?:微调|训练)|每(?:一)?层(?:单独)?(?:训练|微调)|额外训练\s*\d+\s*轮|"
    r"只(?:训练|微调)(?:最后一层|分类头|输出层)",
    re.I,
)
_STOP_RULE = re.compile(
    r"^\s*(?:"
    r"(?:we (?:used?|apply|applied|employ(?:ed)?|adopt(?:ed)?|enabled?)|"
    r"training (?:uses|used)) (?:an? )?early[- ]stopping\b|"
    r"early[- ]stopping (?:with\b|(?:is|was) (?:used|applied|enabled|employed)\b)|"
    r"training (?:is |was )?(?:stopped|halted) after\b.{0,100}"
    r"\b(?:unimproved|(?:without|no) (?:further )?improvement)\b|"
    r"training (?:stops|stopped|is halted|was halted) (?:if|when|once)\b|"
    r"(?:我们)?(?:采用|使用|启用)(?:了)?早停(?:策略|机制)?(?:[，,。]|$))",
    re.I,
)
_NOT_FIXED = re.compile(
    r"早停|提前终止|提前停止|收敛|至多|至少|上限|最多|大约|近似|约为|约\s*\d|"
    r"每隔|预热|耐心|学习率衰减|(?:前|最后)\s*\d+\s*轮|"
    r"\b(?:converg\w*|early[- ]stop\w*|patience|without (?:any )?improvement|"
    r"warm[- ]?up|at (?:most|least)|up to|max(?:imum)?\.?|minimum|"
    r"approximately|approx\.?|roughly|about|around|nearly|less than|more than|"
    r"(?:first|last|each|every|per)\s+\d+|(?:decay|anneal)\w*)\b|"
    r"[~≈<>≤≥]\s*\d+|\d+\s*(?:-|–|to|or|and|至|到)\s*\d+\s*epochs?",
    re.I,
)
_UNCERTAIN_RUN = re.compile(
    r"提前(?:结束|中止|停训)|(?:没有|未见|无)(?:任何)?(?:改善|改进|提升)|"
    r"或许|可能|如果|若要|假设|计划|预计|建议|(?:需要|应当)训练|超过\s*\d+\s*轮|"
    r"没有训练|并未训练|(?:未|没有)预训练|"
    r"\b(?:(?:halt(?:ed)?|stop(?:ped)?|terminated|ended)\s+early|"
    r"no (?:further )?improvement|fail(?:s|ed)? to improve|"
    r"perhaps|possibly|hypothetically|might|could|would|should|may|"
    r"plan(?:ned)? to|(?:need|needs|intend) to|longer than|fewer than|if|"
    r"(?:not|never) (?:pre[- ]?)?train(?:ed)?)\b",
    re.I,
)
# 训练动作需要独立划分，不能改变指标列的归属或截掉完整原句。
_EPOCH_CLAUSE = re.compile(
    "("
    + _CLAUSE.pattern
    + r"|\band\s+(?=(?:(?:was|were|is|are)\s+)?train(?:ed)?\b)"
    + r"|(?:然后|随后|接着|并|再|后)(?=训练))",
    re.I,
)
_MAIN_TRAIN = re.compile(
    r"^\s*(?:训练|(?:we\s+|(?:was|were|is|are)\s+)?train(?:ed)?\b)", re.I
)
_RUN_DURATION = re.compile(r"^\s*for\s+\d+\s+epochs?\b", re.I)
_TRAIN_ACTION = re.compile(
    r"\b(?:we|was|were|is|are)\s+(?:(?:pre[- ]?)?train(?:ed)?|"
    r"fine[- ]?tun(?:e|ed))\b",
    re.I,
)
_OTHER_ACTION = re.compile(r"\b(?:evaluat|validat|test|monitor|sav|warm)\w*\b", re.I)
_RUN = re.compile(
    r"训练|微调|轮数|\b(?:train\w*|fine[- ]?tun\w*|pre[- ]?train\w*|"
    r"experiments? (?:were|was) conducted (?:.{0,140} )?for a total of \d+ epochs?|"
    r"ran|run|runs|optimi[zs]\w*|epochs?(?=\s*[:=])|schedule|number of epochs)\b",
    re.I,
)
_SPLIT = re.compile(
    r"(?:(?:数据集?)?(?:划分|切分)(?:方式|方案|协议)?\s*(?:为|是|采用|[:：=])\s*)?"
    r"(?P<named>空间(?:不重叠|独立|隔离)?|随机|固定|官方|跨场景|分层|按区域|"
    r"random|spatial(?:ly disjoint)?|fixed|official|stratified)"
    r"\s*(?:划分|切分|split\b)"
    r"|(?:数据集?|训练集?[/与和]测试集?)?(?:划分|切分|\bsplit\b)"
    r"\s*(?:方式|方案|协议|编号|ID)?\s*(?:为|是|采用|[:：=]|is|was)?\s*"
    r"(?P<id>空间(?:不重叠|独立|隔离)?|随机|固定|官方|跨场景|分层|按区域|"
    r"random|spatial|fixed|official|stratified|[A-Za-z0-9][A-Za-z0-9_-]{0,31})",
    re.I,
)
_RATIO = re.compile(r"\d{1,3}%?(?:\s*[:/：]\s*\d{1,3}%?){1,2}")
_TRAIN_TEST = re.compile(
    r"\b(?P<train>\d{1,3})% (?:of (?:the )?\w+ )?(?:for|to) training "
    r"and (?P<test>\d{1,3})% (?:for|to) testing\b",
    re.I,
)
_METRIC = re.compile(
    "(?:" + "|".join(f"(?P<{k}>{v})" for k, v in _METRICS.items()) + ")"
    r"(?:\s+on (?:the )?(?:target |source )?(?:test|validation|training) set)?"
    rf"(?:\s*[（(](?:OA|AA)[)）])?\s*{_SET}\s*"
    r"(?P<number>\d{1,3}(?:\.\d+)?(?:\s*[%％])?)(?!\d|\.\d|\s*个百分点)",
    re.I,
)
_TARGET_NAME = re.compile(_TARGET, re.I)
_TEST_ONLY = re.compile(
    r"(?:仅|只)(?:在|用于|用作|供|用来|用于最终)(?:评估|评价|评测|测试)"
    r"|(?:测试|评估)(?:时|阶段)?才(?:使用|可用)"
    r"|\b(?:only|exclusively) (?:for|during|in|at) (?:final )?"
    r"(?:testing|evaluation|test)\b"
    r"|\b(?:test(?:ing)?|evaluation) only\b",
    re.I,
)
_UNUSED = re.compile(
    r"(?:未|不|没有)在训练(?:中|时|阶段)?(?:使用|利用|采用)|"
    r"(?:未|不|没有|无需|无须|禁止)(?:曾|会|再|被|在训练中)?"
    r"(?:使用|利用|采用|参与|用于|引入|提供给训练)"
    r"|(?:未用|不用|不需要|不依赖|不访问|无目标域标签)"
    r"|\b(?:without|no|neither|never|not (?:used|use|utilized|available))\b",
    re.I,
)
_USED = re.compile(
    r"使用|利用|采用|引入|参与训练|用于训练|用于监督|"
    r"\b(?:use[ds]?|using|utilized|included|employ(?:ed|s)?)\b",
    re.I,
)
_COUNT_BEFORE = re.compile(r"(?<![\d./\-–])(?P<n>\d{1,7})\s*(?:个|条|份|张)?\s*$")
_COUNT_AFTER = re.compile(
    r"^\s*(?:使用了?|采用|有|数量|数目|共计|共|数|used|using|count)?"
    r"\s*(?:为|是|[:：=]|is|was)?\s*(?:每类\s*)?"
    r"(?P<count>(?P<n>\d{1,7})\s*(?:个(?:样本|标签)?|条(?:标签)?|份|张|"
    r"(?:samples?|labels?|examples?)\b)?)(?![\d.%％]|[ \t]*(?:轮|epochs?))",
    re.I,
)
_PHASE = {
    "pretrain": r"预训练|\bpre[ -]?train(?:ing|ed)?\b",
    "finetune": r"微调|\bfine[ -]?tun(?:e|ing|ed)\b",
}
_PARTITION = {
    "validation": r"验证集|验证(?=\s*(?:准确率|OA|AA))|\b(?:validation|val|dev)\b",
    "test": r"测试集|测试(?=\s*(?:准确率|OA|AA))|\btest(?:ing)?\b",
    "train": (
        r"训练集|训练(?=\s*(?:准确率|OA|AA))|\btrain(?:ing)? (?:set|accuracy|OA|AA)\b"
    ),
}
_SPLIT_COLUMN = re.compile(
    r"(?:数据集?|训练集[/与和]测试集)?(?:切分|划分)(?:方式|方案|协议)?"
    r"|(?:(?:data|dataset)\s+)?splits?",
    re.I,
)
_DATASET = re.compile(
    r"(?:\bdataset\s+|数据集\s*)"
    r"(?P<name>[a-z0-9][a-z0-9_-]{0,47}(?![a-z0-9_-])|[甲乙丙丁])",
    re.I,
)
_LEADING_DATASET = re.compile(
    r"^(?:on\s+(?:the\s+)?|在)?"
    + _DATASET.pattern
    + r"(?:上|的)?\s*[:：]?\s*(?P<rest>.*)$",
    re.I,
)
_VALIDATION = re.compile(r"验证|\b(?:validation|dev set|validation set)\b", re.I)
_SELECTION = re.compile(
    r"模型选择|选择模型|调参|超参数(?:选择|调优|调整|搜索)|早停"
    r"|\b(?:model selection|hyperparameter (?:tuning|selection|search)"
    r"|early stopping)\b",
    re.I,
)


_PARTITION_PREFIXES = (
    ("test", r"测试集?|test(?:ing)?(?: set)?"),
    ("validation", r"验证集?|(?:validation|val|dev)(?: set)?"),
    ("train", r"训练集?|train(?:ing)?(?: set)?"),
)


def _metric_field(field: str) -> tuple[str, str, str] | None:
    """完整匹配指标、分区和显式数据集名，不能忽略剩余方法或条件。"""
    dataset = ""
    if named := _LEADING_DATASET.fullmatch(field.strip()):
        dataset = named["name"]
        field = named["rest"]
    for partition, prefix in (*_PARTITION_PREFIXES, ("", "")):
        for kind, pattern in _METRICS.items():
            if re.fullmatch(rf"(?:{prefix})\s*(?:{pattern})", field.strip(), re.I):
                return kind, partition, dataset
    return None


def _dataset_context(clause: str, previous: str) -> str:
    """数据集只在同句明确开头或紧接该开头的分句内生效。"""
    clause = clause.strip()
    named = _LEADING_DATASET.fullmatch(clause)
    if not named:
        if not previous or re.search(r"数据集|\bdatasets?\b", clause, re.I):
            return ""
        return (
            previous
            if re.match(
                r"(?:测试|验证|训练|本文|我们|本方法|总体|平均|准确率|"
                r"(?:test|testing|validation|val|train|training|our|we|oa|aa|accuracy)\b)",
                clause,
                re.I,
            )
            else ""
        )
    tail = named["rest"]
    if re.search(r"数据集|\bdatasets?\b", tail, re.I) or re.match(
        r"(?:和|与|及|或|、|/|&|and\b|or\b)", tail, re.I
    ):
        return ""
    return named["name"]


def _context(text: str, patterns: dict[str, str]) -> str:
    """只保留明确出现的阶段或分区，混写时不强行归属。"""
    labels = [
        key for key, pattern in patterns.items() if re.search(pattern, text, re.I)
    ]
    return labels[0] if len(labels) == 1 else "mixed" if labels else ""


def field_kind(field: str) -> str:
    """将一列的自然语言描述映射到受支持的实验字段。"""
    if re.search(
        r"学习率|提升|增益|方差|标准差|误差|improvement|gain|基线|baseline", field, re.I
    ):
        return "unsupported"
    metric = _metric_field(field)
    if metric:
        return metric[0]
    if _SPLIT_COLUMN.fullmatch(field):
        return "split"
    if re.fullmatch(
        r"(?:预训练|训练|微调)?(?:的)?(?:轮数|周期数|epochs?)"
        r"|(?:(?:pre[- ]?training|fine[- ]?tuning|training|number of) )?epochs?",
        field,
        re.I,
    ):
        return "epochs"
    if re.fullmatch(
        r"(?:训练(?:中|时|阶段)?是否使用|是否使用|是否需要|使用了?|是否采用)?"
        rf"(?:{_TARGET}|target_labels)(?:使用情况|用量|数量|个数|数| count)?"
        r"|(?:number of |how many )target(?:[ -]domain)? labels?",
        field,
        re.I,
    ):
        return "target_labels"
    return "unsupported"


def _target(text: str) -> dict[str, Any] | None:
    """只把显式目标域标签与紧邻的用量、用途关联。"""
    name = _TARGET_NAME.search(text)
    if not name:
        return None
    before, after = text[: name.start()], text[name.end() :]
    before = re.split(
        r"源域(?:训练)?(?:标签|标注)|source(?:[ -]domain)? labels?", before, flags=re.I
    )[-1]
    window = before[-48:] + name[0] + after[:50]
    if _OMITTED.search(window) or re.search(
        r"并非|可能|不使用.*而|是否使用(?!.*[:：])|\b(?:if|not only)\b", window, re.I
    ):
        return {"value": "", "usage": "unknown", "count": None}
    if _VALIDATION.search(window) or _SELECTION.search(window):
        if (
            _UNUSED.search(window)
            or _NEGATED.search(window)
            or re.search(
                r"测试|用于训练|进行训练|训练[并和与]|[和与]训练|"
                r"\b(?:test(?:ing)?|training and|(?:for|and) training)\b",
                window,
                re.I,
            )
        ):
            return {"value": "", "usage": "unknown", "count": None}
        if not re.search(
            r"用于|用来|使用|用作|仅供|\b(?:for|during|only|in)\b", window, re.I
        ):
            return None
        selection = bool(_SELECTION.search(window))
        purpose = "模型选择" if selection else "验证"
        only = bool(
            re.search(
                r"(?:仅|只)(?:用于|在|用来|供|用作)|"
                r"\b(?:only|exclusively) (?:for|in|at|during)\b|"
                r"\b(?:validation|selection) only\b",
                window,
                re.I,
            )
        )
        return {
            "value": f"仅用于{purpose}" if only else f"用于{purpose}（训练用途未知）",
            "usage": "selection" if selection else "validation",
            "count": None,
        }
    if _TEST_ONLY.search(window):
        return {"value": "仅用于测试", "usage": "test_only", "count": None}
    if re.search(r"未用于测试|不用于测试|not used (?:for|during) test", window, re.I):
        return None
    if _UNUSED.search(window) or re.match(r"\s*[:：=]\s*(?:否|无|no\b)", after, re.I):
        return {"value": "未使用", "usage": "unused", "count": None}
    if _NEGATED.search(window) or re.search(
        r"用于(?:评估|测试)|for (?:evaluation|testing)|测试(?:集中|时|阶段)",
        window,
        re.I,
    ):
        return None
    count = _COUNT_BEFORE.search(before) or _COUNT_AFTER.search(after)
    if count:
        n = int(count["n"])
        raw = count[0].strip() if count.re is _COUNT_BEFORE else count["count"].strip()
        if "每类" in window:
            raw = "每类 " + raw
        elif re.search(r"\bper class\b", window, re.I):
            raw += " per class"
        return {
            "value": "已使用 · " + raw if n else "未使用",
            "usage": "used" if n else "unused",
            "count": n,
        }
    if re.match(r"\s*[:：=]\s*(?:是|有|yes\b)", after, re.I) or (
        _USED.search(window) and "是否" not in window
    ):
        return {"value": "已使用（数量未报告）", "usage": "used", "count": None}
    return None


def _candidates(
    text: str, kinds: set[str], *, continued_training: bool = False
) -> list[tuple[str, dict[str, Any]]]:
    """在同一短分句内区分目标标签、轮数、划分与指标。"""
    hits = []
    if "target_labels" in kinds and (target := _target(text)):
        hits.append(("target_labels", target))
    if _OMITTED.search(text):
        for kind in kinds & {"epochs", "split", *_METRICS}:
            if re.search(_COLUMN[kind], text, re.I):
                hits.append((kind, {"value": ""}))
        return hits
    if _NEGATED.search(text):
        return hits
    if "epochs" in kinds and (continued_training or _RUN.search(text)):
        for match in _EPOCH.finditer(text):
            value = next(v for v in match.groups() if v)
            if re.search(r"[\d.,/\-–]$", text[: match.start()].rstrip()):
                continue
            if re.search(r"(?:每|every|after)\s*$", text[: match.start()], re.I):
                continue
            if re.match(r"\s*(?:到|至|[-~–/]|\d)", text[match.end() :]):
                continue
            if int(re.match(r"\d+", value)[0]) > 0:
                hits.append(("epochs", {"value": value.strip()}))
    for split in _SPLIT.finditer(text) if "split" in kinds else ():
        value = split["id"] or text[split.start("named") : split.end()]
        if split["named"] and (
            suffix := re.match(
                r"(?:\s*(?:编号|ID|#|[:：])\s*|\s+|(?=\d))"
                r"(?:[A-Z0-9][A-Z0-9_-]{0,30})(?![A-Za-z0-9_%:/：-])",
                text[split.end() :],
            )
        ):
            if suffix[0].strip() not in {"OA", "AA"}:
                value += suffix[0]
        ratio = _RATIO.search(text)
        if ratio:
            value = value + " " + ratio[0] if split["named"] else ratio[0]
        if value.lower() in {"is", "was", "the", "and", "of", "for", "oa", "aa"}:
            continue
        if (
            len(value) > 1
            and value.isascii()
            and value.isalpha()
            and (
                value.lower()
                not in {"random", "spatial", "fixed", "official", "stratified"}
                and not value.isupper()
            )
        ):
            continue
        hits.append(("split", {"value": value.strip()}))
    if "split" in kinds and not any(k == "split" for k, _ in hits):
        pair = _TRAIN_TEST.search(text)
        ratio = _RATIO.search(text)
        if pair and int(pair["train"]) + int(pair["test"]) == 100:
            hits.append(("split", {"value": f"{pair['train']}%:{pair['test']}%"}))
        elif ratio and re.search("训练集.{0,5}测试集.{0,4}比例", text):
            hits.append(("split", {"value": ratio[0]}))
    if kinds & set(_METRICS):
        for match in _METRIC.finditer(text):
            if re.match(r"\s*(?:[–/~]|至|到|\d|百分[比点])", text[match.end() :]):
                continue
            if Decimal(match["number"].rstrip("%％").strip()) > 100:
                continue
            kind = next(k for k in _METRICS if match[k])
            if kind != "aa" and "accuracy" in kinds:
                hits.append(("accuracy", {"value": match["number"].strip()}))
            if kind != "accuracy" and kind in kinds:
                hits.append((kind, {"value": match["number"].strip()}))
    return hits


def _duration_copy(quote: str) -> str:
    """仅规范用于训练列匹配的副本，避免千分位和批量参数被当成分句或范围。"""
    quote = _GROUPED_INTEGER.sub(lambda m: m[0].replace(",", ""), quote)
    if re.search(r"\b(?:fix(?:ed)?|set|assign(?:ed)?)\b", quote, re.I):
        quote = _EPOCH_KEY.sub("number of epochs is ", quote)
    if _AMBIGUOUS_COUNT.search(quote):
        return ""
    if _context(quote, _PHASE) != "pretrain" and re.search(
        r"\d+\s*epochs?\b.{0,80}\bthen\s+(?:we\s+)?(?:continue[ds]? to )?"
        r"train(?:ed)?\s+for\s+\d+\s+epochs?\b",
        quote,
        re.I,
    ):
        return ""
    # 显式训练参数与固定时长并列。不要把脱离训练上下文的批量大小当成动作。
    if re.search(
        r"\b(?:train\w*|fine[- ]?tun\w*|all (?:our )?experiments)\b", quote, re.I
    ):
        if not _OTHER_ACTION.search(quote) and not _NEGATED.search(quote):
            quote = _BATCH_DURATION.sub("training for ", quote)
    quote = _CLOCK_QUALIFIER.sub("elapsed time", quote)
    if re.fullmatch(
        r"(?:the )?training (?:stopped|ended|finished) after \d+ epochs?", quote, re.I
    ):
        quote = re.sub(r"\bafter\b", "for", quote, flags=re.I)
    # 仅微调动作明确作用于已有预训练模型时，additional 表示该微调阶段的长度。
    if re.search(
        r"\bfine[- ]?tun(?:e|ed|ing)\b.{0,90}\bpre[- ]?trained\b", quote, re.I
    ):
        quote = re.sub(r"\bpre[- ]?trained\b", "initialized", quote, flags=re.I)
        quote = re.sub(r"(\d+)\s+additional\s+(epochs?)\b", r"\1 \2", quote, flags=re.I)
    return quote


def _epoch_statement(quote: str, before: str, after: str) -> str:
    """仅在匹配副本中规范时长，避免局部步骤被解释为统一的训练设置。

    Parameters
    ----------
    quote : str
        保留原文位置的完整句子。
    before, after : str
        同一片段内相邻的上下文，只用来排除明确的范围限制。

    Returns
    -------
    str
        训练列的匹配文本，空串表示本句不支持确定时长。
    """
    previous = _SENTENCE.split(before.rstrip(" \t\r\n。！？；;!?."))[-1]
    if re.match(
        r"\s*(?:(?:we )?then |we )?(?:we )?(?:continue[ds]? (?:training|to train)|"
        r"train(?:ed)? (?:for )?(?:another|an additional|\d+ (?:more|additional)))\b",
        after,
        re.I,
    ):
        return ""
    if any(
        _STOP_RULE.match(sentence) and not _OTHER.search(sentence)
        for sentence in (previous, after)
    ):
        return ""
    phase = _context(quote, _PHASE)
    if _AUXILIARY_RUN.search(quote) and phase != "pretrain":
        return ""
    # 语言建模本身也可以是主任务，只有上句直接声明预训练时才继承阶段。
    if (
        not phase
        and _LANGUAGE_OBJECTIVE.search(quote)
        and re.search(r"\bpre[- ]?training\b", previous, re.I)
        and not _OTHER.search(previous)
    ):
        quote = "pretraining " + quote
    target = _NAMED_TRAINING.search(quote)
    if target and any(
        m["name"].casefold() == target[1].casefold()
        for m in _INIT_PROVIDER.finditer(before)
    ):
        return ""
    if re.match(
        r"(?:the|this) (?:model|network)\b|it (?:is|was) trained\b", quote, re.I
    ) and re.match(
        r"\s*(?:as a contrast|for comparison|"
        r"(?:an? |the )?external (?:language )?model|"
        r"(?:an? |the )?(?:auxiliary|upstream) (?:network|classifier|model))\b",
        previous,
        re.I,
    ):
        return ""
    if re.match(r"the (?:model|network) (?:is|was) trained\b", quote, re.I):
        if re.search(
            r"\b(?:classifier|subnetwork|component) (?:in|of) "
            r"(?:this|the|our) (?:hybrid |composite )?(?:model|system)\b",
            before,
            re.I,
        ):
            return ""
    quote = _duration_copy(quote)
    if not quote:
        return ""
    if _TRAIN_ACTION.search(quote) and _WORD_DURATION.search(quote):
        if re.search(
            r"\bepochs?\s+(?:or|to|and)\s+(?:\d+|\w+)\s+epochs?\b", quote, re.I
        ):
            return ""
        quote = _WORD_DURATION.sub(
            lambda m: f"{m[1]} {_NUMBER_WORDS.index(m[2].lower()) + 1} {m[3]}",
            quote,
        )
    if _SCOPED_EPOCHS.search(quote):
        return ""
    # 明确排除早停的陈述仍能与另一个固定设置形成冲突。
    quote = re.sub(r"\bwithout early[- ]stopping\b", "", quote, flags=re.I)
    if _UNCERTAIN_RUN.search(quote):
        return ""
    # 只剥离明确以步计数的预热参数与没有轮数的学习率尾句。
    # 早停、假设和范围信号仍按整句检查。
    quote = _STEP_WARMUP.sub("steps", quote)
    rate = _RATE_SUFFIX.search(quote)
    if rate and not _COLUMN_EPOCH.search(quote, rate.start()):
        prefix = quote[: rate.start()]
        if _RUN.search(prefix) and _EPOCH.search(prefix):
            quote = prefix + re.sub(
                r"\b(?:decay|anneal)\w*\b", "", quote[rate.start() :], flags=re.I
            )
    if _NOT_FIXED.search(quote):
        return ""
    # “配置与预训练相同，除了……”是在比较设置，不是声明预训练长度。
    if _TRAIN_ACTION.search(quote) and len(_EPOCH.findall(quote)) == 1:
        quote = _PHASE_COMPARISON.sub("other settings", quote)
    return quote


def _sentence_hits(quote: str, kinds: set[str]) -> Iterator[tuple[str, dict[str, Any]]]:
    """按列选择分句边界，阶段只在当前句内继承。

    Notes
    -----
    明确预训练时长后另起训练动作才重置阶段。逗号后的时长只接续
    相邻、没有给出轮数的肯定训练动作，避免把评估周期当成训练时长。
    """
    epochs = "epochs" in kinds
    splitter = _EPOCH_CLAUSE if epochs else _CLAUSE
    other = False
    phase = partition = dataset = previous = ""
    parts = splitter.split(quote)
    for index in range(0, len(parts), 2 if epochs else 1):
        clause = parts[index]
        if epochs and not clause.strip():
            continue
        current = _dataset_context(clause, dataset)
        if current != dataset:
            partition = ""
        dataset = current
        if _OTHER.search(clause):
            other = True
        elif _OURS.search(clause):
            other = False
        if other:
            previous = ""
            continue
        continued = False
        if epochs:
            if _MAIN_TRAIN.match(clause) and _EPOCH.search(previous):
                phase = ""
            continued = bool(
                index
                and parts[index - 1] in {",", "，"}
                and _RUN_DURATION.match(clause)
                and _TRAIN_ACTION.search(previous)
                and not _OTHER_ACTION.search(previous)
                and not _EPOCH.search(previous)
                and not _NEGATED.search(previous)
                and not _OMITTED.search(previous)
            )
        phase = _context(clause, _PHASE) or phase
        partition = _context(clause, _PARTITION) or partition
        for kind, hit in _candidates(clause, kinds, continued_training=continued):
            if kind == "epochs":
                hit["_object"] = _training_object(clause)
                prefix = parts[index - 1] if index else ""
                hit["_next"] = bool(
                    index
                    and _EPOCH.search(previous)
                    and _NEXT_FINE_TUNE.match(prefix + clause)
                    and not _context(previous, _PHASE)
                )
            yield (
                kind,
                {
                    "phase": phase,
                    "partition": partition,
                    "dataset": dataset,
                    **hit,
                },
            )
        previous = clause


def _training_object(clause: str) -> str:
    """仅取紧邻训练动词的显式对象，不将泛指模型或代词当作名称。"""
    match = _TRAINED_OBJECT.match(clause)
    if not match or _OTHER.search(clause) or _EXCLUDED_SETTING.search(clause):
        return ""
    return (match[1] or match[2]).casefold().removesuffix(" model")


def _conditional_stop(text: str) -> dict[str, Any] | None:
    """从同段开头提取带对象的验证停止条件，保留整段证据的原始坐标。

    Notes
    -----
    不跨越其他模型、训练阶段、问题或反事实。学习率调度本身不构成
    训练停止，必须由独立的停止句把验证表现与终止条件关联起来。
    """
    start = len(text) - len(text.lstrip())
    head = text[start : start + 1201]
    if not re.search(r"\btraining (?:stop|is halted|was halted)", head, re.I):
        return None
    subject = ""
    position = 0
    for boundary in _SENTENCE.finditer(head.removesuffix(".") + "."):
        sentence = head[position : boundary.start()].strip()
        if boundary.start() > 1200 or boundary[0][0] in "?!？！\n\r":
            break
        if (
            _OTHER.search(sentence)
            or _NEGATED.search(sentence)
            or _context(sentence, _PHASE)
        ):
            break
        if not position:
            subject = _training_object(sentence)
            if not subject or _COLUMN_EPOCH.search(sentence):
                break
        elif _STOP_RULE.match(sentence) and sentence.casefold().startswith("training "):
            if re.search(
                r"\b(?:dev|validation|held[- ]out)\b", sentence, re.I
            ) and re.search(
                r"\b(?:improv\w*|plateau\w*|decreas\w*|increas\w*)\b", sentence, re.I
            ):
                return {
                    "start": start,
                    "end": start + boundary.start(),
                    "quote": head[: boundary.start()],
                    "value": "",
                    "role": _STOP_ROLE,
                    "_object": subject,
                }
            break
        elif not re.search(r"\blearning rate\b", sentence, re.I) or re.search(
            r"\b(?:model|network|classifier|encoder|decoder|training)\b", sentence, re.I
        ):
            break
        position = boundary.end()
    return None


def _epoch_counterexample(statement: str) -> str:
    """检查普通提取未命中的备选配置，不能据此单独填写训练总量。

    Parameters
    ----------
    statement
        经阶段、早停、范围等检查的训练列匹配副本。

    Returns
    -------
    str
        括号参数组中的独立时长，或明确对照另一模型时肯定句中的时长。
        条件不清晰时返回空串。仍由调用方保留完整原句和字符区间。
    """
    if "(" not in statement or "|" in statement:
        return ""
    core = _ALTERNATIVE_DURATION.sub("", statement)
    if (
        _OTHER.search(core)
        or _OMITTED.search(core)
        or _NEGATED.search(core)
        or _EXCLUDED_SETTING.search(core)
        or len(_EPOCH.findall(core)) != 1
    ):
        return ""
    if core != statement:
        # 括号只排除另一模型的数字。仍须有明确训练动作，不能取比较对象的值。
        if not _TRAIN_ACTION.search(core):
            return ""
        return next((hit["value"] for _, hit in _sentence_hits(core, {"epochs"})), "")
    for match in _MODEL_PARAMETERS.finditer(core):
        if not (
            re.search(
                r"\bwe (?:(?:consider|adopt|train)(?:ed)?|used?)\b",
                core[: match.start()],
                re.I,
            )
            or re.match(
                r"\s+(?:was|is) (?:used|adopted|trained)\b", core[match.end() :], re.I
            )
        ):
            continue
        terms = [term.strip() for term in match[1].split(",")]
        if any(
            re.search(
                r"\b(?:optimizer|learning rate|batch size|dropout|"
                r"units?|hidden size|layers?)\b",
                term,
                re.I,
            )
            for term in terms
        ):
            return next(
                (
                    term
                    for term in terms
                    if re.fullmatch(r"[1-9]\d{0,6}\s+epochs?", term, re.I)
                ),
                "",
            )
    return ""


def _epoch_hits(statement: str) -> Iterator[tuple[str, dict[str, Any]]]:
    """只在整句没有普通候选时，补录待核对的设置。"""
    matched = False
    for hit in _sentence_hits(statement, {"epochs"}):
        matched = True
        yield hit
    if not matched and (value := _epoch_counterexample(statement)):
        yield (
            "epochs",
            {
                "value": value,
                "phase": _context(statement, _PHASE),
                "partition": "",
                "dataset": "",
                "role": _SETTING_ROLE,
            },
        )


def _resolve(kind: str, field: str, evidence: list[dict[str, Any]]) -> dict[str, Any]:
    """区分未提取、明确值和多值冲突，不以频率投票。"""
    if kind == "epochs":
        phase = _context(field, _PHASE)
        alternatives = [e for e in evidence if e.get("role") == _SETTING_ROLE]
        stops = [e for e in evidence if e.get("role") == _STOP_ROLE]
        evidence = [
            e
            for e in evidence
            if not e.get("role")
            and (e["phase"] == phase or (not phase and e["phase"] == "finetune"))
        ]
    if kind in _METRICS:
        spec = _metric_field(field)
        assert spec is not None
        _, partition, dataset = spec
        if dataset:
            evidence = [e for e in evidence if e.get("dataset") == dataset]
        if partition:
            evidence = [e for e in evidence if e["partition"] == partition]
    result = {
        "kind": kind,
        "status": "unsupported" if kind == "unsupported" else "missing",
        "value": "",
        "evidence": evidence,
    }
    known = [e for e in evidence if e["value"]]
    if kind == "target_labels":
        states = {e["usage"] for e in known}
        counts = {e["count"] for e in known if e["count"] is not None}
        if "test_only" in states and counts <= {0}:
            states.discard("unused")
            known = [e for e in known if e["usage"] != "unused"]
        result.update(usage=next(iter(states), "unknown"), count=None)
        if len(states) > 1 or len(counts) > 1:
            result.update(usage="conflict", status="conflict")
            return result
        if counts and result["usage"] != "test_only":
            result["count"] = next(iter(counts))
            known = [e for e in known if e["count"] is not None]
        elif _COUNT_FIELD.search(field):
            return result
    if not known:
        return result
    values = {e["value"] for e in known}
    if kind == "target_labels":
        values = {
            (e["count"], bool(re.search(r"每类|per class", e["value"], re.I)))
            for e in known
        }
    if kind == "epochs":
        values = {int(re.search(r"\d+", value)[0]) for value in values}
        if not phase and len(values) == 1:
            normal = {e["_object"] for e in known if not e["phase"] and e["_object"]}
            fine = [e for e in known if e["phase"] == "finetune"]
            if any(not e["phase"] for e in known) and any(
                e["_next"] or (e["_object"] and not normal.issubset({e["_object"]}))
                for e in fine
            ):
                result["status"] = "conflict"
                return result
            conditional = [e for e in stops if not normal.issubset({e["_object"]})]
            if conditional:
                result.update(status="conflict", evidence=evidence + conditional)
                return result
        # 先有同阶段的肯定证据才允许备选配置提出异议。单独、重复或同值均不变。
        if alternatives and len(values) == 1:
            phases = {e["phase"] for e in known}
            conflicts = [
                e
                for e in alternatives
                if e["phase"] in phases
                and int(re.search(r"\d+", e["value"])[0]) not in values
            ]
            if conflicts:
                result.update(status="conflict", evidence=evidence + conflicts)
                return result
    if kind in _METRICS:
        values = {
            (Decimal(v.rstrip("%％").strip()), v.endswith(("%", "％"))) for v in values
        }
        # 不同实验碰巧同分也不能合成一项。限定列已在上游筛掉其他条件。
        conditions: dict[str, set[str]] = {}
        for hit in known:
            for key, value in {
                **hit.get("_conditions", {}),
                "partition": hit["partition"],
                "dataset": hit["dataset"],
            }.items():
                if value:
                    conditions.setdefault(key, set()).add(value)
        if any(len(group) > 1 for group in conditions.values()):
            result["status"] = "conflict"
            return result
    if len(values) > 1 or (
        kind in _METRICS and any(e["partition"] == "mixed" for e in known)
    ):
        result["status"] = "conflict"
    else:
        result.update(status="found", value=known[0]["value"])
        if (
            kind == "target_labels"
            and result["usage"] == "test_only"
            and re.search(r"训练|\btraining\b", field, re.I)
        ):
            # 对训练使用情况回答“否”，保留测试专用的实际证据和用途标志。
            result["value"] = "否"
    return result


def _table_conditions(columns: list[str], values: list[str]) -> dict[str, str] | None:
    """读取本文行的显式条件。分区名与划分编号分开处理，拒绝重复或混合列。"""
    conditions: dict[str, str] = {}
    for column, value in zip(columns[1:], values[1:]):
        name = column.casefold()
        if name in {"数据集", "dataset"}:
            key = "dataset"
        elif name in {"模型", "model"}:
            key = "model"
        elif name in {"backbone", "骨干", "骨干网络"}:
            key = "backbone"
        elif name in {"预算", "budget"}:
            key = "budget"
        elif name in {"epochs", "训练轮数", "轮数"}:
            key = "epochs"
        elif name in {"分区", "partition", "subset", "set"} or _SPLIT_COLUMN.fullmatch(
            name
        ):
            key = "split"
            for partition, pattern in _PARTITION_PREFIXES:
                if re.fullmatch(pattern, value, re.I):
                    key, value = "partition", partition
                    break
            else:
                if (
                    not _SPLIT_COLUMN.fullmatch(name)
                    or _context(value, _PARTITION)
                    or re.search(r"训练|验证|测试|\btrain(?:ing)?\b", value, re.I)
                    or not re.fullmatch(r"[\w .:#%/：-]{1,60}", value)
                    or _OMITTED.search(value)
                    or value.casefold() in {"none", "无"}
                ):
                    return None
        else:
            continue
        if key in conditions or value.casefold() in {"", "-", "—", "?", "n/a"}:
            return None
        conditions[key] = value
    return conditions


def _collect_table_metrics(
    passage: dict[str, Any], evidence: dict[str, list[dict[str, Any]]]
) -> None:
    """只读列数相同、明确给出方法和指标的简单竖线表。

    数值证据为本文方法所在整行。表头单独记录位置，夹在中间的基线行
    不作为该值的证据。遇到空行、列数或表头变化后停止复用旧表头。
    """
    columns: list[str] = []
    start = 0
    for line in passage["text"].splitlines(keepends=True):
        row = line.strip()
        offset = start + len(line) - len(line.lstrip())
        start += len(line)
        if row.count("|") < 2 or len(row) > 1200:
            columns = []
            continue
        cells = row.removeprefix("|").removesuffix("|")
        values = [item.strip() for item in cells.split("|")]
        if re.fullmatch("方法|算法|模型|method|approach|model", values[0], re.I):
            columns = values
            header, header_offset = row, offset
            continue
        if not columns or len(columns) != len(values):
            columns = []
            continue
        if not re.fullmatch(
            r"本方法|本文(?:方法)?|所提方法|ours|our method", values[0], re.I
        ):
            continue
        conditions = _table_conditions(columns, values)
        if conditions is None:
            continue

        def record(kind: str, number: str, dataset: str, partition: str) -> None:
            """保留独立表头与数据行，条件只跟随当前行。"""
            source = {
                k: passage.get(k)
                for k in ("paper_id", "chunk_id", "page", "location", "title")
            }
            source.update(phase="", partition=partition, dataset=dataset)
            for quote, start_at, role, value in (
                (header, header_offset, "表头", ""),
                (row, offset, "数据行", number),
            ):
                evidence[kind].append(
                    {
                        "_conditions": conditions,
                        **source,
                        "quote": quote,
                        "start": start_at,
                        "end": start_at + len(quote),
                        "role": role,
                        "value": value,
                    }
                )

        if "split" in evidence and "split" in conditions:
            record("split", conditions["split"], "", "")
        for field, number in zip(columns[1:], values[1:]):
            key = _metric_field(re.sub(r"\s*[（(]\s*[%％]\s*[）)]$", "", field))
            if not key or not re.fullmatch(r"\d{1,3}(?:\.\d+)?[%％]?", number):
                continue
            kind, partition, dataset = key
            if dataset and conditions.get("dataset", dataset) != dataset:
                continue
            dataset = conditions.get("dataset", dataset)
            if partition and conditions.get("partition", partition) != partition:
                partition = "mixed"
            else:
                partition = conditions.get("partition", partition)
            if kind not in evidence or Decimal(number.rstrip("%％")) > 100:
                continue
            if re.search("[%％]", field) and not number.endswith(("%", "％")):
                number += "%"
            record(kind, number, dataset, partition)


def extract_fields(
    passages: list[dict[str, Any]], fields: list[str]
) -> dict[str, dict[str, Any]]:
    """逐列提取一篇论文的实验描述，保留可直接回查的原文位置。

    Parameters
    ----------
    passages : list[dict[str, Any]]
        同篇已授权原文片段，包含 paper_id、chunk_id、text 和可选页码等。
    fields : list[str]
        一列一个目标，支持训练轮数、目标标签、划分、OA、AA 或准确率。

    Returns
    -------
    dict
        原列名对应 kind、status、value 和 evidence。start、end 为原片段内
        左闭右开字符偏移。仅 found 返回展示值。目标标签另含 usage 与 count。
    """
    columns = {field: field_kind(field) for field in fields}
    kinds = set(columns.values())
    other_kinds = kinds - {"epochs"}
    evidence: dict[str, list[dict[str, Any]]] = {kind: [] for kind in kinds}
    if len({p["paper_id"] for p in passages}) > 1:
        raise ValueError("矩阵抽取一次只允许读取一篇论文。")
    for passage in passages:
        text = passage["text"]
        if "epochs" in kinds and (stop := _conditional_stop(text)):
            evidence["epochs"].append(
                {
                    **{
                        k: passage.get(k)
                        for k in ("paper_id", "chunk_id", "page", "location", "title")
                    },
                    **stop,
                }
            )
        if kinds & {"split", *_METRICS}:
            _collect_table_metrics(passage, evidence)
        start = 0
        for boundary in _SENTENCE.finditer(text + "\n"):
            end = boundary.start()
            quote = text[start:end].strip()
            offset = text.find(quote, start, end)
            start = boundary.end()
            if not quote or len(quote) > 1200 or quote.endswith(("吗", "么")):
                continue
            if boundary[0][0] in "？?":
                continue
            # 竖线表由本文行专门解析，避免把对照行的划分当作正文条件。
            prose = (
                other_kinds - {"split", *_METRICS}
                if quote.count("|") >= 2
                else other_kinds
            )
            groups = [_sentence_hits(quote, prose)] if prose else []
            if "epochs" in kinds and _COLUMN_EPOCH.search(quote):
                following = _SENTENCE.split(text[start : start + 240], maxsplit=1)[0]
                statement = _epoch_statement(
                    quote, text[max(0, offset - 320) : offset], following
                )
                if statement:
                    groups.append(_epoch_hits(statement))
            for hits in groups:
                for kind, hit in hits:
                    evidence[kind].append(
                        {
                            "paper_id": passage["paper_id"],
                            "chunk_id": passage["chunk_id"],
                            "page": passage.get("page"),
                            "location": passage.get("location"),
                            "title": passage.get("title"),
                            "quote": quote,
                            "start": offset,
                            "end": offset + len(quote),
                            **hit,
                        }
                    )
    results = {
        field: _resolve(kind, field, evidence[kind]) for field, kind in columns.items()
    }
    # 不向矩阵缓存复制用于消歧的额外表格内容。
    for hits in evidence.values():
        for hit in hits:
            hit.pop("_conditions", None)
            hit.pop("_object", None)
            hit.pop("_next", None)
    return results
