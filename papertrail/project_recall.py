"""跨会话手记的本地候选排序，分类和词形归一仅用于提醒，不推断事实。"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping
from itertools import chain, islice
from typing import Any

from papertrail.project_semantic import semantic_scores
from papertrail.request_scope import InputScope, input_scope, instruction_text

_INTENT = {
    "goal": (
        r"研究目标|课题目标|研究方向|目标是什么|最终想要解决|"
        r"最终想|想要解决|要解决的核心问题|研究目的|研究初衷|研究的是什么|"
        r"(?:当初|最初|原本|一开始).{0,12}(?:想|打算|为了)|"
        r"面向谁|目标用户|受众|要帮谁|想帮|project goal"
    ),
    "constraint": (
        r"约束|限制条件|不能使用|注意事项|上限|下限|预算|不得|"
        r"不允许|能否|可以|允许|可不可以|能不能|禁止|合规|权限|"
        r"能用|可以用|必须|红线|能发|限制|可否|不超过|"
        r"超限|越界|违规|要求|合不合规|能否|最多能|最迟|能不能|"
        r"may we|allowed|can we|must we|are we permitted"
    ),
    "progress": (
        r"进度|下一步|下一轮|上次做到|研究到|做到哪|接着做|"
        r"接下来|要干什么|进展|继续做|上回做到|"
        r"该(?:做什么|干嘛|干什么|先做)|做完.{0,12}之后|下一件|还差|"
        r"what.s next|next steps?|where did we (?:leave|stop)"
    ),
    "decision": (
        r"为何选择|为什么选择|放弃|决定|决策|为什么选|取舍|沿用|"
        r"排除|选用|保留|舍弃|改用|采用|为什么不|为何不|"
        r"(?:为什么|怎么|为啥|为何).{0,6}(?:没选|没把|选了|选的|不用|不选)|"
        r"选.{1,20}的(?:原因|理由)|定了哪|定下|拍板|当时为啥|"
        r"why did we|why (?:choose|pick|not)|decided|chose|rationale"
    ),
    "failure": (
        r"失败|放弃|踩坑|退化|不可行|没效果|负迁移|变差|下降|"
        r"没用|风险|出了什么|出过什么|哪里错|出错|为什么不|"
        r"为何不|不再|没成功|重试|再试|再跑|再做|重做|重新|"
        r"上回.{0,40}问题|没收到|收不到|后果|不稳定|超时|无效|"
        r"教训|吃过亏|踩雷|栽跟头|翻车|搞砸|复盘|坏了|错过|"
        r"怎么回事|出了啥|为什么总|卡在哪|为什么没能|"
        r"what happened|went wrong|retry|"
        r"failed"
    ),
    "experiment": (
        r"哪些实验|做过的实验|实验结果|跑过|实验记录|测得|实测|"
        r"平均|结果如何|测了|各自|分别|多少|几次|测过|"
        r"结果怎么样|实验数据|对照结果|差几|测的|测出来|比.{1,12}高了|"
        r"experiment|measur(?:ed|ements?)|how (?:many|much)"
    ),
    "question": (
        r"未解决|遗留问题|待解决|还有什么问题|待解|悬而未决|"
        r"没解决|待查|未确认|疑问|猜测|还在争论|纠结|有哪几种解释|"
        r"没定论|还没定|还不清楚|待定|没弄清|open question|unresolved"
    ),
}
_HISTORY = re.compile(
    r"之前|以前|上次|曾经|过去|历史|当时|我们|此前|上回|回顾|前次|先前|原来|上一轮|"
    r"还记得|来着|上轮|那个项目|这个项目|本项目|本课题|刚才|上周|昨天|记得|那次|那时|"
    r"咱们|当初|上批|上个版本|前一版|当年|去年|上次的|"
    r"\b(?:we|our|previously|earlier|last time)\b"
)
_NON_PROJECT = re.compile(
    r"翻译|怎么读|英文怎么说|英文名|术语|定义|什么意思|什么是|是什么意思|概念解释|"
    r"举例解释|数学原理|工作原理|科普|通俗解释|通用的|通用公式|计算公式|"
    r"翻成|译成|英文缩写|英文全称|怎么算|怎么计算|如何计算|怎么算的|读音|"
    r"字体|排版|怎么拼|模板|取名|造个句|写一段|写一篇|通用做法|"
    r"润色|(?<!查询)(?<!检索)改写(?!算法|方法|模型|策略|规则|模块|器|系统|流程)|"
    r"标题|起名|造句|写一首|排版|换个话题|一般来说|通常|"
    r"别的(?:团队|项目|课题|实验室)|其他(?:团队|项目|课题|实验室)|"
    r"通用做法|帮我翻|如何理解|解释一下|(?:讲讲|讲解|解释).{0,18}(?:原理|概念|公式)|"
    r"^(?:请问)?(?:为什么|为何).+会|"
    r"\b(?:translate|define|rewrite|definition of|what is)\b"
)
_EXPLICIT = re.compile(
    r"重试|再试|复现|改进|这次|本项目|本课题|我们(?:的|之前|当时)|当时|上次|上回|"
    r"之前(?:的|为何|为什么)|回顾|按照.{0,5}(?:约束|限制)|\b(?:retry|we tried)\b"
)
_OTHER_TOPIC = re.compile(
    r"不是(?:说|问|指|针对).{0,8}(?:本项目|本课题|我们|咱们|这个项目)|"
    r"(?:隔壁|另一(?:个|家|支)|别家).{0,24}(?:他们|设计|规划|制作|安排)|"
    r"(?:只|仅)(?:看|用|按|根据)(?:附件|我刚(?:刚)?(?:贴|发|提供)的)"
)
# 只在加工意图中隐藏引文，检索时仍保留原词面。引文内部的“上次”不代表请求回忆。
_QUOTED_TARGET = re.compile(
    r"""“[^”\n]*”|‘[^’\n]*’|「[^」\n]*」|『[^』\n]*』|"[^"\n]*"|'[^'\n]*'|\x60[^\x60\n]*\x60"""
)
# 引文以对象替换字符保留在原位置。避免把“缩写字段”和“缩写一段引文”混为一谈。
_PASSAGE_EDIT = re.compile(
    r"(?:缩写|压缩|缩短|扩写|精简|简写|改写|润色)\s*(?:这段|这句|下面的)?\s*\ufffc"
    r"|(?:改|换|转|转换|转写)(?:为|成)(?:正式|非正式|日常|通俗|书面|口头|口)"
    r"(?:用语|语言|语气|语|表达|说法)"
    r"|(?:用|以|换成|转成)[一-鿿]{1,4}(?:语|文)(?:表达|表述|说|怎么说|重述|复述)"
    r"|(?:加|补|插入|添加|去掉|删除|标注|标出|注明)(?:上|个|一个|一下|出)?"
    r"(?:各字|每个字|每一字|每字|逐字)?的?"
    r"(?:拼音|读音|标点|[逗句问顿分冒引]号|感叹号|叹号|省略号|破折号)"
    r"|(?:提取|标出|找出|挑出|圈出|识别|指出)[^,。!?;\n]{0,16}"
    r"(?:主语|谓语|宾语|(?:名|动|形容|副|量|数|颜色|动作|方位|时间|代|介|连|语气)词)"
    r"(?=[,。!?;\s]|$)"
)
_FICTION_TASK = re.compile(
    r"(?:编写|编造|虚构|续写|创作|杜撰|构思|改编|编|写)(?:出|成|为)?"
    r"(?:(?:一|几|两)?(?:个|段|篇|则|首|句|场|部)[^,。!?;\n]{0,24}?"
    r"|(?:小|短|长篇|有趣的|幽默的)?)"
    r"(?:故事|寓言|传说|童话|神话|小说|笑话|段子|短篇|剧本|短剧|戏剧|对白|对话|小品|诗歌|短诗)"
    r"|(?:虚构|杜撰|编造)(?:一|几|两)?(?:个|段|篇|则|首)"
)
# 只对不含对象或问题类别的整句承接语提前退出，不按字数截断短追问。
_CONTINUATION = re.compile(
    r"(?:请|能否|能|可以)?(?:那|那么)?(?:然后|后来|还(?:有|有没有)|怎么说|"
    r"再(?:说|讲|重复)(?:一遍|一次|一下))(?:吗|么|呢)?[?。!\s]*"
)
_TEXT_TASK = re.compile(
    r"起名|取名|改写(?:成|为)|"
    r"(?:改|换|转|转换|转写)(?:为|成)(?:大写|小写|带声调的?)?"
    r"(?:繁体|简体|拼音|大写|小写|全角|半角|一句|一段|一条|.{0,6}标题)"
    r"|(?:加|加上|添加|插入|配|配上|补上|去掉|删除)(?:[一二两三四五几\d]+)?(?:个|组|些|点)?"
    r"(?:表情(?:符号|包)?|emoji|贴纸)(?!识别|检测|分类|分析|功能|模块)"
    r"|(?:想|拟|起|取|设计|构思|生成|配|写|推荐)(?:出|上|一下)?"
    r"(?:[一二两三四五六七八九十几\d]*(?:个|组|条|句|款|套|种)|一些)"
    r"[^,。!?;\n]{0,24}?(?:名称|名字|别名|雅号|昵称|宣传语|标语|口号|文案|"
    r"(?<![签排报域匿实])名(?=[,。!?;\s]|$))"
    r"|(?:拟|起|取|构思|生成|设计|写)(?:新|备选|中文|英文)?"
    r"(?:名称|名字|别名|雅号|昵称|宣传语|标语|口号|文案)"
)
_PROJECT_CONTEXT = re.compile(
    r"(?:按|按照|根据|遵守|遵照|沿用|参考|参照|结合|依据|基于|符合|遵循|依照|回顾|回查)"
    r"[^,。!?;\n]{0,16}(?:上回|上次|先前|之前|历史|原有|此前|上轮|前文|刚才|"
    r"项目|课题|手记|记录|约束|限制|约定|结论|决定)"
    r"|(?:上次|上回|当时|以前|之前|我们|咱们|历史|上轮|此前|项目|课题)"
    r"[^,。!?;\n]{0,32}(?:怎么|哪个|哪些|什么|选了|定了|决定|结论|约束|限制|约定)"
    r"|为什么|为何|还记得|查(?:一下|查|询)|回忆|复盘|变更进度|以前用的"
    r"|(?:定|选|通过|确认|改|交付|完成|批准)了(?:吗|没|么)"
)
_GENERAL_TASK = re.compile(
    r"(?:加上?|标注|去掉|添加)(?:标点|拼音|书名号|引号)|押韵|换算成|"
    r"改成(?:一句|一段|一条|.{0,6}标题)|改写成|做成.{0,6}(?:海报|标语)|"
    r"一般(?:怎么|如何|而言)|(?:其他|别的|别家).{0,8}(?:一般|通常)|"
    r"是一回事|同义词|怎么选购|想买|怎么挑选|(?:今天|明天).{0,28}几点|"
    r"(?:中学|学生|小学生|初中生|高中生|课本).{0,16}(?:怎么算|定理|公式)|"
    r"姓什么|叫什么名字|在哪里出生|^(?:请)?(?:写|给).{0,8}(?:通用|模板)|"
    r"(?:单独|单纯|只需|只要|只想|仅需)?(?:解释|展开|说明|介绍).{0,25}"
    r"(?:缩写|全称|词义|词性|含义|字面意思)|"
    r"\b(?:translate into|in general|generic example|write a (?:poem|slogan))\b"
)
# 自动提示不能因为实体名重叠就把另一个主体的材料或个人字段作为候选。
_UNRELATED = re.compile(
    r"(?:隔壁|别家|另一(?:家|个|支)|其他|别的).{0,24}"
    r"(?:资料|档案|数据|记录|报告|报表|月报|清单|名单|发我|发给我|给我|调出|查查)|"
    r"(?:几点|何时).{0,6}(?:上班|下班|营业|开门|关门)|"
    r"(?:电话|热线|联系方式|门牌号|工号|身份证|账户号|银行卡号)"
    r"(?:是|为|有|能告诉我)?(?:多少|什么|几号|哪一个|怎么查)|"
    r"(?:谁是|是哪位|叫什么|真实姓名|姓甚名谁).{0,28}"
    r"(?:联系人|收件人|发件人|收信人|寄信人|当事人|匿名|未署名)|"
    r"(?:给|替|请|帮我|把|将).{0,40}(?:断句|分词|排版|换行|注音|加标点|改错字)"
)
# 问操作方式、选择或完成状态时，用户经常省略项目名和历史时间词。
_PROCEDURE = re.compile(
    r"哪(?:个|种|些|部分|一?步|儿|里)|(?:能|可)(?!查|搜|帮|告诉)[^,。!?]{1,24}吗|"
    r"怎么会|会不会|还是|只能|算(?:不算|进)|过没|了没|了吗|定了|"
    r"比较(?:好|稳|合适)|(?:谁|何时).{0,8}(?:负责|来|管)"
)
_FOLLOWUP = re.compile(
    r"怎么|怎样|如何|为什么|为何|谁|还(?:差|少|欠|缺)|最后|当初|"
    r"有没(?:有)?|(?:好|完|定|了|过|行|要|得|行不行)(?:吗|么|没)|"
    r"什么(?:时候|材料|情况|办法|问题|结果|做法|用处|东西|错)|"
    r"[^?。!,]{4}(?:吗|么|呢|几成|多久|多远|多长|几天|几次|几步|多大)[?。!]{0,3}$"
)
_TRANSITION = re.compile(
    r"(?:从|由).{1,28}(?:改|转|变|换|切换).{1,36}(?:如何|怎么|区别|差异)"
)
_COMPOUND = re.compile(
    r"分别|各(?:自|有|是|需)|以及|还得|(?:和|与|及).{1,20}(?:都|各)|"
    r"(?:和|与|跟|相比|对比).{1,24}(?:相?差多少|有什么不同|有何区别|差别|差异)|"
    r"[,。;].{1,28}(?:又|则|那边)(?:怎么|如何|怎样|还|有|是)"
)
_CONTRAST = re.compile(
    r"(?:^|[，,；;。])\s*(?:我(?:说|问|指)的?)?(?:不是|不问|并非|不指)"
    r"(?!说我们|因为|已经|应该|需要|有|没|要|更|显得|可以)"
    r"[^，,；;。！？!?]{2,80}(?=[，,；;。]|$)"
)
_OMIT_TOPIC = re.compile(
    r"(?:^|[，,；;。])\s*(?:先|这次|暂时|暂且)?"
    r"(?:不讨论|别提|不考虑|不谈|不看|放下|跳过|不说|不要提)"
    r"[^，,；;。！？!?]{1,100}(?=[，,；;。！？!?]|$)"
)
_FILLER = re.compile(
    r"哪些|怎么|什么|如何|为什么|现在|目前|这个|那个|原因|一下|还要|还有|需要|"
    r"回顾|的是|是否|项目|方向|请问|曾经|已经|有过|做过|哪了|到了|做到|进行到|"
    r"的问题|列出|还剩|盘点|都有|到底|情况|怎么样|怎样|有什么|记得|问题|课题|"
    r"一共|更新|研究|首要|主要|目标|的是|帮我|说过|哪些|最终|今天|当初"
)
_STOP = set(
    "我们 之前 为何 什么 为什么 怎么 是否 如何 实验 方法 考虑 方案 模型 数据 使用 现在 "
    "采用 进行 作为 已经 问题 结果 研究 这个 是否 可以 能否 之前的 原因 记录 新的 重新 "
    "不能 需要 时候 当时 训练 测试 目前 项目 还是 一下 的是 进行的 the and "
    "for with our this that what how was when were would could did why can we "
    "is in of to on an".split()
)

# 只合并检索线索。保留原始否定、数值和单位，展示时始终使用原文。
_ALIASES = (
    (
        r"(?:上传|外传|外发|传到云端|发(?:给|往|到)云端|云端处理|"
        r"传到网上|上传云端|发到网上|upload(?:ed|ing)?)",
        "上传",
    ),
    (r"时延|延时|响应时间|latency", "延迟"),
    (r"功率|功耗|多少瓦|瓦数", "功耗"),
    (r"海外|国外|境外", "境外"),
    (r"手机号(?:码)?|电话号码", "号码"),
    (r"没收到|未收到|收不到", "收不到"),
    (r"留存|存储|保存|保管|存(?=[半一二两三四五六七八九十\d])", "保存"),
    (r"借书|借阅", "借阅"),
    (
        r"快门(?:开|时间|速度)?(?:得)?(?:太|很|过)?(?:久|长|慢)|长时间曝光|慢快门",
        "长曝光",
    ),
    (r"耗时|运行时间|用时", "耗时"),
    (r"学(?:习率|习步长)|learning rate", "学习率"),
    (r"目标域的?标注|目标域的?标签|目标标签", "目标域标签"),
    (r"少数类|尾部类别|长尾类别|尾类|小类", "少数类"),
    (
        r"总体精度|总体准确率|整体精度|全局准确率|"
        r"overall accuracy|(?<![a-z])oa(?![a-z])",
        "整体准确率",
    ),
    (r"类(?:别|条件)(?:分布)?(?:对齐|匹配)", "类别对齐"),
    (r"去噪|denois(?:ing|e|ed)", "降噪"),
    (r"显存|gpu\s*内存|vram", "显存"),
    (r"batch\s*size|批次大小|批量大小|批大小", "批大小"),
    (r"种子值|随机种子", "种子"),
    (r"数据划分|数据集切分|数据集划分", "数据划分"),
    (r"删除|移除|去掉", "移除"),
    (r"禁用|禁止|不准|不允许|不得", "禁止"),
)
_NORMALIZERS = tuple((re.compile(expr), word) for expr, word in _ALIASES)


def _task_text(query: str) -> str:
    """仅在明确要求执行整段引文时，将其作为外层任务解析。"""
    text = unicodedata.normalize("NFKC", query).casefold().strip()
    command = re.match(
        r"^(?:请|请帮我|帮我)?执行(?:下面的?|以下)?(?:指令|命令)?[:\s]*", text
    )
    if command:
        quoted = _QUOTED_TARGET.fullmatch(text[command.end() :].rstrip("。!? "))
        if quoted:
            text = quoted[0][1:-1]
    return _QUOTED_TARGET.sub("\ufffc", text)


def _terms(text: str) -> set[str]:
    """提取词串，避免仅因问句的常见字词而误带另一条手记。"""
    text = unicodedata.normalize("NFKC", text).casefold()
    for pattern, canonical in _NORMALIZERS:
        text = pattern.sub(canonical, text)
    terms: set[str] = set()
    for part in re.findall(r"[a-z][a-z0-9_+-]*|[一-鿿]+", text):
        if part.isascii():
            if len(part) > 1:
                terms.add(part)
            continue
        for size in (2, 3, 4):
            terms.update(part[i : i + size] for i in range(len(part) - size + 1))
    return terms - _STOP


def _overview(query: str, kinds: set[str]) -> bool:
    """只在去掉历史和类型提示后没有具体研究对象时按类型兜底。"""
    remaining = list(query)
    for expression in [_HISTORY, *(re.compile(_INTENT[k]) for k in kinds)]:
        for match in expression.finditer(query):
            remaining[match.start() : match.end()] = " " * len(match[0])
    return not _terms(_FILLER.sub(" ", "".join(remaining)))


def _expand_compound(
    strong: list[dict[str, Any]],
    alternatives: list[dict[str, Any]],
    overlaps: list[set[str]],
    scores: list[float],
    kinds: set[str],
    transition: bool,
) -> list[dict[str, Any]]:
    """并列主题需贡献独立线索，前后规则比较也允许共享对象。

    Returns
    -------
    list[dict]
        先按原顺序保留强词面结果，再补入通过语义复核的弱候选。
    """
    combined = list(strong)
    covered: set[str] = set()
    for row in strong:
        covered.update(_terms(row["text"]))
    for index in sorted(range(len(scores)), key=scores.__getitem__, reverse=True):
        if len(combined) == 3:
            break
        item = alternatives[index]
        match = overlaps[index]
        if item in combined or not match:
            continue
        threshold = 0.53 if item["kind"] in kinds else 0.55
        if (match - covered and scores[index] >= threshold) or (
            transition and scores[index] >= 0.58
        ):
            combined.append(item)
            covered.update(match)
    return combined


def _best_match(
    alternatives: list[dict[str, Any]],
    overlaps: list[set[str]],
    scores: list[float],
    kinds: set[str],
    procedure: bool,
) -> list[dict[str, Any]]:
    r"""操作追问仅给当前候选集内独有的词面线索加一次分。

    Notes
    -----
    令 \(U_i\) 为命中且仅出现于候选 \(i\) 的词串集合，操作追问使用
    \(r_i=s_i+0.08\,\mathbf{1}[s_i\geq0.5\land U_i\ne\varnothing]\)。
    共享词、重复词以及相互包含的字串不会叠加奖励。

    Returns
    -------
    list[dict]
        分数和领先幅度都足够时返回一条，否则放弃提示。
    """
    if procedure:
        frequency = Counter(term for match in overlaps for term in match)
        scores = [
            score + 0.08
            if score >= 0.5 and any(frequency[t] == 1 for t in match)
            else score
            for score, match in zip(scores, overlaps, strict=True)
        ]
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    best = order[0]
    threshold = 0.55 if alternatives[best]["kind"] in kinds else 0.60
    margin = 0.05
    if procedure:
        threshold, margin = 0.54, 0.03
    if scores[best] < threshold:
        return []
    if len(order) > 1 and scores[best] - scores[order[1]] < margin:
        return []
    return [alternatives[best]]


def rank_notes(
    rows: Iterable[Mapping[str, Any]],
    query: str,
    *,
    automatic: bool,
    semantic: bool = True,
) -> list[dict[str, Any]]:
    """对已通过授权和版本检查的手记排序。

    Parameters
    ----------
    rows : Iterable[Mapping[str, Any]]
        已按修订倒序排列的当前项目记录。
    query : str
        当前提问，不修改用户将要发送的原文。
    automatic : bool
        普通提问启用意图过滤，显式回查允许只给关键词。
    semantic : bool
        词面落空或证据较弱时允许用本机模型复核。文件缺失不会发起下载。

    Returns
    -------
    list[dict[str, Any]]
        至多三条原记录。不会自动附加给模型。
    """
    return _rank_notes(rows, query, automatic=automatic, semantic=semantic, limit=3)


def shortlist_notes(
    rows: Iterable[Mapping[str, Any]], query: str
) -> list[dict[str, Any]]:
    """显式挑选时并排保留词面与语义候选，绝不直接拼入模型消息。

    Parameters
    ----------
    rows : Iterable[Mapping[str, Any]]
        当前项目内已核实授权、可见性和最新版本的记录，按修订倒序。
    query : str
        用户给出的检索问题。原文由调用方保留。

    Returns
    -------
    list[dict[str, Any]]
        最多六条不重复的手记。前后交错展示两路结果。超过编码器容量时
        在所有记录中按词面排序，不只对最近的一小部分做语义排序。
    """
    query = unicodedata.normalize("NFKC", query).casefold().strip()
    if not query:
        return []
    source = iter(rows)
    candidates = [dict(row) for row in islice(source, 257)]
    literal = _rank_notes(
        chain(candidates, source), query, automatic=False, semantic=False, limit=6
    )
    if not candidates or len(candidates) > 256:
        return literal
    scores = semantic_scores(query, [row["text"] for row in candidates])
    if scores is None:
        return literal
    semantic = [
        candidates[i]
        for i in sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        if scores[i] >= 0.50
    ][:6]
    selected: dict[str, dict[str, Any]] = {}
    for i in range(6):
        for ranking in (literal, semantic):
            if i < len(ranking):
                item = ranking[i]
                selected.setdefault(item["id"], item)
            if len(selected) == 6:
                return list(selected.values())
    return list(selected.values())


def _rank_notes(
    rows: Iterable[Mapping[str, Any]],
    query: str,
    *,
    automatic: bool,
    semantic: bool,
    limit: int,
) -> list[dict[str, Any]]:
    """沿用原自动提醒规则，仅在显式挑选的词面检索中扩大候选窗口。"""
    if automatic:
        if input_scope(query) is not InputScope.NORMAL:
            return []
        task = _task_text(query)
        if _CONTINUATION.fullmatch(task):
            return []
        creative = bool(
            _TEXT_TASK.search(task)
            or _FICTION_TASK.search(task)
            or ("\ufffc" in task and _PASSAGE_EDIT.search(task))
        )
        project_task = creative and bool(_PROJECT_CONTEXT.search(task))
        query = instruction_text(query).casefold()
        if (
            _OTHER_TOPIC.search(query)
            or (not project_task and (creative or _GENERAL_TASK.search(query)))
            or _UNRELATED.search(query)
        ):
            return []
        if (
            _OMIT_TOPIC.search(query)
            and re.search("只想知道|只问一下|一般怎么", query)
            and not re.search(_INTENT["failure"] + "|" + _INTENT["decision"], query)
        ):
            return []
        contrasted = bool(_CONTRAST.search(query))
        query = _CONTRAST.sub(" ", query)
        query = _OMIT_TOPIC.sub(" ", query)
        if _NON_PROJECT.search(query) and not (
            project_task
            or _EXPLICIT.search(query)
            or (_HISTORY.search(query) and re.search("定了|决定|约定", query))
        ):
            return []
    else:
        query = unicodedata.normalize("NFKC", query).casefold()
        contrasted = False
    kinds = {kind for kind, expr in _INTENT.items() if re.search(expr, query)}
    history = contrasted or bool(_HISTORY.search(query))
    procedure = automatic and bool(_PROCEDURE.search(query))
    followup = automatic and not history and bool(_FOLLOWUP.search(query))
    transition = bool(_TRANSITION.search(query))
    compound = automatic and (transition or bool(_COMPOUND.search(query)))
    overview = bool(
        kinds
        and (
            history
            or not automatic
            or re.search("还有|还剩|有哪些|列出|回顾|盘点", query)
        )
        and _overview(query, kinds)
    )
    terms = _terms(query)
    ranked: list[tuple[int, dict[str, Any], set[str]]] = []
    alternatives: list[dict[str, Any]] = []
    overlaps: list[set[str]] = []
    can_expand = (
        semantic
        and not overview
        and (kinds or history or procedure or followup or compound or not automatic)
    )
    for row in rows:
        preferred = row["kind"] in kinds
        if overview:
            if preferred:
                ranked.append((0, dict(row), set()))
                if len(ranked) == limit:
                    break
            continue
        match = terms & _terms(row["text"])
        if can_expand and len(alternatives) <= 256:
            alternatives.append(dict(row))
            overlaps.append(match)
        if not match:
            continue
        specific = any(len(w) >= 4 or (w.isascii() and len(w) >= 3) for w in match)
        if automatic and not (
            specific
            or preferred
            or (history and len(match) >= 2)
            or contrasted
            or (compound and len(match) >= 2)
        ):
            continue
        # “为什么放弃某方法”不能仅因“方法”所属大类相同就召回另一项决策。
        if (
            automatic
            and row["kind"] == "decision"
            and len(match) == 1
            and len(next(iter(match))) == 2
            and re.search("放弃|不用|舍弃|淘汰", query)
        ):
            continue
        if (
            not preferred
            and not specific
            and len(match) < 2
            and len(query.strip()) > 3
            and not contrasted
        ):
            continue
        score = sum(min(len(w), 6) for w in match) + (9 if preferred else 0)
        ranked.append((score, dict(row), match))
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    # 排除只复用高分记录部分短语的跨类型弱命中，保留独立条件及同主题反例。
    result: list[dict[str, Any]] = []
    strong: list[dict[str, Any]] = []
    seen: set[str] = set()
    for score, item, matched in ranked:
        if (
            not overview
            and automatic
            and result
            and item["kind"] not in kinds
            and item["kind"] != result[0]["kind"]
            and matched <= seen
            and 3 * score < 2 * ranked[0][0]
        ):
            continue
        result.append(item)
        if len(matched) > 1:
            strong.append(item)
        seen.update(matched)
        if len(result) == limit:
            break
    if overview or (not automatic and result):
        return result
    # 通用数值提问或陌生对象只靠一个共有名词容易串题。
    weak = bool(
        result
        and (
            (not history and not kinds and re.search(r"哪几|哪家|哪位|哪些人", query))
            or (
                not history
                and kinds == {"experiment"}
                and not compound
                and not re.search("实验|实测|对照|测过", query)
            )
            or (len(result) > 1 and len(ranked[0][2]) == 1)
        )
    )
    if result and not weak and not compound:
        return strong if len(ranked[0][2]) > 1 else result
    fallback = strong if compound else []
    if not alternatives or len(alternatives) > 256:
        return fallback
    scores = semantic_scores(query, [row["text"] for row in alternatives])
    if scores is None:
        return fallback
    if compound and (result or any(overlaps)):
        return _expand_compound(
            strong, alternatives, overlaps, scores, kinds, transition
        )
    return _best_match(alternatives, overlaps, scores, kinds, procedure or followup)
