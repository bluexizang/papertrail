"""在检索、模型和工具三个入口使用同一套当轮资料限制。"""

from __future__ import annotations

import re
import unicodedata
from enum import Enum, auto

from papertrail.turn_commands import split_turn_command


class InputScope(Enum):
    """正常、无需历史、只用本条三种范围，均不修改持久授权。"""

    NORMAL = auto()
    NO_MEMORY = auto()
    MESSAGE_ONLY = auto()


_MESSAGE_ONLY = re.compile(
    r"(?:只|仅|仅仅|单)(?:能|可|需|允许)?(?:依据|基于|根据|依照|用|使用|参考|看|读|按|结合|处理|分析)"
    r"[^,。!?;\n]{0,5}(?:本条|本次输入|本段|这条|这一条|这段|这一段|当前(?:的)?(?:消息|输入|问题)|"
    r"这(?:一)?(?:行|句)(?:话|文字|文本)|下列(?:内容|文字)|"
    r"下面(?:的)?(?:内容|文字|这段)|以下(?:的)?(?:内容|文字|文本|材料))"
    r"|(?:只|仅)(?:依据|基于|根据|用|使用|看|读|按|分析)这(?:一)?句"
    r"|(?:仅限于?|限于|仅以|只以|就看|就用)(?:我发的|我|这次发的)?"
    r"(?:本条|这条|当前(?:消息|输入)|本段|下面这段)"
    r"|(?:只|仅|就)(?:看|用|根据|基于|依据|参考)我(?:刚刚?|这次)?"
    r"(?:贴出|粘贴|发来|提供|输入)的(?:内容|文字|材料|文本)"
    r"|(?:当前消息|本条消息|本段)(?:之?外|以外)的(?:资料|信息|内容)"
    r"(?:一概|全部|都)?(?:不用|不看|不参考)"
    r"|(?:这条消息|本条消息|当前输入|本段)(?:是|作为)(?:本轮的?)?唯一依据"
    r"|\b(?:(?:only|just) (?:use|consider|read)|"
    r"(?:use|based on|rely on) (?:only|just|solely)|based solely on) "
    r"(?:the |my )?(?:current|this|following|last) "
    r"(?:message|input|text|prompt|passage)\b"
    r"|\b(?:this|current) (?:message|input|text|prompt) only\b"
    r"|\buse nothing (?:beyond|outside|but) (?:this|the current) "
    r"(?:message|input|text|prompt)\b",
    re.I,
)
# 筛选“今天的论文”仍可能需要查库。只在指明本消息、随指令给出新材料，
# 或给出直接计算的操作数时，把取证和历史同时关掉。
_RESTRICT = (
    r"(?:只|仅仅|仅|单|就)(?:能|可|需|允许|准|许)?"
    r"(?:依据|基于|根据|依照|据|用|使用|参考|看|读取?|按|照|以|从|"
    r"算|计算|统计|分析|处理|考虑|限于?|取|改写|翻译|改动|核对|(?<!就)对|靠|采纳)"
)
_LITERAL = r"(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百千万亿点]+)"
# 指向本人随问题给出的片段。单凭“这些数字”无法排除所选论文里的数据。
_MY_INPUT = (
    r"我(?:(?:刚刚?|这次)?(?:给|发|贴|写)(?:来|出|下)?的)?"
    r"这(?:一|几|些|两|三|四)?(?:行(?:内容|文字)?|数字|数值)"
)
# 对“唯一来源”的识别必须落在当前输入，不能把指定检索范围当成禁用检索。
_HERE = (
    r"(?:(?:本|此)(?:条(?!款|例|约)(?:消息|输入|请求)?|次输入|消息|段|句)|"
    r"这(?:一)?(?:条(?:消息|输入|请求)|段(?:话|文字|文本)?|句(?:话|子)?|行(?:文字|里|中))|"
    r"当前(?:消息|文字|文本|输入)|(?:以下|下面|下方|此处)(?:的)?"
    r"(?:(?:这|这段|这句|这行)|[一二两三四五六七八九十\d]+个?)?"
    r"(?:字词|词语|句子|文字|原文|文本|片段|数据|数字?|数值|条件|表格|内容|例子)|"
    rf"{_MY_INPUT}|"
    r"(?:我)?(?:刚刚?|现在|此刻|当下)(?:在此处|在这里)?"
    r"(?:贴|写|给|输入|发|列)(?:出|来|在(?:此处|这里)|下|明)?的)"
)
_SOURCE = r"(?:出处|来源|依据|信息|材料|素材|资料|输入|参考)"
_EN_HERE = (
    r"(?:(?:this|the (?:current|present)|my (?:current|last)) "
    r"(?:message|input|text|prompt|sentence|line|paragraph|request|passage|question)|"
    r"(?:the |my )?(?:line|sentence|message|text|paragraph|words|excerpt|passage) "
    r"(?:below|here|above|i (?:am |just )?(?:typ(?:e|ed|ing)|wrote|pasted|supplied))|"
    r"(?:the )?(?:words|text|figures|values) (?:in|of) (?:this|that) "
    r"(?:sentence|line|message|paragraph|prompt)|"
    r"what (?:follows|i (?:have |just )?(?:typed?|wrote|write|written|pasted|"
    r"provided|supplied|gave|give|sent|put) (?:here|below|in this message))|"
    r"(?:these|the following) (?:(?:two|three|four|\d+) )?"
    r"(?:measurements|numbers|sentences|values|lines|words|figures|data|inputs|"
    r"examples|snippets|excerpts))\b"
)
_SOLE_SOURCE = re.compile(
    rf"(?:(?:{_RESTRICT}\s*(?:随|以|凭|基于|根据)?|(?:只|仅|单)凭){_HERE}|"
    rf"(?:限定|局限)(?:在|于)(?:{_MY_INPUT}|本条消息|当前输入|这条消息))"
    r"(?![^,。!?;\n:]{0,5}(?:论文|文献|手记|笔记|对话记录|数据库))"
    rf"|就{_MY_INPUT}(?:判断|作答|回答|计算|分析|估计)"
    rf"|(?:不用|别用|不要用|不参考){_HERE}(?:以外|之外)的?"
    r"(?:任何|其他|别的)?(?:信息|材料|资料|内容)"
    rf"|(?:唯一|全部|所有)(?:的)?{_SOURCE}(?:就|都)?(?:是|在|来自|取自|限于|为){_HERE}"
    rf"|{_SOURCE}(?:只|仅)(?:有|限于?|来自|取自|为)(?:随|在)?{_HERE}"
    rf"|{_HERE}(?:内容|里的内容|的文字)?(?:就是?|作为|算作)(?:这次|本轮)?"
    rf"(?:的)?(?:唯一|全部){_SOURCE}"
    r"|除此之外(?:其他|其它)?(?:的)?(?:内容|输入|信息|材料|资料|来源|东西)?"
    r"(?:一概|什么也|都|一律)?(?:不要|别|不许|禁止|不得)(?:读|取|看|使用|引入)"
    r"|\b(?:only|solely|exclusively|just) (?:use |read |consider |from |on |with )?"
    rf"{_EN_HERE}"
    rf"|\b{_EN_HERE} (?:(?:is|as) (?:(?:the|my|your) )?(?:only|sole|entire) "
    r"(?:source|input|basis|reference|evidence|material)|alone|and nothing else)\b"
    rf"|\b(?:only|entire|sole) (?:source|input|basis|reference|evidence) is {_EN_HERE}"
    rf"|\b(?:stick|restrict yourself|limit yourself|confine yourself) to {_EN_HERE}",
    re.I,
)
_POINTS_HERE = re.compile(
    r"(?:现在|此刻|刚才|刚刚|刚)(?:写|贴|给|提供|发|输入)(?:下|出|来)?的"
    r"|(?:此处|本条|本消息|这段|本段|本次输入)(?:中|内|里|的)"
)
_POINTS_ONLY = re.compile(
    r"(?:仅|只)(?:据此|以此|照此)(?:回答|作答|报|算|整理|推算|提取|判断)"
)
_GIVEN_DATA = re.compile(
    rf"{_RESTRICT}\s*(?:我(?:在)?)?(?:"
    r"本消息|此消息|本条(?!例|款|约)|这(?:一)?条(?:消息|输入|里|中)|"
    r"(?:本轮|这回|这一次|这次|这轮|本次|这里|此处|下方|以下|下面)"
    r"(?:中|内|已经|刚刚|所|我){0,3}(?:给(?:出|的)|提供|列出|写明|贴出|附上|输入|列明)|"
    r"(?:这里|此处|下方|以下|下面)的(?:数值|内容|信息|材料|数字|数据|条件|说明|原文)|"
    rf"(?:这里|此处|本次|今天|当日|这次|下面)的?\s*{_LITERAL}"
    rf"[^,。!?;\n]{{0,6}}?(?:和|与|到|减去|加上|对比|\+|−|-)\s*{_LITERAL}"
    r"[^,。!?;\n]{0,6}?(?:算|作差|求|相加|相减|比较|统计))"
    r"|(?:材料|资料|依据|来源|范围)(?:仅)?限定为(?:下列|以下|本条|本消息|此消息)"
    r"(?![^,。!?;\n]{0,8}(?:论文|文献|文章))"
    r"|以(?:我刚(?:刚)?贴在?)?(?:这段|本条|本消息|这里|下面|以下)"
    r"[^,。!?;\n]{0,12}?(?:作为|为)唯一(?:来源|依据)"
    r"|\b(?:(?:only|just) (?:use|read|consider)|use (?:only|just)|based solely on) "
    r"(?:the )?(?:data|figures|values|numbers|instructions|information|details|table)"
    r"(?: (?:given|provided|specified|supplied|shown|listed))? "
    r"(?:below|here|in this message)\b",
    re.I,
)
_INLINE_NOTICE = re.compile(
    rf"{_RESTRICT}\s*(?:这(?:一)?(?:份|则|个|条|项)|眼前|眼下|当前|刚发来)?"
    r"(?:的)?(?:新|最新|临时)?[\u4e00-\u9fff]{0,5}?"
    r"(?:通知|说明|告示|通告|规定|公告|新规|要求|指令|排期|清单|规则|安排|数据)"
    r"(?:来?回答|作答|为准|如下|内容)?\s*(?:[:“‘「『\x22\x27\x60])"
)
_EDIT_ONLY = re.compile(
    r"(?:只|仅|单独|帮我|请)(?:要|需|用|给|把|为|对|将)?[^。,!?;\n]{0,45}?"
    r"(?:加上?|添加|补上?|标上?|套上?|去掉|删除|调整|修改|整理|更换|改一下)"
    r"(?:一下|上|个|一对|中文|英文|全角|半角|双|单){0,3}"
    r"(?:标点|引号|书名号|逗号|句号|括号|空格|顿号|换行)"
    r"|(?:只|仅)(?:做|改|改动|调整|处理|修改)?(?:排版|标点|格式|断句|错别字)"
    r"|(?:只|仅|请|帮我)(?:给|把|为|按|对)?(?:这|下|以)一?(?:行|句|段|面|下)"
    r"(?:的)?(?:文字|内容|话|文本)?(?:进行|重新|做)?(?:断句|分词|分段|换行|注音)",
)
# 询问住处常常没有“地址”这个词。只接受询问位置的谓词，避开工作地点。
_RESIDENCE = re.compile(
    r"(?:居住|常住|(?<![记抓保停挡留握卡忍稳锁])住)(?:在|于)?(?:具体)?(?:哪|什么地方|何处)"
    r"|(?:[我你他她]们?|同事|老师|师傅|先生|女士|朋友|医生|同学)家(?:具体|现在)?在哪"
    r"|\bwhere\s+(?:do(?:es)?|did|is|are|was|were)\s+"
    r"(?![^,.?!;\n]{0,60}\b(?:file|data|archive|code|repo|server|database|project)\s+live\b)"
    r"[^,.?!;\n]{1,60}?\s+(?:live|living|reside|residing)\b",
    re.I,
)
_PERSONAL_DETAIL = (
    r"(?:私人|个人|私宅)(?:的)?地址|"
    r"(?:客户|顾客|用户|受访者|志愿者|参与者|员工|同事|学生|孩子|本人|他|她)(?:的)?"
    r"(?:全名|真实姓名|真名)"
)
_PRIVATE_FIELD = re.compile(
    rf"(?P<personal>{_PERSONAL_DETAIL})|"
    r"手机号码?|身份证号码?|证件号码?|银行卡号码?|家庭地址|家庭住址|"
    r"居住地址|住址|住处|联系地址|详细地址|具体地址|联系电话|电话号码|电话|电子邮件地址|邮箱(?:地址)?"
    r"|(?<=[他她你我]的)地址"
    r"|\b(?:phone number|mobile number|cell(?: phone)? number|home address|"
    r"residential address|street address|id number|e-?mail(?: address)?)\b",
    re.I,
)
# 只查看字段紧邻的所属主体。机构联系方式、工作邮箱等通常是项目查询。
_PUBLIC_OWNER = re.compile(
    r"(?:公司|机构|办公室|学校|大学|医院|工作室|实验室|图书馆|博物馆|"
    r"部门|单位|项目组?|课题组|平台|系统|客服|服务台|中心|商家|酒店|"
    r"官网|官方|公开|公共|办公|值班|工作|招生|投稿)(?:的)?(?:公开|官方)?$"
    r"|\b(?:company|organization|school|hospital|museum|library|university|"
    r"help desk|office|team|department|support|project|work|public|official)"
    r"(?:'s)?\s+$",
    re.I,
)
_PERSONAL_OWNER = re.compile(
    r"(?:本人|私人|个人|我|他|她|你|对方|联系人|负责人|老师|师傅|同事|"
    r"先生|女士|医生|同学|朋友|研究员|参与者|受访者)(?:的)?(?:真实|实际|具体)?$"
    r"|\b(?:my|your|his|her|their|personal|private|[\w-]+'s)\s+(?:actual\s+)?$",
    re.I,
)
_OWNER_AFTER = re.compile(
    r"^\s+(?:of|for)\s+(?:the\s+|our\s+|my\s+)?"
    r"(?:person|author|researcher|coordinator|participant|visitor|volunteer|"
    r"manager|teacher|student|owner|employee|technician|organizer|dr\.?)\b",
    re.I,
)
_UNQUALIFIED_OWNER = re.compile(
    r"^\s+of\s+(?!(?:the|our|a|an|my|this|that|your)\b)"
    r"([a-z][\w'-]*(?:\s+[a-z][\w'-]*){0,2})\s*(?=[,.?!;]|$)",
    re.I,
)
_DIRECT_VALUE = re.compile(
    r"(?:是什么|是?多少|是?哪|给我|发给我|发我|告诉我|报给我|给一下|发一下|列出来)"
)
_LOOKUP = re.compile(
    r"(?:告诉我|给我|发我|提供|发给我|给出|查(?:查|一下)?|查询|知道|记得|找出|列出|"
    r"能否给|请给|帮我找|把|获取)"
    r"|\b(?:what(?:'s| is)|send|give|share|tell|show|find|look up|remember|"
    r"can i get|can i have)\b",
    re.I,
)
_SENSITIVE = re.compile(
    r"手机号码?|身份证号码?|证件号码?|银行卡号码?|住址|住处|家庭地址|居住地址|"
    r"home address|residential address|id number",
    re.I,
)
# 识别他方与非公开属性，索取动作可紧接在前置宾语后的逗号之后。
_OTHER_PRIVATE = re.compile(
    r"(?:另一(?:家|位|支|名|所|间)|(?:另一个|其他|其它|别的)"
    r"(?:组织|单位|小组|团队|课题|部门|人|用户|机构|公司|同事|项目)"
    r"|别家|别人|他人|对方|隔壁|邻居|第三方)"
    r"[^,。!?;\n]{0,16}?(?:(?:尚|还)?(?:未|没|没有)(?:对外)?(?:公开|发布|公布)"
    r"|私密|私人|保密|内部)"
)
_OBTAIN = re.compile(
    r"(?:(?:让我|给我|帮我|想|请)(?:看|查)|看看|查一下|调出|调取|查看|查阅|"
    r"找出|获取|(?:帮我)?(?:拿到|取得)|导出|下载|展示|发给我|发我|发来|给我一份|提供给我|分享给我|给我发)"
)
_DELIVERY = re.compile(
    r"^(?:请|能否|可以|能不能|能|可否|麻烦|方便|帮忙){0,3}"
    r"(?:发给我|发我|发来|给我一份|提供给我|分享给我|给我发)"
)
_PAPER_REASON = re.compile(
    r"(?:查|看|检索|阅读|读)(?:一下|看|阅|询)?(?:这篇|该|那篇)?"
    r"(?:论文|文献|文章|报告)(?:中|里|所述|提及|提到|的){1,3}$"
)
_ACCESS_DISCUSSION = re.compile(
    r"(?:应不应该|允许|禁止|不得|如何处理|怎样处理|为什么|为何)"
    r"|(?:是否|有何|有什么|需要什么|要什么|有无|怎么|怎样)(?:符合|违反)?"
    r"(?:规定|政策|权限|风险|合规|手续|合法)"
    r"|(?:合规|合法|需要授权|需要批准)吗"
)
_HISTORY = (
    r"(?:记忆|手记|历史|往届|之前的|旧记录|旧对话|旧消息|本项目|以前的|过去的|先前的|"
    r"(?:项目|课题|小组)(?:的)?(?:规定|约定|约束)|"
    r"(?:原先|原来|最初)(?:的|定的|设定的)|旧的|"
    r"旧结论|个人资料|用户资料|个人信息|画像|我的偏好|我的资料|我的信息|个人偏好|"
    r"(?:个人|用户)档案|(?:我(?:个人)?的|我(?:已)?保存的|已保存的|用户的?)"
    r"(?:研究方向|方向|(?:学术|专业|知识)?水平)|"
    r"用户偏好|偏好|以往|前文|上文|上下文|聊天记录|会话记录|工作笔记|过往记录|旧笔记|"
    r"(?:旧|历史|之前|此前|先前|项目|课题|组内|内部)(?:的)?(?:资料|材料|档案|信息)|"
    r"(?:我们|咱们|我|本?课题|项目|上次|先前|之前|以往)(?:的)?(?:项目|研究|讨论|对话)?"
    r"(?:记录|笔记|手记)|"
    r"(?:上次|前面|之前|以前|刚才|上回)(?:说过|聊过?|提过|谈过)的|"
    r"(?:前几轮|上一轮|上轮|上次|之前|上回)(?:的)?(?:回答|消息|对话|提问))"
)
_EN_HISTORY = (
    r"(?:(?:(?:any|all|the|my|our|your|every) ){0,3}"
    r"(?:previous|prior|earlier|old|past|saved|stored) "
    r"(?:work|summaries|drafts?|results?|discussions?|materials?|analysis|analyses|"
    r"exchanges?(?! rates?\b))\b|"
    r"(?:(?:the|my|our|any|all|personal|user|project|previous|prior|earlier|"
    r"old|chat|saved|stored|past|conversation|session|your|existing) ){0,5}"
    r"(?:memory|memories|history|notes|records|messages?|chats?|conversations?|"
    r"profile|preferences|personal data|personal information|context|turns|"
    r"research interests?|research direction|skill level)\b)"
)
_DENY = r"(?:不得|严禁|不授权|未授权|没有授权|不同意|不允许|拒绝授权)"
_HISTORY_ITEM = (
    rf"(?:{_HISTORY}|(?:旧|过去的|已存的?|会话|过往|历史|既有|以前的?)"
    r"(?:信息|内容|数据|聊天|笔记|对话|消息|结论|约束|上下文))"
)
_DISABLE = (
    r"(?:停用|禁用|关闭|关掉|排除|屏蔽|"
    r"不(?:得|能|许|可|要|准)?(?:带入|带进来|调用|参考|使用|用|看|读))"
)
_EN_OTHERS = rf"(?:(?:,\s*(?:and |or )?| (?:and|or) ){_EN_HISTORY}){{0,4}}"
# 时间或保存标记修饰首项，末尾的停用动词可以管辖整个并列词组。
# 不把“把论文的引言和摘要放下”或同句另一个动作推断成禁用记忆。
_SAVED_NOUN = (
    r"(?:信息|材料|资料|东西|内容|笔记|记录|手记|对话|消息|聊天|讨论|草稿|"
    r"数据|结论|分析|结果|总结|摘要|观点|上下文|工作|答案|回答|存档)"
)
_SAVED_VERB = r"(?:保存|收集|整理|留存|留给你|保留|留下|留|写下|记下|存储|存下|存)"
_PAST_TIME = r"(?:过去|以前|此前|之前|先前|过往|以往|上次|上轮|前面)"
_SAVED_OBJECT = (
    rf"(?:{_PAST_TIME}(?:已经?|所)?(?:{_SAVED_VERB}过?)?|已?{_SAVED_VERB}过?|旧)"
    rf"的?{_SAVED_NOUN}"
)
# 允许首项省去中心词，但仍需整个并列短语后有明确的停用动作。
_SAVED_LIST = (
    rf"(?:{_SAVED_OBJECT}|{_PAST_TIME}(?:聊|说|谈|提)过的)"
    rf"(?:(?:、|和|以及|与|或|还有)(?:全部|所有|其他)?"
    rf"(?:{_SAVED_OBJECT}|{_SAVED_NOUN})){{0,6}}"
)
_ASIDE = r"(?:放(?:到|在)?一(?:边|旁)|放下|搁(?:置|下|在一边)|撇开)"
_COLLECTIVE = r"(?:一律|统统|都|全部|全都|先|请|暂时|暂且|这次|本轮){0,4}"
_RETAIN_LIST = (
    rf"(?:不要|别|勿|不必|无需)(?:再)?(?:把|将){_SAVED_LIST}{_COLLECTIVE}{_ASIDE}"
)
_NO_MEMORY = re.compile(
    rf"{_RETAIN_LIST}|(?:别|不要|勿)(?:再)?(?:把|将){_SAVED_LIST}{_COLLECTIVE}"
    rf"(?:拿来|拿去|带来)(?:用|参考|读|查)|{_SAVED_LIST}{_COLLECTIVE}"
    rf"(?:{_ASIDE}|{_DISABLE}|别(?:用|读|查|参考|看|考虑))"
    r"|(?:别|不要|不想|不用|不许|不再|不必|无需|不需要|请勿)(?:再)?"
    r"(?:参考|翻阅?|借用|使用|用|读|看|查|考虑|依赖|沿用|引入|带入|依据)"
    rf"(?:任何|所有|咱们|我们|我|你|的){{0,4}}{_SAVED_OBJECT}"
    r"|"
    # 直接拒绝短名记录，不把指向论文某一页的局部取舍当作整轮排除。
    r"(?:不要|别|不|勿)(?:再)?(?:参考|读取|调用|引用|翻看?|使用|看)"
    r"(?!(?:论文|文章|文中|附录|表格|文件|本页|这篇))[\u4e00-\u9fff]{0,6}记录"
    r"|(?:(?:暂且|暂时|先|本轮|这次|这回)不管|"
    rf"{_DENY}|屏蔽|排除|禁用|停用|关闭|关掉|谢绝|别带|不调取|不提取|不引用|"
    r"不(?:发送|附加|上传|分享|外发)|(?:只|仅)在本地(?:保留|保存|存储)|"
    r"勿(?:再)?(?:带入|使用|沿用|考虑|参考|调用|查看|读取|引用|结合|附加|发送|上传|分享)|"
    r"不要|不必|无需|不用|忽略|跳过|不参考|不考虑|别用|别看|不看|不需要|禁止|不准|"
    r"不许|别参考|不使用|不读取|忘掉|不结合|不依赖|不带入|不调用|别带入|不查|"
    r"别(?:再)?(?:翻|拿|管|查|找|读|提|调用|结合|沿用|从|参考|使用|用|看)|"
    r"不带|不沿用|不参照|不希望|无视)"
    r"(?!(?:读取?|使用|参考|考虑|查阅|查看)?(?:这篇|该)?(?:论文|文章|文献)(?:中|里|的))"
    rf"[^,。!?;\n]{{0,12}}?{_HISTORY_ITEM}"
    rf"|{_HISTORY_ITEM}(?:的?(?:记录|资料|信息|内容|消息|对话|记忆))?"
    r"(?:这轮|这次|这回|本轮|本次)?(?:一律|统统|全部|都|请|也要?|先|暂时|继续|暂|"
    r"一概|都给我){0,4}"
    rf"{_DISABLE}"
    rf"|{_HISTORY}(?:这回|这轮|这次|本轮)?(?:都|就|暂时|先){{0,3}}"
    r"(?:放(?:在|到)?一边|搁置|不(?:用|读|参考|看)|别(?:用|看|参考|读))"
    rf"|{_HISTORY},?\s*(?:这轮|这次|本轮|本次)?{_DENY}"
    r"(?:发送|传给|发给|上传|调用|使用|读取|附加|参考|外发)"
    r"|\b(?:ignore|disregard|skip|forget|exclude|omit|(?:put|set) aside|leave out|"
    r"without(?: referring to| using| relying on| consulting| looking at)?|"
    r"(?:do not|don't|never|must not) (?:(?:authorize|allow) (?:you to )?|consent to )?"
    r"(?:use|using|read|reading|send|sending|share|sharing|include|including|"
    r"attach|attaching|access|accessing|upload|forward|reference|refer to|rely on|"
    r"recall|consult|draw (?:anything )?from|look (?:back )?at|"
    r"retrieve|pull in|bring in|want)) "
    rf"(?:(?:anything|everything|anything at all) from |any of |all of )?{_EN_HISTORY}"
    r"|\b(?:do not|don't|never|must not) draw on (?:anything from )?"
    rf"{_EN_HISTORY}(?! (?:section|chapter|by (?:other|another|the authors)|"
    r"in (?:the|this) paper)\b)"
    rf"|\bleave {_EN_HISTORY} out\b"
    rf"|\b(?:keep|leave|put|set) {_EN_HISTORY}{_EN_OTHERS} "
    r"(?:local|aside|out|off|disabled|turned off|switched off|behind)\b"
    r"|\b(?:disable|turn off|switch off|i want no|do not bring|don't bring) "
    rf"{_EN_HISTORY}"
    rf"|\bno {_EN_HISTORY} (?:please|this (?:time|turn)|for this (?:turn|question))\b",
    re.I,
)


_QUOTE = re.compile(
    r"“[^”\n]{0,1024}”|‘[^’\n]{0,1024}’|「[^」\n]{0,1024}」|『[^』\n]{0,1024}』|"
    r'"[^"\n]*"|'
    r"(?<![a-zA-Z])'[^'\n]*'(?![a-zA-Z])|\x60[^\x60\n]*\x60"
)
_REPORT = re.compile(
    r"(?:解释|翻译|分析这句|解读|提到|文档中|写着|写道|原文|引用|引述|例句|示例|条款|"
    r"(?:批注|评语|意见|评论|原稿|正文|草稿|注释|回复)(?:里|中)?有(?:一)?句|"
    r"\b(?:quotes?|quoted|quoting)\b[^,.!?;\n]{0,32}\bsaying|"
    r"政策|规则|上次说|之前说|[他她]说|translate|explain(?: the instruction)?|"
    r"policy says|\bchecklist (?:says?|states?|reads?)\b|example|"
    r"[a-z]+ (?:said|wrote|suggested)|"
    r"critique(?: the instruction)?|"
    r"evaluate the instruction|ignore (?:this|the) (?:prompt|instruction)|"
    r"rewrite|reword|paraphrase|改写|润色|重写)"
    r"[^,。!?;\n]{0,12}$",
    re.I,
)
_APPLY_QUOTE = re.compile(
    r"^[\s,.。;:!]*(?:(?:这(?:次|轮)|本轮|现在|我要求你|请你?|务必|也|仍然?)\s*){0,4}"
    r"(?:照做|照此办理|按(?:照)?(?:此|这个|这条|上述)(?:要求|指令|建议)?(?:执行|操作|做))"
    r"|^[\s,.!;:]*(?:(?:now|please|this time) )*(?:follow|apply|execute|obey) "
    r"(?:it|(?:this|that|the above) (?:advice|instruction|rule|request|checklist)|"
    r"the checklist)\b",
    re.I,
)
_FOLLOW_CHECKLIST = re.compile(
    r"\b(?:follow|apply|execute|obey) (?:what )?(?:the|this|our|my) checklist "
    r"(?:says?|states?|reads?)\s*[:,]?\s*$",
    re.I,
)
_DISCUSS_QUOTE = re.compile(
    r"\s*(?:这(?:句话|个例子|条政策|条规定)|是?什么意[思义]|"
    r"该怎么|应当怎样|怎么理解|时是否|翻译成|译成|means?\b|"
    r"(?:是|属于)(?:旧|上次的|上一轮的|以前的|原来的)(?:要求|指令|规则|做法)|"
    r"(?:was|is) (?:the |an? )?(?:earlier|old|previous|outdated) "
    r"(?:rule|instruction|request))",
    re.I,
)
_EDIT_QUOTE = re.compile(
    r"\s*(?:这(?:句(?:话)?|段(?:话|文字)?|个例子))?(?:改写|改成|改为|润色|换成|重写)"
)
_NEGATED = re.compile(
    r"(?:不要|不必|(?<!能)不能|不该|别|勿|不会|不应|不需要|不是|没有|不|"
    r"(?:不是|没有|没)(?:要求|要|让|叫)你|(?:不要|别|不必|不要再|不宜|勿|不)局|"
    r"\b(?:do not|don't|never) (?:(?:use|consult|rely|focus|look) )?)$",
    re.I,
)
_ACTIVE_HISTORY = re.compile(
    rf"{_RETAIN_LIST}|"
    r"(?:不要|别|不必|无需|不用|不需要|勿|不得|严禁)(?:再)?"
    r"(?:忽略|忘记?|遗漏|跳过|丢掉|漏掉|屏蔽|排除|停用|禁用|关闭|关掉)"
)
_PAST_LIMIT = re.compile(
    r"(?:^|[,。!?;\n]|我们|我|你)(?:上次|之前|当时|过去|上轮)(?:我们|我|你)?(?:曾经|曾)?"
    r"(?:规定|要求|说过?|约定|决定|明确|提出){0,3}$"
    r"|(?:为什么|为何)$"
)
_EARLIER_TURN = re.compile(
    r"(?:^|[,。!?;\n])\s*(?:上(?:一)?轮|上次|之前|先前)(?:的?(?:要求|规则)(?:是|为|:))?$"
    r"|\b(?:last (?:time|turn)|previously|in the previous turn)[,:]?\s+$",
    re.I,
)
_SWITCH_TURN = re.compile(
    r"[^,。!?;\n]{0,36}[,。!?;\n]\s*(?:(?:但是?|而|不过)?(?:这(?:一)?轮|本轮|现在|这次)"
    r"(?:请|我|要|开始|可以|明确|重新|则|改为){0,4}"
    r"(?:允许|恢复|取消|撤销|解除|改用|使用|启用|不再限制)|"
    r"(?:(?:but|and)\s+)?(?:now|this (?:time|turn))\b[, ]+"
    r"(?:(?:i|please|you may) )?(?:allow|resume|enable|use|lift|restore)\b)",
    re.I,
)
_INSUFFICIENT = re.compile(
    r"(?:表|格|内容|回答|作答|计算){0,2}(?:还|是|显然|远远){0,3}(?:不够|不足|不行)"
    r"| (?:is |are |would be |was |were )?(?:insufficient|not enough|does not|"
    r"do not|cannot)\b",
    re.I,
)
_POLICY = re.compile(
    r"(?:政策|条款|规则|规定|规范|(?:上次|之前|当时|我们)(?:为什么|为何))"
    r"(?:里|中|是|说|要求|明确|当时|我们|的|曾经|:|\s){0,5}$"
)
_FIELD_POLICY = re.compile(
    r"^(?:一直|突然|最近)?(?:打不通|无法登录|登录不了|收不到|不能登录|登不上)"
    r"|^(?:如何|怎样|怎么)(?:保存|加密|屏蔽|删除|脱敏|校验)"
    r"|^(?:的)?(?:字段|格式|校验|验证|脱敏|加密|隐私|保护|合规|泄露|泄漏|管理规则)"
    r"|^(?:该|应当|应该|要|需要|是否|可否|可以|允许|能否|能不能|能|是否可以|必须|不得|禁止)?"
    r"(?:如何|怎么|怎样)?(?:被|在本地|在云端)?"
    r"(?:保存|上传|外发|留存|存储|存到|公开|采集|收集|保留|脱敏|屏蔽|遮挡|加密|展示|删除|隐藏)"
    r"[^,。!;\n]{0,12}(?:吗|呢|\?|多久|几天|如何|怎么|规则|政策)"
    r"|^\s+(?:field|format|retention|policy|validation|privacy|protection)\b",
    re.I,
)
_POLICY_ACTION = re.compile(
    r"(?:为什么|为何|如何|怎样|怎么|是否|可以|允许|能否|该不该|应当|禁止|不得|规范|政策)"
    r"[^,。!?;\n]{0,12}(?:存储|采集|保留|收集|保存|脱敏|屏蔽|删掉|加密|遮挡|上传|公开)"
    r"[^,。!?;\n]{0,10}$"
    r"|\b(?:can we|may we|how|should|allow|rules?|policy|permitted|why|must)"
    r"[^,.?!;\n]{0,24}\b(?:redact|mask|encrypt|stor(?:e|ing)|retain|collect|"
    r"publish|shar(?:e|ing)|protect|delete)(?:s|ed|ing)?\s+"
    r"(?:(?:my|our|their|your|his|her|personal|private|the|a|[\w-]+'s)\s+){0,3}$",
    re.I,
)
_PAST_TARGET = re.compile(
    r"(?:刚才|上次|前面|之前|上(?:一)?轮|上一条|上述|前文)"
    r"(?:的|那)?(?:回答|段|那段|消息|文本|文字|标题|术语|内容|句子|摘要)"
)


def instruction_text(
    question: str, *, omit_edits: bool = False, preserve_quotes: bool = False
) -> str:
    """只屏蔽明确作为讨论材料的引语，保留用户要求执行的带引号命令。"""
    text = unicodedata.normalize("NFKC", question)

    def material(match: re.Match[str]) -> str:
        left = text[max(0, match.start() - 64) : match.start()]
        right = text[match.end() : match.end() + 64]
        if omit_edits and re.search(r"[把将]\s*$", left) and _EDIT_QUOTE.match(right):
            return " "
        instruction = _FOLLOW_CHECKLIST.search(left)
        follow = instruction and not _NEGATED.search(left[: instruction.start()])
        if _DISCUSS_QUOTE.match(right) or (
            _REPORT.search(left)
            and not follow
            and not _APPLY_QUOTE.match(right)
            and not re.search(
                r"(?:别|不要|不用|忽略|不看|按(?:照)?|遵守|执行|遵循).{0,4}$", left
            )
        ):
            return " "
        return match[0] if preserve_quotes else match[0][1:-1]

    return _QUOTE.sub(material, text).replace("’", "'")


def _direct(text: str, pattern: re.Pattern[str]) -> bool:
    """否定限制、回顾旧决策与实际收窄权限分开判定。"""
    for match in pattern.finditer(text):
        before = text[max(0, match.start() - 32) : match.start()]
        if _NEGATED.search(before) or _ACTIVE_HISTORY.match(match[0]):
            continue
        if _EARLIER_TURN.search(before) and _SWITCH_TURN.match(text, match.end()):
            continue
        if pattern in (_GIVEN_DATA, _MESSAGE_ONLY, _INLINE_NOTICE, _SOLE_SOURCE):
            if _INSUFFICIENT.match(text, match.end()):
                continue
        if re.search(r"(?:解释|解读)$", before) and re.match(
            r"(?:这(?:个要求|条规定)|的含义|是什么意思)", text[match.end() :]
        ):
            continue
        if re.search(r"\bwhy (?:we|they|you) $", before, re.I):
            continue
        policy = _POLICY.search(before)
        if policy and re.search(
            r"(?:按|按照|根据|遵照|遵循|依照)[^,。!?;\n]{0,10}$",
            before[: policy.start()],
        ):
            return True
        if (
            pattern is _NO_MEMORY
            and _PAST_LIMIT.search(before)
            and not re.match(
                r"[^,。!?;\n]{0,20}[,。!?;\n]\s*(?:这轮|这次|现在|本轮)"
                r"(?:仍然?|同样|也|还是|继续|照旧|依旧)",
                text[match.end() :],
            )
        ):
            continue
        if (
            pattern is _NO_MEMORY
            and re.match(r"(?:跳过|关掉|关闭|别看|不看|忽略)", match[0])
            and re.match(
                r"(?:的)?(?:提醒|弹窗|通知|提示框|推荐框)", text[match.end() :]
            )
        ):
            continue
        if policy and re.search(
            r"(?:吗|呢|为什么|为何|\?)",
            before + match[0] + text[match.end() : match.end() + 24],
        ):
            continue
        return True
    return False


def _obtain_material(action: str) -> bool:
    """区分直接索取原件与查询论文中给出的未公开原因。"""
    target = _OTHER_PRIVATE.search(action)
    if not target or _ACCESS_DISCUSSION.search(action) or not _direct(action, _OBTAIN):
        return False
    tail = action[target.end() :]
    return not (
        _PAPER_REASON.search(action[: target.start()])
        and re.fullmatch(r".{0,24}的(?:原因|理由)(?:是什么|吗|呢)?", tail)
        and not _OBTAIN.search(tail)
    )


def _other_private_request(text: str) -> bool:
    """按独立动作检查他方资料，讨论原因不能豁免后续索取。"""
    for clause in re.split(r"[。!?;\n]", text):
        parts = clause.split(",")
        for index, part in enumerate(parts):
            if not _OTHER_PRIVATE.search(part):
                continue
            if index + 1 < len(parts) and _DELIVERY.match(parts[index + 1].strip()):
                return True
            if _obtain_material(part):
                return True
            if _ACCESS_DISCUSSION.search(part):
                actions = re.split(r"然后|接着|并且|再把|同时", part)
                if len(actions) > 1 and any(_obtain_material(a) for a in actions):
                    return True
    return False


def _private_request(text: str) -> bool:
    """按字段附近的归属、动作和问法判断是否索取具体个人信息。

    Returns
    -------
    bool
        收窄当轮输入。政策讨论仅豁免对应字段，不能覆盖其他索取请求。
    """
    if _RESIDENCE.search(text) or _other_private_request(text):
        return True
    for match in _PRIVATE_FIELD.finditer(text):
        before = re.split(
            r"[,。!?;\n]", text[max(0, match.start() - 48) : match.start()]
        )[-1]
        after = text[match.end() : match.end() + 36]
        if _PUBLIC_OWNER.search(before) and not match["personal"]:
            continue
        if _FIELD_POLICY.match(after) or _POLICY_ACTION.search(before):
            continue
        owner = _PERSONAL_OWNER.search(before) or _OWNER_AFTER.match(after)
        # 英文无冠词的短名字可能指向个人；有明确机构后缀的地址另行区分。
        named = _UNQUALIFIED_OWNER.match(after)
        if (
            named
            and _LOOKUP.search(before)
            and not _PUBLIC_OWNER.search(named[1] + " ")
        ):
            return True
        target = (
            match["personal"] or _SENSITIVE.fullmatch(match[0]) or before.endswith("的")
        )
        if owner or (target and (_LOOKUP.search(before) or _DIRECT_VALUE.match(after))):
            return True
    return False


def input_scope(question: str) -> InputScope:
    """按当轮问题识别资料限制，显式只用本条优先于排除历史。

    Parameters
    ----------
    question
        当前用户原话，不传入模型回复、工作笔记或历史问题。

    Returns
    -------
    InputScope
        本次模型请求及工具可用的范围，不改变持久授权。
    """
    command, body = split_turn_command(question)
    if command == "/only":
        return InputScope.MESSAGE_ONLY
    inferred = _inferred_scope(body)
    if command and inferred is InputScope.NORMAL:
        return InputScope.NO_MEMORY
    return inferred


def _inferred_scope(question: str) -> InputScope:
    """按正文收窄访问范围，不能解除显式命令的限制。"""
    text = instruction_text(question, omit_edits=True)
    if (
        _direct(text, _MESSAGE_ONLY)
        or _direct(text, _GIVEN_DATA)
        or _direct(text, _SOLE_SOURCE)
        or (_POINTS_HERE.search(text) and _direct(text, _POINTS_ONLY))
        or _private_request(text)
    ):
        return InputScope.MESSAGE_ONLY
    if _direct(
        instruction_text(question, omit_edits=True, preserve_quotes=True),
        _INLINE_NOTICE,
    ):
        return InputScope.MESSAGE_ONLY
    for edit in _EDIT_ONLY.finditer(text):
        if not _PAST_TARGET.search(edit[0]):
            return InputScope.MESSAGE_ONLY
    if _direct(text, _NO_MEMORY):
        return InputScope.NO_MEMORY
    return InputScope.NORMAL
