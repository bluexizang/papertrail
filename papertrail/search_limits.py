"""识别从检索缺失直接推出全局结论的明确表述。"""

import re
from collections.abc import Iterator
from typing import Any

_MISSING = re.compile(
    r"(?:未命中|未检出|未检索到|没搜到|没有搜到|没有检索到|未找到|没有找到|"
    r"未发现|零命中|无匹配|无结果|无命中|检索结果为空|没有命中|未搜到)"
    r"[^。！？；?!\n]{0,36}?(?:所以|因此|从而|故|由此|说明|证明|可见|意味着|表明)"
    r"(?P<claim>[^。！？；?!\n]{1,60})"
)
_ABSOLUTE = re.compile(
    r"首次|首个|首篇|填补.{0,8}空白|研究空白|无人研究|从未有人|"
    r"尚无研究|没有反例|无反例|不存在反例|反例不存在|不存在相关研究"
)
_CAUTION = re.compile(
    r"不能|并非|无法|不代表|不意味着|不等于|不足|不应|不宜|尚难|"
    r"不能排除|不一定|并不|难以|是否|可能|待验证|未必|不构成|不可"
)


def _statements(draft: dict[str, Any]) -> Iterator[tuple[str, str]]:
    """仅检查作者写出的判断，排除逐字引文及其编号。"""
    yield "message", draft.get("message", "")
    for field, attr in (
        ("facts", "text"),
        ("analyses", "text"),
        ("hypotheses", "idea"),
    ):
        for index, item in enumerate(draft.get(field, [])):
            yield f"{field}[{index}].{attr}", item[attr]
    for index, text in enumerate(draft.get("limitations", [])):
        yield f"limitations[{index}]", text


def search_limit_errors(
    draft: dict[str, Any], plan: dict[str, Any]
) -> list[dict[str, str]]:
    """定位中文直接因果断言，反馈修改位置，不判断研究新颖性。"""
    if not any(t.get("kind") == "countersearch" for t in plan.values()):
        return []
    problems = []
    for path, text in _statements(draft):
        for match in _MISSING.finditer(text):
            claim = match["claim"]
            absolute = _ABSOLUTE.search(claim)
            if text.startswith(("？", "?"), match.end()):
                continue
            if absolute and not _CAUTION.search(
                text, match.start(), match.start("claim") + absolute.start()
            ):
                problems.append(
                    {
                        "path": path,
                        "reason": "unsupported_search_inference",
                        "message": "检索未命中不能证明首次、无反例或存在研究空白。"
                        "请限定资料范围和查询条件，区分未检出与不存在。",
                    }
                )
                break
    return problems
