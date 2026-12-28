"""反证检索后明显越界的因果推论。"""

import unittest

from papertrail.search_limits import search_limit_errors


class SearchLimitTests(unittest.TestCase):
    """限定检查范围并验证不确定性表达。"""

    plan = {"c": {"kind": "countersearch"}}

    def test_unsupported(self) -> None:
        """定位问题字段，忽略引用中的文字。"""
        draft = {
            "message": "没有找到，因此我们是首次提出。",
            "facts": [{"text": "未检出，所以尚无研究。"}],
            "analyses": [{"text": "未命中，说明不了问题。无结果，故存在研究空白。"}],
            "hypotheses": [{"idea": "没搜到，因此不存在反例。"}],
        }
        errors = search_limit_errors(draft, self.plan)
        self.assertEqual(
            [item["path"] for item in errors],
            ["message", "facts[0].text", "analyses[0].text", "hypotheses[0].idea"],
        )
        self.assertEqual(search_limit_errors(draft, {}), [])

    def test_qualified(self) -> None:
        """保留提问、原始引文和保守表述。"""
        for text in (
            "未命中不能证明首次。",
            "未检出，所以不能说没有反例。",
            "没有找到，这意味着我们是首次提出吗？",
            "本次未发现反例，因此需要进一步检索。",
            "在给定条件下未找到。这可能是研究空白。",
        ):
            draft = {
                "message": text,
                "facts": [
                    {"text": "作者声称", "citations": [{"quote": "未命中故首次"}]}
                ],
            }
            self.assertFalse(search_limit_errors(draft, self.plan))
