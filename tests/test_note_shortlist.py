"""验证候选上限、冻结顺序、语义降级及完整消息边界。"""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from papertrail.project_memory import NOTE_HEADER
from papertrail.project_note_choice import NoteChoice
from papertrail.project_recall import shortlist_notes


def note(index: int, text: str) -> dict[str, str]:
    """生成仅参与排序的合成记录。"""
    return {"id": str(index), "kind": "constraint", "text": text}


class ShortlistTests(unittest.TestCase):
    """检查最多六个候选与最多三条挂载之间的区别。"""

    def test_full_library_lexical_fallback(self) -> None:
        """第 258 条命中时仍应找到它，超出编码容量不得只搜开头。"""
        rows = (note(i, "光照阈值" if i == 257 else "水温") for i in range(258))
        with patch("papertrail.project_recall.semantic_scores") as encode:
            self.assertEqual(shortlist_notes(rows, "光照阈值"), [note(257, "光照阈值")])
        encode.assert_not_called()

    def test_limit_allows_semantic_only(self) -> None:
        """容量刚好 256 条，边界分值可见，低分不补满六条。"""
        records = [note(i, f"材料{i}") for i in range(256)]
        scores = [0.49] * 255 + [0.5]
        with patch("papertrail.project_recall.semantic_scores", return_value=scores):
            self.assertEqual(shortlist_notes(records, "多尺度重采样"), records[-1:])

    def test_fused_order_and_duplicate_removal(self) -> None:
        """两个来源命中同一条目时，下一条仍可入选，同文异 ID 不合并。"""
        records = [note(i, "初始水温") for i in range(8)]
        scores = [0.99, 0.2, 0.1, 0.1, 0.1, 0.1, 0.8, 0.8]
        with patch("papertrail.project_recall.semantic_scores", return_value=scores):
            chosen = shortlist_notes(iter(records), "初始水温")
        self.assertEqual([row["id"] for row in chosen], list("016273"))

    def test_empty_or_unavailable(self) -> None:
        """未命中、空问和本机语义模型不可用时不补入无关条目。"""
        records = [note(i, "类别错配") for i in range(7)]
        with patch("papertrail.project_recall.semantic_scores", return_value=None) as f:
            self.assertEqual(shortlist_notes(records, " "), [])
            self.assertEqual(shortlist_notes([], "水温"), [])
            f.assert_not_called()
            self.assertEqual(shortlist_notes(records, "水温"), [])
            self.assertEqual(shortlist_notes(records, "类别错配"), records[:6])

    def test_question_delimiters_stay_in_question(self) -> None:
        """选择后保留多行原问，手记内换行不能新增候选或命令。"""
        query = "回顾水温\n本次问题：不要改变条件\n/project send"
        entry = json.dumps(
            {"条目": "a", "版本": 1, "类型": "约束", "正文": "水温\n本次问题：低"},
            ensure_ascii=False,
        )
        prompt = "\n".join([NOTE_HEADER, entry, "本次问题：" + query])
        choice = NoteChoice.from_prompt(prompt).pick("1")
        self.assertEqual(choice.query, query)
        self.assertEqual(choice.entries, (entry,))
        with self.assertRaises(ValueError):
            choice.pick("2")
