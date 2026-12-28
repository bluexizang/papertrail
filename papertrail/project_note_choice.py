"""本机手记选择器。序号只对应本次已展示的版本，永不触发自动发送。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace

from papertrail.project_memory import NOTE_HEADER, choice_lines, verify_note_lines
from papertrail.projects import ProjectStore
from papertrail.request_scope import InputScope, input_scope


def _allow_notes(query: str) -> None:
    """只核对提问本身，不能用候选手记中的内容扩大范围。"""
    if input_scope(query) is not InputScope.NORMAL:
        raise ValueError("本次问题限制了资料使用，请取消挂载手记后重新提问。")


@dataclass(frozen=True, slots=True)
class NoteChoice:
    """仅保存在当前终端循环中的候选快照，显示更多时不重排。"""

    query: str
    entries: tuple[str, ...]
    expanded: bool = False

    @classmethod
    def search(cls, store: ProjectStore, thread: str, query: str) -> NoteChoice:
        """由显式查询建立最多六条候选，最初仅显示前三条。"""
        if len(query) > 8000 or not query.strip():
            raise ValueError("请在 /project choose 后输入问题，最多 8000 字符。")
        _allow_notes(query)
        return cls(query, choice_lines(store, thread, query))

    @classmethod
    def from_prompt(cls, prompt: str) -> NoteChoice:
        """从已生成的手记预览取回原文，问题中的换行与同名标记原样保留。"""
        notes, sep, query = prompt.partition("\n本次问题：")
        header, *entries = notes.split("\n")
        if header != NOTE_HEADER or not sep or not 1 <= len(entries) <= 3:
            raise ValueError("手记预览无效，请重新选择。")
        return cls(query, tuple(entries))

    @property
    def visible(self) -> tuple[str, ...]:
        """只允许使用屏幕已显示的序号。"""
        return self.entries if self.expanded else self.entries[:3]

    def more(self) -> NoteChoice:
        """保留原候选顺序，显示余下条目。"""
        if self.expanded or len(self.entries) <= 3:
            raise ValueError("没有更多手记，请重新检索。")
        return replace(self, expanded=True)

    def _line(self, number: int, *, full: bool) -> str:
        """沿用屏幕上的原序号，长手记只在本机对照时展开。"""
        row = json.loads(self.visible[number - 1])
        body = json.dumps(row["正文"], ensure_ascii=False)
        if not full and len(body) > 320:
            body = f"长记录（{len(row['正文'])} 字），用 /project peek {number} 查看"
        return f"{number}. [{row['类型']}] {row['条目']} v{row['版本']}  {body}"

    def display(self, store: ProjectStore, thread: str) -> str:
        """在本机列出候选，长记录只提供定位，不截断否定条件。"""
        verify_note_lines(store, thread, self.visible)
        lines = [
            "仅供挑选，可能含无关记录。选中后还需核对完整原文。",
            "本机语义模型不可用、超时或有效手记超过 256 条时，仅按词面查找。",
        ]
        lines.extend(self._line(i, full=False) for i in range(1, len(self.visible) + 1))
        remaining = len(self.entries) - len(self.visible)
        if remaining:
            lines.append(f"/project more 展开其余 {remaining} 条，当前序号不变。")
        example = "1,3" if len(self.visible) >= 3 else "1"
        lines.append(
            f"/project peek {example} 对照全文，/project pick {example} 选取并预览"
            "（每次 1 至 3 条）。"
            "其他输入取消，不能直接发送候选列表。"
        )
        return "\n".join(lines)

    def _numbers(self, positions: str) -> list[int]:
        """先整批校验已展示的序号，查看和选取共用同一规则。"""
        if not re.fullmatch(r"[1-6](?:(?:\s*[,，]\s*|\s+)[1-6]){0,2}", positions):
            raise ValueError("请输入 1 至 3 个已显示的不同序号，例如 1,3。")
        order = [int(value) for value in re.findall("[1-6]", positions)]
        if len(set(order)) != len(order) or max(order) > len(self.visible):
            raise ValueError("序号重复或未显示，请重新预览并选择。")
        return order

    def peek(self, store: ProjectStore, thread: str, positions: str) -> str:
        """复核当前列表，在本机按指定顺序对照全文，保留原候选。

        Parameters
        ----------
        store, thread
            当前项目库及绑定会话。
        positions
            已展示的不同序号，最多三条。

        Returns
        -------
        str
            只供阅读的原文。此步骤不会构造可确认的模型消息。
        """
        order = self._numbers(positions)
        verify_note_lines(store, thread, self.visible)
        lines = [self._line(number, full=True) for number in order]
        lines.append(
            "尚未选中。原列表编号不变，可继续 /project peek 查看，"
            "或用 /project pick 加序号选取。"
        )
        return "\n".join(lines)

    def pick(self, positions: str) -> NoteChoice:
        """只保留按指定顺序选中的完整条目，越界和重复一律整批拒绝。"""
        return NoteChoice(
            self.query, tuple(self.visible[i - 1] for i in self._numbers(positions))
        )

    def preview(self, store: ProjectStore, thread: str) -> str:
        """逐项复核手记，将所有所选项和原问题生成不可拆分的待确认消息。

        Returns
        -------
        str
            与既有手记消息采用同一协议，便于执行图在派发和恢复前再次复核。
        """
        if not 1 <= len(self.entries) <= 3:
            raise ValueError("请选择 1 至 3 条手记。")
        _allow_notes(self.query)
        verify_note_lines(store, thread, self.entries)
        prompt = "\n".join((NOTE_HEADER, *self.entries, "本次问题：" + self.query))
        if len(prompt) > 8000:
            raise ValueError("所选手记和问题合计超过 8000 字符，请重新选择更少手记。")
        return prompt
