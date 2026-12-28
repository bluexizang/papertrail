"""识别用户原始问题开头的当轮范围命令，不解析引语或正文中的示例。"""

from __future__ import annotations

import re

TURN_COMMANDS = frozenset({"/only", "/fresh", "/no-memory"})


def split_turn_command(question: str) -> tuple[str, str]:
    """只消费连续的独立命令词，混用时优先采用最窄范围。

    Parameters
    ----------
    question
        用户原始输入，尚未移除引号或替换标点。

    Returns
    -------
    tuple of str
        命令和用于判断进一步限制的正文。无命令时返回空命令和原文。
    """
    command = ""
    end = 0
    for word in re.finditer(r"\S+", question):
        if word[0] not in TURN_COMMANDS:
            break
        if command != "/only":
            command = word[0]
        end = word.end()
    return command, question[end:].lstrip() if command else question
