"""仅在本机解释拟发送问题的当轮范围，不读取资料或构造模型请求。"""

from __future__ import annotations

from papertrail.request_scope import InputScope, input_scope
from papertrail.turn_commands import split_turn_command

_USAGE = "请用 /access 问题、/access /fresh 问题 或 /access /only 问题。"
_LIMITS = {
    InputScope.MESSAGE_ONLY: (
        "仅用本条。不给模型提供历史、个人资料、手记或论文目录，不允许工具取证。"
    ),
    InputScope.NO_MEMORY: (
        "排除历史。不带入旧对话、个人资料、手记和旧证据。可按当前来源设置重新查证。"
    ),
    InputScope.NORMAL: (
        "沿用已有授权。可能使用历史、获准的资料和所选来源。\n"
        "即使没有手记提醒，也可能带入旧对话。\n"
        "实际使用仍受任务类型、授权状态与来源设置限制。"
    ),
}


def access_preview(argument: str) -> str:
    """使用提问时的分类器，输出固定提示，不插入问题原文。

    Parameters
    ----------
    argument : str
        去掉预检命令后的问题，可带单轮范围前缀。

    Returns
    -------
    str
        当前问题的预判与正式提问方法。预检不保留下一轮选择。
    """
    question = argument.strip()
    _, body = split_turn_command(question)
    if not body or body.startswith("/"):
        return _USAGE
    return "\n".join(
        [
            _LIMITS[input_scope(question)],
            "自然表达可能漏检或误判。正式提问时去掉 /access，保留需要的前缀。",
            "/fresh 排除历史，正文仍可收窄范围。/only 仅用本条。",
            "正式提问仍可能调用云模型，/only 不等于离线。",
            "本次未发送问题、未查资料，不改变授权或下一轮设置。",
        ]
    )
