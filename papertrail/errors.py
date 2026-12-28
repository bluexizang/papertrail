"""展开异步任务组错误，保留可操作信息并隐藏凭据。"""

from __future__ import annotations

import re


class ToolExecutionError(ValueError):
    """远端工具执行失败；区别于模型入参和本地Schema校验错误。"""


def error_summary(error: BaseException, secrets: tuple[str, ...] = ()) -> str:
    """汇总叶子错误，兼容 Python 3.10 的 ExceptionGroup 回移实现。"""
    nested = getattr(error, "exceptions", ())
    if nested:
        message = " | ".join(error_summary(child, secrets) for child in nested)
    else:
        message = f"{type(error).__name__}: {error}"
    for secret in secrets:
        if secret:
            message = message.replace(secret, "[已隐藏密钥]")
    return re.sub(r"sk-[A-Za-z0-9_.-]+", "[已隐藏密钥]", message)


def failure_feedback(error: BaseException, secrets: tuple[str, ...] = ()) -> str:
    """生成包含原因和下一步操作的失败提示，保留脱敏技术摘要。

    Parameters
    ----------
    error : BaseException
        模型、工具或输入检查抛出的异常。
    secrets : tuple[str, ...]
        当前配置中的凭据，仅用于脱敏。

    Returns
    -------
    str
        可同时用于终端和桌面任务记录的中文提示。
    """
    children = getattr(error, "exceptions", ())
    if children:
        return "\n".join(failure_feedback(child, secrets) for child in children)
    name = type(error).__name__
    status = getattr(error, "status_code", None)
    if isinstance(error, TimeoutError) or "Timeout" in name:
        reason = "模型或工具响应超时，本次执行未完成。"
    elif isinstance(error, ConnectionError) or "Connection" in name:
        reason = "模型或工具连接中断，本次执行未完成。"
    elif status in {401, 403}:
        return "服务鉴权失败，请检查对应 API 配置后重试。\n" + error_summary(
            error, secrets
        )
    elif status == 429:
        reason = "服务限流或额度不足，请检查服务账户并稍后重试。"
    else:
        reason = "本次执行未完成，请检查下方原因。"
    return (
        reason + "\n如已有会话检查点，可用 /resume 或桌面‘恢复 / 重试’继续；"
        "没有检查点时需重新提交问题。\n" + error_summary(error, secrets)
    )
