"""展开异步任务组错误，保留可操作信息并隐藏凭据。"""

from __future__ import annotations

import re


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
