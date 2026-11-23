"""本地请求长度估算；服务返回的 usage 才是实际用量。"""

from __future__ import annotations

import hashlib
import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from papertrail.config import ROOT


@lru_cache(maxsize=1)
def local_encoding() -> Any:
    """仅使用已下载的分词缓存，正常推理期间不发起下载。"""
    cache = Path(
        os.environ.setdefault(
            "TIKTOKEN_CACHE_DIR", str(ROOT / ".runtime/tokenizer-cache")
        )
    )
    url = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
    if not (cache / hashlib.sha1(url.encode()).hexdigest()).is_file():
        return None
    import tiktoken

    return tiktoken.get_encoding("cl100k_base")


def estimate_tokens(value: Any) -> int:
    """估算序列化内容并加余量，不把本地编码器冒充 DeepSeek 分词器。

    Notes
    -----
    有缓存时使用 ``ceil(1.25 * n + 256)``；无缓存时采用 UTF-8 字节数。
    估算包含工具 Schema 和推理字段，仍可能与实际服务计数存在差异。
    """
    text = (
        value
        if isinstance(value, str)
        else json.dumps(value, ensure_ascii=False, default=str)
    )
    encoding = local_encoding()
    if encoding is None:
        return len(text.encode("utf-8")) + 256
    return math.ceil(len(encoding.encode(text, disallowed_special=())) * 1.25) + 256


def estimator_name() -> str:
    """返回可向用户展示的估算方法。"""
    return (
        "cl100k_base + 25%（近似）" if local_encoding() else "UTF-8 字节数（保守回退）"
    )
