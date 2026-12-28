"""只读本地量化模型，给已经筛选过的手记打分，不访问网络或数据库。"""

from __future__ import annotations

import hashlib
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from itertools import islice
from pathlib import Path
from typing import Any

_DIRECTORY = Path(__file__).resolve().parents[1] / ".runtime/models/bge-small-zh-v1.5"
_FILES = {
    "model_quantized.onnx": (
        "15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc"
    ),
    "tokenizer.json": (
        "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26"
    ),
}
_MAX_ROWS = 256
_CACHE_SIZE = 512
_BUSY = threading.Lock()


def _verified(name: str) -> bytes:
    """在解析模型前校验实际加载的字节，拒绝缺失和替换。"""
    data = (_DIRECTORY / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != _FILES[name]:
        raise ValueError("本地语义模型校验失败。")
    return data


def _signature() -> tuple[tuple[int, int, int], ...]:
    """文件删除、替换或修改后失效，避免每次提问重复哈希整份模型。"""
    return tuple(
        (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        for name in _FILES
        for stat in [(_DIRECTORY / name).stat()]
    )


class _Encoder:
    """单个 CPU 会话与仅包含文档摘要、单位向量的进程内 LRU。"""

    def __init__(self) -> None:
        self.signature = _signature()
        tokenizer = _verified("tokenizer.json")
        model = _verified("model_quantized.onnx")
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.np = np
        self.tokenizer = Tokenizer.from_str(tokenizer.decode("utf-8"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.no_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            model, options, providers=["CPUExecutionProvider"]
        )
        self.cache: OrderedDict[bytes, Any] = OrderedDict()

    def _vector(self, text: str) -> Any:
        """单篇独立量化，避免查询或同批文档改变已缓存的内容向量。"""
        np = self.np
        encoded = self.tokenizer.encode(text)
        feeds = {
            key: np.asarray([values], dtype=np.int64)
            for key, values in (
                ("input_ids", encoded.ids),
                ("attention_mask", encoded.attention_mask),
                ("token_type_ids", encoded.type_ids),
            )
        }
        (hidden,) = self.session.run(["last_hidden_state"], feeds)
        if hidden.shape != (1, len(encoded.ids), 512):
            raise ValueError("语义向量形状异常。")
        cls = hidden[0, 0]
        norm = float(np.linalg.norm(cls))
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError("语义向量不可用。")
        return cls / norm

    def score(self, query: str, texts: Sequence[str], deadline: float) -> list[float]:
        """查询不入缓存，逐条检查剩余时间，最后向量化计算余弦。"""
        vectors = []
        for text in texts:
            if time.monotonic() >= deadline:
                raise TimeoutError
            key = hashlib.sha256(text.encode("utf-8")).digest()
            if key not in self.cache:
                self.cache[key] = self._vector(text)
                if len(self.cache) > _CACHE_SIZE:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(key)
            vectors.append(self.cache[key])
        if time.monotonic() >= deadline:
            raise TimeoutError
        scores = self.np.einsum("ij,j->i", self.np.stack(vectors), self._vector(query))
        return scores.clip(-1.0, 1.0).tolist()


_encoder: _Encoder | None = None


def semantic_scores(
    query: str, texts: Sequence[str], *, timeout_s: float = 0.8
) -> list[float] | None:
    r"""在调用者限定的候选中按原顺序计算本地语义相似度。

    Parameters
    ----------
    query : str
        提问正文。
    texts : Sequence[str]
        至多 256 条已授权候选，单篇最多编码 512 个词元。
    timeout_s : float
        包含首次加载的最大等待秒数。忙碌时不排队。

    Returns
    -------
    list[float] or None
        余弦 \(s_i = \hat h_i^\top \hat h_q,\ \hat h = h_{CLS}/\|h_{CLS}\|_2\)。
        模型、输入、依赖或时间预算不可用时返回 None，由调用者降级。
    """
    if not texts:
        return []
    if (
        not math.isfinite(timeout_s)
        or timeout_s <= 0
        or timeout_s >= threading.TIMEOUT_MAX
        or len(texts) > _MAX_ROWS
        or not query.strip()
        or not _BUSY.acquire(blocking=False)
    ):
        return None
    deadline = time.monotonic() + timeout_s
    result: list[list[float]] = []

    def run() -> None:
        """同一时刻仅执行一份任务，超时后最多等待当前原生调用退出。"""
        global _encoder
        try:
            if _encoder is None or _encoder.signature != _signature():
                _encoder = _Encoder()
            scores = _encoder.score(query, texts, deadline)
            if time.monotonic() <= deadline:
                result.append(scores)
        except Exception:
            # 可选运行库缺失、模型损坏、推理异常均不能中断终端提问。
            return
        finally:
            _BUSY.release()

    try:
        worker = threading.Thread(target=run, daemon=True, name="papertrail-semantic")
        worker.start()
    except (OSError, RuntimeError):
        _BUSY.release()
        return None
    worker.join(max(0.0, deadline - time.monotonic()))
    return result[0] if result else None


def rank_semantic(
    rows: Iterable[Mapping[str, Any]], query: str, *, timeout_s: float = 0.8
) -> list[tuple[float, dict[str, Any]]] | None:
    """按余弦降序返回原记录副本，同分保留原顺序。

    Returns
    -------
    list or None
        不负责授权、意图判断或截断候选，无法排序时返回 None。
    """
    candidates = [dict(row) for row in islice(rows, _MAX_ROWS + 1)]
    scores = semantic_scores(
        query, [row["text"] for row in candidates], timeout_s=timeout_s
    )
    if scores is None:
        return None
    return sorted(zip(scores, candidates, strict=True), key=lambda pair: -pair[0])
