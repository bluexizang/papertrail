"""独立云端向量接口与数值约束。"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from langchain_openai import OpenAIEmbeddings
from numpy.typing import NDArray

from papertrail.config import Settings
from papertrail.embedding_usage import ObservedEmbeddingClient


class Embedder(Protocol):
    """定义论文库需要的最小 Embedding 接口。"""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """返回与输入文本一一对应的云端向量。"""
        ...

    def embed_query(self, text: str) -> list[float]:
        """返回一个查询的云端向量。"""
        ...


def create_embedder(settings: Settings) -> Embedder:
    """创建兼容 OpenAI 格式的独立云端向量客户端。

    Parameters
    ----------
    settings : Settings
        Embedding 专用地址、密钥、模型和向量维度。

    Returns
    -------
    Embedder
        通过 LangChain 调用云端的客户端。
    """
    if not settings.embedding_enabled:
        raise ValueError("尚未配置云端 Embedding 密钥和地址，请先使用 keyword 模式。")
    embedder = OpenAIEmbeddings(
        api_key=settings.embedding_api_key,
        base_url=settings.embedding_base_url,
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        model_kwargs={"encoding_format": "float"},
        chunk_size=10,
        check_embedding_ctx_length=False,
        max_retries=0 if settings.embedding_token_budget else 1,
        request_timeout=settings.request_timeout,
    )
    embedder.client = ObservedEmbeddingClient(
        embedder.client, settings.data_dir / "embedding_usage.jsonl",
        settings.embedding_token_budget,
    )
    return embedder


def normalized_vectors(
    vectors: list[list[float]], dimensions: int
) -> NDArray[np.float32]:
    r"""验证形状与数值，并批量执行 L2 归一化。

    使用 :math:`\hat{E}_i=E_i/\|E_i\|_2`，归一化后点积等于余弦相似度。

    Parameters
    ----------
    vectors : list[list[float]]
        形状为 (N, dimensions) 的向量批次。
    dimensions : int
        当前向量空间的固定维度。

    Returns
    -------
    numpy.ndarray
        形状相同的 float32 单位向量。
    """
    values = np.asarray(vectors, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != dimensions:
        raise ValueError(f"Embedding 形状应为 (N, {dimensions})。")
    if not np.isfinite(values).all():
        raise ValueError("Embedding 包含 NaN 或无穷值。")
    # 使用 float64 累积范数，避免合法的大 float32 分量在平方求和时溢出。
    norms = np.linalg.norm(values.astype(np.float64), axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError("Embedding 包含零向量。")
    result = (values / norms).astype(np.float32)
    assert result.shape == values.shape
    return result
