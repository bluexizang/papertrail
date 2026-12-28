"""管理本地路径、云端接口和有界运行参数。"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
FLASH_MODEL = "deepseek-flash"
FLASH_PRICE_UPPER_PER_MILLION = 1.2


def require_flash_model(model: str) -> str:
    """限制当前运行和评测只使用官方 DeepSeek Flash 模型。"""
    if model != FLASH_MODEL:
        raise ValueError(
            f"当前项目只允许 {FLASH_MODEL}；收到 {model!r}。"
            "请将 DEEPSEEK_MODEL 和裁判模型设置为 deepseek-flash。"
        )
    return model


@dataclass(frozen=True)
class Settings:
    """保存一次运行使用的配置，密钥不参与对象文本表示。"""

    data_dir: Path = ROOT / "data"
    deepseek_api_key: str = field(default="", repr=False)
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = FLASH_MODEL
    deepseek_thinking: bool = True
    embedding_api_key: str = field(default="", repr=False)
    tavily_api_key: str = field(default="", repr=False)
    embedding_base_url: str = ""
    embedding_model: str = "text-embedding-v4"
    embedding_dimensions: int = 1024
    embedding_token_budget: int = 0
    max_retrieval_rounds: int = 60
    max_model_rounds: int = 60
    max_output_tokens: int = 32768
    max_evidence_passages: int = 64
    max_tool_calls: int = 200
    max_parallel_reads: int = 4
    max_context_characters: int = 5000000
    max_context_tokens: int = 262144
    model_context_tokens: int = 1000000
    turn_token_budget: int = 2000000
    session_token_budget: int = 10000000
    request_timeout: float = 120.0

    @property
    def embedding_enabled(self) -> bool:
        """返回独立向量接口配置是否完整。"""
        return bool(self.embedding_api_key and self.embedding_base_url)

    @property
    def embedding_profile(self) -> str:
        """返回不含密钥的向量空间标识。"""
        identity = (
            f"{self.embedding_base_url.rstrip('/')}|"
            f"{self.embedding_model}|{self.embedding_dimensions}|v1"
        )
        return hashlib.sha256(identity.encode()).hexdigest()[:24]

    @classmethod
    def from_env(cls) -> Settings:
        """读取项目 .env 和环境变量，不读取其他项目配置。

        Returns
        -------
        Settings
            经范围校验的运行配置。
        """
        load_dotenv(ROOT / ".env", override=False)
        thinking = os.getenv("DEEPSEEK_THINKING", "true").strip().lower()
        if thinking not in {"true", "false"}:
            raise ValueError("DEEPSEEK_THINKING 必须为 true 或 false。")
        settings = cls(
            data_dir=Path(
                os.getenv("PAPERTRAIL_DATA_DIR", str(ROOT / "data"))
            ).resolve(),
            deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", "").strip(),
            deepseek_base_url=os.getenv(
                "DEEPSEEK_BASE_URL", "https://api.deepseek.com"
            ),
            deepseek_model=require_flash_model(
                os.getenv("DEEPSEEK_MODEL", FLASH_MODEL).strip()
            ),
            deepseek_thinking=thinking == "true",
            embedding_api_key=os.getenv("EMBEDDING_API_KEY", "").strip(),
            tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
            embedding_base_url=os.getenv("EMBEDDING_BASE_URL", "").strip(),
            embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-v4"),
            embedding_dimensions=int(os.getenv("EMBEDDING_DIMENSIONS", "1024")),
            embedding_token_budget=int(os.getenv("EMBEDDING_TOKEN_BUDGET", "0")),
            max_retrieval_rounds=int(os.getenv("MAX_RETRIEVAL_ROUNDS", "60")),
            max_model_rounds=int(os.getenv("MAX_MODEL_ROUNDS", "60")),
            max_output_tokens=int(os.getenv("MAX_OUTPUT_TOKENS", "32768")),
            max_evidence_passages=int(os.getenv("MAX_EVIDENCE_PASSAGES", "64")),
            max_tool_calls=int(os.getenv("MAX_TOOL_CALLS", "200")),
            max_parallel_reads=int(os.getenv("MAX_PARALLEL_READS", "4")),
            max_context_characters=int(os.getenv("MAX_CONTEXT_CHARACTERS", "5000000")),
            max_context_tokens=int(os.getenv("MAX_CONTEXT_TOKENS", "262144")),
            model_context_tokens=int(os.getenv("MODEL_CONTEXT_TOKENS", "1000000")),
            turn_token_budget=int(os.getenv("TURN_TOKEN_BUDGET", "2000000")),
            session_token_budget=int(os.getenv("SESSION_TOKEN_BUDGET", "10000000")),
            request_timeout=float(os.getenv("REQUEST_TIMEOUT", "120")),
        )
        if not 1 <= settings.max_retrieval_rounds <= 1000:
            raise ValueError("MAX_RETRIEVAL_ROUNDS 必须为 1 到 1000。")
        if not 1 <= settings.max_model_rounds <= 500:
            raise ValueError("MAX_MODEL_ROUNDS 必须为 1 到 500。")
        if not 1 <= settings.max_evidence_passages <= 128:
            raise ValueError("MAX_EVIDENCE_PASSAGES 必须为 1 到 128。")
        if not 1 <= settings.max_parallel_reads <= 8:
            raise ValueError("MAX_PARALLEL_READS 必须为 1–8。")
        if not 1 <= settings.max_tool_calls <= 5000:
            raise ValueError("MAX_TOOL_CALLS 必须为 1–5000。")
        if not 20000 <= settings.max_context_characters <= 5000000:
            raise ValueError("MAX_CONTEXT_CHARACTERS 必须为 20000–5000000。")
        if not 64 <= settings.max_output_tokens <= 393216:
            raise ValueError("MAX_OUTPUT_TOKENS 必须为 64 到 393216。")
        if not 4096 <= settings.max_context_tokens <= settings.model_context_tokens:
            raise ValueError("MAX_CONTEXT_TOKENS 必须至少为 4096 且不超过模型窗口。")
        if min(settings.turn_token_budget, settings.session_token_budget) < 1:
            raise ValueError("Token 预算必须为正整数。")
        if not 1 <= settings.embedding_dimensions <= 4096:
            raise ValueError("EMBEDDING_DIMENSIONS 超出支持范围。")
        if settings.embedding_token_budget < 0:
            raise ValueError("EMBEDDING_TOKEN_BUDGET 不得为负，0表示不设置累计上限。")
        if not 1 <= settings.request_timeout <= 180:
            raise ValueError("REQUEST_TIMEOUT 必须为 1 到 180 秒。")
        return settings
