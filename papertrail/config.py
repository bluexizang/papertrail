"""管理本地路径、云端接口和有界运行参数。"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")


@dataclass(frozen=True)
class Settings:
    """保存一次运行使用的配置，密钥不参与对象文本表示。"""

    data_dir: Path = ROOT / "data"
    deepseek_api_key: str = field(default="", repr=False)
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-flash"
    embedding_api_key: str = field(default="", repr=False)
    embedding_base_url: str = ""
    embedding_model: str = "text-embedding-v4"
    embedding_dimensions: int = 1024
    max_retrieval_rounds: int = 2
    max_model_rounds: int = 3
    max_output_tokens: int = 1800
    request_timeout: float = 60.0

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
        settings = cls(
            data_dir=Path(
                os.getenv("PAPERTRAIL_DATA_DIR", str(ROOT / "data"))
            ).resolve(),
            deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", "").strip(),
            deepseek_base_url=os.getenv(
                "DEEPSEEK_BASE_URL", "https://api.deepseek.com"
            ),
            deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
            embedding_api_key=os.getenv("EMBEDDING_API_KEY", "").strip(),
            embedding_base_url=os.getenv("EMBEDDING_BASE_URL", "").strip(),
            embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-v4"),
            embedding_dimensions=int(os.getenv("EMBEDDING_DIMENSIONS", "1024")),
            max_retrieval_rounds=int(os.getenv("MAX_RETRIEVAL_ROUNDS", "2")),
            max_model_rounds=int(os.getenv("MAX_MODEL_ROUNDS", "3")),
            max_output_tokens=int(os.getenv("MAX_OUTPUT_TOKENS", "1800")),
            request_timeout=float(os.getenv("REQUEST_TIMEOUT", "60")),
        )
        if not 1 <= settings.max_retrieval_rounds <= 4:
            raise ValueError("MAX_RETRIEVAL_ROUNDS 必须为 1 到 4。")
        if not 1 <= settings.max_model_rounds <= 5:
            raise ValueError("MAX_MODEL_ROUNDS 必须为 1 到 5。")
        if not 64 <= settings.max_output_tokens <= 8192:
            raise ValueError("MAX_OUTPUT_TOKENS 必须为 64 到 8192。")
        if not 1 <= settings.embedding_dimensions <= 4096:
            raise ValueError("EMBEDDING_DIMENSIONS 超出支持范围。")
        if not 1 <= settings.request_timeout <= 180:
            raise ValueError("REQUEST_TIMEOUT 必须为 1 到 180 秒。")
        return settings
