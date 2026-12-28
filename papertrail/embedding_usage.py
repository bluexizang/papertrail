"""记录真实Embedding请求用量，供主进程和MCP子进程共同核算。"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any


class ObservedEmbeddingClient:
    """保留原LangChain/OpenAI客户端，仅增加用量观测和可选额度边界。"""

    def __init__(self, inner: Any, path: Path, budget: int = 0) -> None:
        self.inner, self.path, self.budget = inner, path, budget

    def create(self, **kwargs: Any) -> Any:
        """调用原请求并记录真实usage；不记录文本、认证信息或服务错误原文。"""
        events = []
        if self.path.exists():
            events = [json.loads(line) for line in self.path.read_bytes().split(b"\n") if line]
        latest = {event["id"]: event for event in events if not event.get("control_event")}
        inputs = kwargs.get("input", [])
        texts = inputs if isinstance(inputs, list) else [inputs]
        reserve = sum(len(str(text).encode("utf-8")) for text in texts) + 256
        if self.budget:
            if any(event["status"] != "reported" for event in latest.values()):
                raise RuntimeError("存在Embedding用量未知请求，停止新增收费。")
            spent = sum(event["usage"]["total_tokens"] for event in latest.values())
            if spent + reserve > self.budget:
                raise RuntimeError("Embedding累计Token预算不足。")
        row = {"id": uuid.uuid4().hex, "status": "unknown", "reserved_tokens": reserve,
               "started_unix": time.time(), "model": kwargs.get("model"),
               "input_sha256": [hashlib.sha256(str(t).encode()).hexdigest() for t in texts],
               "actual_billed_cost": None}
        self.write(row)
        try:
            response = self.inner.create(**kwargs)
            usage = response.usage if hasattr(response, "usage") else response.get("usage")
            usage = usage.model_dump() if hasattr(usage, "model_dump") else usage
            if usage and isinstance(usage.get("total_tokens"), int):
                row.update(status="reported", usage=usage)
            return response
        finally:
            row["duration_seconds"] = time.time() - row["started_unix"]
            self.write(row)

    def write(self, row: dict[str, Any]) -> None:
        """保存请求开始与结算事件，异常退出时预留仍可观察。"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
