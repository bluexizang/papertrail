"""为补充评测并行填充生产Embedding缓存；检索仍使用原项目接口。"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import site
import sys
import threading
import time
import uuid
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
site.addsitedir(str(ROOT / ".runtime/site-packages"))
sys.path[:0] = [str(ROOT / ".runtime/site-packages"), str(ROOT)]

from papertrail.config import Settings
from papertrail.embeddings import create_embedder
from papertrail.library import PaperLibrary

LOCK = threading.RLock()
STOP = threading.Event()


class ParallelObservedClient:
    """并发预留保持账本共享；网络请求之间不持有账本锁。"""

    def __init__(self, original: Any) -> None:
        self.original = original

    def create(self, **kwargs: Any) -> Any:
        """在同一文件中原子记录在途额度与真实服务用量。"""
        with LOCK:
            if STOP.is_set():
                raise RuntimeError("并行索引已停止。")
            source = self.original
            events = []
            if source.path.exists():
                events = [json.loads(line) for line in source.path.read_bytes().split(b"\n") if line]
            latest = {e["id"]: e for e in events if not e.get("control_event")}
            if any(e["status"] == "unknown" for e in latest.values()):
                STOP.set()
                raise RuntimeError("已有未知用量，停止新增请求。")
            inputs = kwargs.get("input", [])
            texts = inputs if isinstance(inputs, list) else [inputs]
            reserve = sum(len(str(t).encode("utf-8")) for t in texts) + 256
            spent = sum(e["usage"]["total_tokens"] if e["status"] == "reported"
                        else e["reserved_tokens"] for e in latest.values())
            if spent + reserve > source.budget:
                STOP.set()
                raise RuntimeError("Embedding预算不足。")
            row = {"id": uuid.uuid4().hex, "status": "pending", "reserved_tokens": reserve,
                   "started_unix": time.time(), "model": kwargs.get("model"),
                   "input_sha256": [hashlib.sha256(str(t).encode()).hexdigest() for t in texts],
                   "actual_billed_cost": None, "parallel_index": True}
            source.write(row)
        try:
            response = source.inner.create(**kwargs)
            usage = response.usage if hasattr(response, "usage") else response.get("usage")
            usage = usage.model_dump() if hasattr(usage, "model_dump") else usage
            if usage and isinstance(usage.get("total_tokens"), int):
                row.update(status="reported", usage=usage)
            else:
                row["status"] = "unknown"
                STOP.set()
            return response
        except Exception:
            row["status"] = "unknown"
            STOP.set()
            raise
        finally:
            row["duration_seconds"] = time.time() - row["started_unix"]
            with LOCK:
                source.write(row)


def main() -> None:
    """4路调用同一生产服务，写入生产格式的本地向量缓存。"""
    out = ROOT / "outputs/evaluations/rag-selection/supplement-20261205/litsearch"
    settings = replace(Settings.from_env(), data_dir=out / "runtime-data", request_timeout=180,
                       embedding_token_budget=12000000)
    embedder = create_embedder(settings)
    embedder.client = ParallelObservedClient(embedder.client)
    library = PaperLibrary(settings, embedder=embedder)
    with closing(library._connect()) as connection:
        cached = {r[0] for r in connection.execute("SELECT text_hash FROM embedding_cache WHERE profile=?",
                                                     (settings.embedding_profile,))}
        rows = [r[0] for r in connection.execute("SELECT text FROM passages")]
    missing = list({hashlib.sha256(t.encode()).hexdigest(): t for t in rows
                    if hashlib.sha256(t.encode()).hexdigest() not in cached}.values())
    batches = [missing[i:i + 10] for i in range(0, len(missing), 10)]
    print(f"parallel embedding: {len(missing)} missing chunks in {len(batches)} batches", flush=True)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(library._ensure_embeddings, batch) for batch in batches]
            for number, future in enumerate(concurrent.futures.as_completed(futures), 1):
                try:
                    future.result()
                except Exception:
                    STOP.set()
                    for pending in futures:
                        pending.cancel()
                    raise
                if number % 50 == 0:
                    print(f"parallel embedding {number}/{len(batches)} batches", flush=True)
    finally:
        library.close()
    print("parallel embedding complete", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    main()
