"""外部网页搜索与可复读的正文快照，通过官方 HTTPS API 访问。"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import re
import sqlite3
import time
from contextlib import closing
from itertools import islice
from typing import Any
from urllib.parse import urlsplit

import httpx

from papertrail.config import Settings


def public_url(url: str) -> str:
    """校验公网 HTTPS 地址，拒绝本地地址、凭据和非标准端口。"""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if (
        parts.scheme != "https"
        or not host
        or parts.username
        or parts.password
        or parts.port not in (None, 443)
    ):
        raise ValueError("仅支持不含凭据的公网 HTTPS 地址。")
    if (
        host.lower() == "localhost"
        or host.endswith((".localhost", ".local"))
        or "." not in host
    ):
        raise ValueError("不支持本地地址。")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        if not address.is_global:
            raise ValueError("不支持私有网络地址。")
    return url


class WebSearch:
    """统一搜索、正文快照、分页与查找，不新增 SDK 依赖。

    Parameters
    ----------
    settings : Settings
        数据目录及独立的 Tavily API Key。
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.database = settings.data_dir / "web_sources.sqlite3"
        with closing(self.connect()) as connection, connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS snapshots "
                "(id TEXT PRIMARY KEY, url TEXT, title TEXT, text TEXT, fetched REAL)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS cache "
                "(id TEXT PRIMARY KEY, payload TEXT, fetched REAL)"
            )

    def connect(self) -> sqlite3.Connection:
        """创建短生命周期缓存连接。"""
        connection = sqlite3.connect(self.database, timeout=15)
        connection.row_factory = sqlite3.Row
        return connection

    async def request(self, endpoint: str, body: dict[str, Any]) -> dict[str, Any]:
        """调用固定官方端点，限时、限制响应大小，不返回凭据。"""
        if not self.settings.tavily_api_key:
            raise ValueError("网页搜索未配置：请在 .env 添加 TAVILY_API_KEY。")
        try:
            async with httpx.AsyncClient(timeout=40, follow_redirects=False) as client:
                async with client.stream(
                    "POST",
                    "https://api.tavily.com/" + endpoint,
                    headers={"Authorization": "Bearer " + self.settings.tavily_api_key},
                    json=body,
                ) as response:
                    if response.status_code != 200:
                        raise ValueError(
                            f"网页服务请求失败：HTTP {response.status_code}。"
                            "请检查配额与配置。"
                        )
                    content = bytearray()
                    async for piece in response.aiter_bytes():
                        content.extend(piece)
                        if len(content) > 8_000_000:
                            raise ValueError("网页服务响应超过 8 MB。")
            value = json.loads(content)
            if not isinstance(value, dict):
                raise ValueError("网页服务未返回结构化对象。")
            return value
        except httpx.HTTPError as error:
            raise ValueError(f"网页服务连接失败：{type(error).__name__}") from error

    async def search(
        self, query: str, limit: int = 5, domains: list[str] | None = None
    ) -> dict[str, Any]:
        """搜索候选来源，摘要标注为 snippet，不能冒充正文。"""
        if not 1 <= len(query.strip()) <= 500 or not 1 <= limit <= 10:
            raise ValueError("检索词长度需为 1–500，结果数需为 1–10。")
        if domains and (
            len(domains) > 10
            or any(
                not re.fullmatch(r"[A-Za-z0-9.-]+\.[A-Za-z]{2,}", domain)
                for domain in domains
            )
        ):
            raise ValueError("站点过滤只接受最多 10 个域名。")
        body = {
            "query": query,
            "max_results": limit,
            "include_domains": domains or [],
            "include_answer": False,
            "include_raw_content": False,
            "search_depth": "basic",
            "include_usage": True,
        }
        cache_id = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        with closing(self.connect()) as connection:
            cached = connection.execute(
                "SELECT * FROM cache WHERE id=?", (cache_id,)
            ).fetchone()
        if cached and time.time() - cached["fetched"] < 3600:
            return {**json.loads(cached["payload"]), "cached": True}
        raw = await self.request("search", body)
        results = []
        for rank, item in enumerate(raw.get("results", [])[:limit], 1):
            try:
                url = public_url(item["url"])
            except (ValueError, KeyError):
                continue
            text = str(item.get("content", ""))[:4000]
            digest = hashlib.sha256((url + text).encode()).hexdigest()
            results.append(
                {
                    "chunk_id": "web:" + digest + ":snippet",
                    "paper_id": "web:" + hashlib.sha256(url.encode()).hexdigest(),
                    "title": item.get("title") or url,
                    "text": text,
                    "page": None,
                    "source_url": url,
                    "evidence_level": "snippet",
                    "location": "网页搜索摘要",
                    "rank": rank,
                    "score": item.get("score"),
                }
            )
        output = {
            "matches": results,
            "provider": "tavily",
            "query": query,
            "cached": False,
            "fetched_at": time.time(),
            "request_id": raw.get("request_id"),
            "usage": raw.get("usage"),
        }
        with closing(self.connect()) as connection, connection:
            connection.execute(
                "INSERT OR REPLACE INTO cache VALUES (?, ?, ?)",
                (cache_id, json.dumps(output, ensure_ascii=False), time.time()),
            )
        return output

    async def open(
        self,
        url: str,
        start: int = 0,
        length: int = 6000,
        snapshot_id: str | None = None,
    ) -> dict[str, Any]:
        """读取正文窗口；快照 ID 可固定内容版本并继续分页。

        Returns
        -------
        dict
            带稳定片段 ID、来源和可引用原文的 passage，以及后续位置。
        """
        url = public_url(url)
        if start < 0 or not 100 <= length <= 12000:
            raise ValueError("正文起点不得小于 0，窗口大小为 100–12000 字符。")
        with closing(self.connect()) as connection:
            if snapshot_id:
                row = connection.execute(
                    "SELECT * FROM snapshots WHERE id=? AND url=?", (snapshot_id, url)
                ).fetchone()
                if row is None:
                    raise ValueError("未找到匹配的正文快照。")
            else:
                row = connection.execute(
                    "SELECT * FROM snapshots WHERE url=? ORDER BY fetched DESC LIMIT 1",
                    (url,),
                ).fetchone()
                if row and time.time() - row["fetched"] >= 3600:
                    row = None
        cached = row is not None
        if row is None:
            raw = await self.request(
                "extract",
                {
                    "urls": [url],
                    "format": "markdown",
                    "extract_depth": "basic",
                    "include_usage": True,
                },
            )
            results = raw.get("results", [])
            if not results or not results[0].get("raw_content"):
                raise ValueError("未取得网页正文；来源可能不可访问。")
            text = str(results[0]["raw_content"])
            identifier = hashlib.sha256((url + "\0" + text).encode()).hexdigest()
            row = {
                "id": identifier,
                "url": url,
                "title": results[0].get("title") or url,
                "text": text,
                "fetched": time.time(),
            }
            with closing(self.connect()) as connection, connection:
                connection.execute(
                    "INSERT OR IGNORE INTO snapshots VALUES (?, ?, ?, ?, ?)",
                    tuple(row.values()),
                )
        text = row["text"]
        if start >= len(text):
            raise ValueError("正文起点超过内容长度。")
        end = min(len(text), start + length)
        return {
            "passage": {
                "chunk_id": f"web:{row['id']}:{start}-{end}",
                "paper_id": "web:" + hashlib.sha256(url.encode()).hexdigest(),
                "title": row["title"],
                "text": text[start:end],
                "page": None,
                "source_url": url,
                "evidence_level": "webpage",
                "location": f"网页正文字符 {start}–{end}",
            },
            "snapshot_id": row["id"],
            "fetched_at": row["fetched"],
            "cached": cached,
            "total_characters": len(text),
            "next_start": end if end < len(text) else None,
        }

    def find(self, snapshot_id: str, query: str) -> dict[str, Any]:
        """在已读取快照中查找字面关键词，返回位置以便打开上下文。"""
        if not 1 <= len(query.strip()) <= 200:
            raise ValueError("查找词长度需为 1–200。")
        with closing(self.connect()) as connection:
            row = connection.execute(
                "SELECT * FROM snapshots WHERE id=?", (snapshot_id,)
            ).fetchone()
        if row is None:
            raise ValueError("请先读取网页以取得快照。")
        hits = [
            match.start()
            for match in islice(
                re.finditer(re.escape(query), row["text"], re.IGNORECASE), 20
            )
        ]
        return {
            "url": row["url"],
            "snapshot_id": snapshot_id,
            "positions": hits,
            "contexts": [
                row["text"][max(0, pos - 150) : pos + len(query) + 300] for pos in hits
            ],
        }
