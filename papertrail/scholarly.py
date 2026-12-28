"""在线论文元数据检索、缓存与 arXiv 公开 PDF 下载。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import sqlite3
import time
import xml.etree.ElementTree as ET
from contextlib import asynccontextmanager, closing
from html import unescape
from pathlib import Path
from typing import Any, AsyncIterator
from urllib.parse import quote

import httpx

from papertrail.config import Settings
from papertrail.storage import open_sqlite

ARXIV_ID = re.compile(r"(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?$")
ATOM = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}


def plain_text(value: str) -> str:
    """将元数据中的 HTML/XML 标记转换为普通文本。"""
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", value))).strip()


def parse_arxiv(content: str) -> list[dict[str, Any]]:
    """解析官方 Atom 响应，保留摘要与实际版本标识。"""
    if "<!DOCTYPE" in content.upper() or len(content) > 4_000_000:
        raise ValueError("arXiv 响应大小或 XML 格式不受支持。")
    root = ET.fromstring(content)
    papers = []
    for entry in root.findall("a:entry", ATOM):
        identifier = entry.findtext("a:id", "", ATOM).split("/abs/")[-1]
        if not ARXIV_ID.fullmatch(identifier):
            continue
        papers.append(
            {
                "source_id": "arxiv:" + identifier,
                "arxiv_id": identifier,
                "title": plain_text(entry.findtext("a:title", "", ATOM)),
                "abstract": plain_text(entry.findtext("a:summary", "", ATOM)),
                "authors": [
                    author.findtext("a:name", "", ATOM)
                    for author in entry.findall("a:author", ATOM)
                ],
                "published": entry.findtext("a:published", "", ATOM)[:10],
                "doi": entry.findtext("x:doi", "", ATOM),
                "source_url": "https://arxiv.org/abs/" + identifier,
                "pdf_url": "https://arxiv.org/pdf/" + identifier,
                "provider": "arxiv",
                "evidence_level": "abstract",
            }
        )
    return papers


def parse_crossref(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """规范化 Crossref 元数据，缺少摘要时不伪装为全文。"""
    papers = []
    for item in items:
        if item.get("type") == "component":
            continue
        doi = str(item.get("DOI", ""))
        if not doi.startswith("10."):
            continue
        abstract = plain_text(item.get("abstract", ""))
        authors = [
            " ".join(filter(None, [author.get("given"), author.get("family")]))
            for author in item.get("author", [])
        ]
        dates = item.get("published", item.get("issued", {})).get("date-parts", [[]])[0]
        papers.append(
            {
                "source_id": "doi:" + doi,
                "doi": doi,
                "arxiv_id": "",
                "title": plain_text(" ".join(item.get("title", []))),
                "abstract": abstract,
                "authors": authors,
                "published": "-".join(map(str, dates)),
                "source_url": "https://doi.org/" + quote(doi, safe="/"),
                "pdf_url": "",
                "provider": "crossref",
                "evidence_level": "abstract" if abstract else "metadata",
            }
        )
    return papers


class ScholarlySearch:
    """管理在线来源缓存与速率，不需要额外检索 API 密钥。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.database = settings.data_dir / "scholarly.sqlite3"
        shared_rate = os.getenv("PAPERTRAIL_SCHOLARLY_RATE_DIR", "")
        self.rate_directory = Path(shared_rate).resolve() if shared_rate else None
        self.rate_database = self.database
        if self.rate_directory:
            self.rate_directory.mkdir(parents=True, exist_ok=True)
            self.rate_database = self.rate_directory / "clock.sqlite3"
            with closing(
                open_sqlite(self.rate_database, row_factory=False)
            ) as connection:
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS request_clock "
                    "(provider TEXT PRIMARY KEY, last_request REAL NOT NULL)"
                )
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS request_slots "
                    "(id INTEGER PRIMARY KEY, provider TEXT NOT NULL, "
                    "pid INTEGER NOT NULL, started REAL NOT NULL, finished REAL)"
                )
                connection.commit()
        self.request_lock = asyncio.Lock()
        with closing(open_sqlite(self.database, row_factory=False)) as connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS cache (
                    cache_key TEXT PRIMARY KEY, created REAL NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS request_clock (
                    provider TEXT PRIMARY KEY, last_request REAL NOT NULL
                );
            """)
            connection.commit()

    async def _get(
        self, provider: str, url: str, params: dict[str, Any]
    ) -> dict[str, Any]:
        key = hashlib.sha256(
            json.dumps([url, params], sort_keys=True).encode()
        ).hexdigest()
        with closing(open_sqlite(self.database, row_factory=False)) as connection:
            cached = connection.execute(
                "SELECT created, payload FROM cache WHERE cache_key=?", (key,)
            ).fetchone()
        if cached and time.time() - cached[0] < 86400:
            return {"payload": cached[1], "cached": True}
        async with (
            self.request_lock,
            self._provider_slot(provider, 3.1 if provider == "arxiv" else 1.1),
        ):
            async with httpx.AsyncClient(timeout=25, follow_redirects=True) as client:
                response = await client.get(
                    url,
                    params=params,
                    headers={"User-Agent": "PaperTrail/0.7 (local research assistant)"},
                )
                response.raise_for_status()
            if len(response.content) > 4_000_000:
                raise ValueError("在线元数据响应过大。")
            with (
                closing(open_sqlite(self.database, row_factory=False)) as connection,
                connection,
            ):
                connection.execute(
                    "INSERT OR REPLACE INTO cache VALUES (?, ?, ?)",
                    (key, time.time(), response.text),
                )
            return {"payload": response.text, "cached": False}

    async def _reserve_request_slot(self, provider: str, interval: float) -> None:
        """为同一来源预留串行请求时隙，避免并发任务越过速率间隔。"""
        with closing(open_sqlite(self.rate_database, row_factory=False)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT last_request FROM request_clock WHERE provider=?",
                (provider,),
            ).fetchone()
            now = time.time()
            start_at = max(now, float(row[0]) + interval) if row else now
            connection.execute(
                "INSERT OR REPLACE INTO request_clock VALUES (?, ?)",
                (provider, start_at),
            )
            connection.commit()
        delay = start_at - time.time()
        if delay > 0:
            await asyncio.sleep(delay)

    @asynccontextmanager
    async def _provider_slot(
        self, provider: str, interval: float
    ) -> AsyncIterator[None]:
        """共享时隙并串行化同来源连接；缓存和论文仍按研究会话隔离。"""
        if self.rate_directory is None:
            await self._reserve_request_slot(provider, interval)
            yield
            return
        if provider not in {"arxiv", "crossref"}:
            raise ValueError("未知文献来源。")
        guard = sqlite3.connect(
            self.rate_directory / (provider + ".guard.sqlite3"), timeout=0
        )
        slot = None
        try:
            while True:
                try:
                    guard.execute("BEGIN IMMEDIATE")
                    break
                except sqlite3.OperationalError as error:
                    if "locked" not in str(error).lower():
                        raise
                    await asyncio.sleep(0.1)
            await self._reserve_request_slot(provider, interval)
            with closing(
                open_sqlite(self.rate_database, row_factory=False)
            ) as connection:
                slot = connection.execute(
                    "INSERT INTO request_slots(provider,pid,started) VALUES(?,?,?)",
                    (provider, os.getpid(), time.time()),
                ).lastrowid
                connection.commit()
            yield
        finally:
            try:
                if slot is not None:
                    with closing(
                        open_sqlite(self.rate_database, row_factory=False)
                    ) as connection:
                        connection.execute(
                            "UPDATE request_slots SET finished=? WHERE id=?",
                            (time.time(), slot),
                        )
                        connection.commit()
            finally:
                guard.rollback()
                guard.close()

    async def search(
        self, query: str, limit: int = 5, provider: str = "arxiv"
    ) -> dict[str, Any]:
        """按关键词检索 arXiv 或 Crossref，返回有明确证据级别的记录。

        Parameters
        ----------
        query : str
            文献检索词，arXiv 推荐英文关键词。
        limit : int
            返回条数，范围为 1 到 8。
        provider : str
            arxiv、crossref 或 both。

        Returns
        -------
        dict
            论文元数据、缓存标识和来源故障说明。
        """
        if not 1 <= len(query.strip()) <= 500 or not 1 <= limit <= 8:
            raise ValueError("检索词须为1–500字符，limit须为1–8。")
        if provider not in {"arxiv", "crossref", "both"}:
            raise ValueError("不支持的文献来源。")
        papers, notices, groups = [], [], []
        cached = True
        for source in ["arxiv", "crossref"] if provider == "both" else [provider]:
            try:
                if source == "arxiv":
                    terms = re.findall(r"[A-Za-z0-9-]+", query)
                    stop = {
                        "the",
                        "and",
                        "for",
                        "of",
                        "what",
                        "how",
                        "does",
                        "in",
                        "is",
                        "with",
                    }
                    terms = [term for term in terms if term.lower() not in stop][:10]
                    expression = (
                        " AND ".join('all:"' + term + '"' for term in terms)
                        if terms
                        else 'all:"' + query.replace('"', "") + '"'
                    )
                    result = await self._get(
                        source,
                        "https://export.arxiv.org/api/query",
                        {
                            "search_query": expression,
                            "max_results": limit,
                            "sortBy": "relevance",
                            "sortOrder": "descending",
                        },
                    )
                    found = parse_arxiv(result["payload"])
                else:
                    result = await self._get(
                        source,
                        "https://api.crossref.org/works",
                        {
                            "query.bibliographic": query,
                            "rows": min(limit * 3, 24),
                        },
                    )
                    found = parse_crossref(
                        json.loads(result["payload"])["message"]["items"]
                    )
                papers.extend(found)
                groups.append(found)
                cached = cached and result["cached"]
            except (httpx.HTTPError, ValueError, ET.ParseError) as error:
                notices.append(f"{source} 暂不可用：{type(error).__name__}")
        if not papers and notices:
            raise ValueError("；".join(notices) + "。可稍后重试或切换来源。")
        if provider == "both" and len(groups) > 1:
            papers = [
                group[index]
                for index in range(max(map(len, groups)))
                for group in groups
                if index < len(group)
            ]
        unique = {paper["source_id"]: paper for paper in papers}
        return {
            "papers": list(unique.values())[:limit],
            "notices": notices,
            "cached": cached,
        }

    async def metadata(self, identifier: str) -> dict[str, Any]:
        """按 arXiv ID 或 DOI 查询元数据，禁止传入任意下载地址。"""
        identifier = identifier.strip().removeprefix("arxiv:").removeprefix("doi:")
        # 从检索结果导入时复用已取得的元数据，不重复请求同一 arXiv 记录。
        with closing(open_sqlite(self.database, row_factory=False)) as connection:
            cached_rows = connection.execute(
                "SELECT payload FROM cache WHERE created>? "
                "ORDER BY created DESC LIMIT 200",
                (time.time() - 86400,),
            ).fetchall()
        for (content,) in cached_rows:
            try:
                if content.lstrip().startswith("<"):
                    cached_papers = parse_arxiv(content)
                else:
                    message = json.loads(content).get("message", {})
                    cached_papers = parse_crossref(message.get("items", [message]))
                for paper in cached_papers:
                    if identifier in {paper.get("arxiv_id"), paper.get("doi")}:
                        return {"paper": paper, "cached": True}
            except (ValueError, KeyError, ET.ParseError):
                continue
        if ARXIV_ID.fullmatch(identifier):
            result = await self._get(
                "arxiv", "https://export.arxiv.org/api/query", {"id_list": identifier}
            )
            papers = parse_arxiv(result["payload"])
        elif re.fullmatch(r"10\.\d{4,9}/[^\s]{1,220}", identifier):
            result = await self._get(
                "crossref",
                "https://api.crossref.org/works/" + quote(identifier, safe=""),
                {},
            )
            papers = parse_crossref([json.loads(result["payload"])["message"]])
        else:
            raise ValueError("请输入有效的 arXiv ID 或 DOI。")
        if not papers:
            raise ValueError("未找到该文献。")
        return {"paper": papers[0], "cached": result["cached"]}

    async def download(self, arxiv_id: str) -> tuple[Path, str]:
        """下载 arXiv 公开 PDF 到固定目录，供用户显式导入。"""
        if not ARXIV_ID.fullmatch(arxiv_id):
            raise ValueError("仅支持通过有效 arXiv ID 导入公开 PDF。")
        paper = (await self.metadata(arxiv_id))["paper"]
        download_root = (self.settings.data_dir / "downloads").resolve()
        download_root.mkdir(parents=True, exist_ok=True)
        destination = (download_root / (arxiv_id.replace("/", "_") + ".pdf")).resolve()
        if destination.parent != download_root:
            raise ValueError("下载目标超出 PaperTrail 固定下载目录。")
        if destination.exists():
            if destination.stat().st_size > 100 * 1024 * 1024:
                raise ValueError("已存在的 PDF 超过 100 MiB 限制。")
            with destination.open("rb") as source:
                if source.read(4) != b"%PDF":
                    raise ValueError(
                        "下载目录中已存在同名但无效的 PDF，请先检查该文件。"
                    )
        else:
            temporary = destination.with_suffix(".part")
            try:
                async with self.request_lock, self._provider_slot("arxiv", 3.1):
                    async with httpx.AsyncClient(
                        timeout=60, follow_redirects=True
                    ) as client:
                        async with client.stream(
                            "GET",
                            paper["pdf_url"],
                            headers={
                                "User-Agent": (
                                    "PaperTrail/0.7 (local research assistant)"
                                )
                            },
                        ) as response:
                            response.raise_for_status()
                            if response.url.host not in {
                                "arxiv.org",
                                "export.arxiv.org",
                            }:
                                raise ValueError("PDF 被重定向到不支持的地址。")
                            total = 0
                            with temporary.open("wb") as output:
                                async for chunk in response.aiter_bytes():
                                    total += len(chunk)
                                    if total > 100 * 1024 * 1024:
                                        raise ValueError("PDF 超过 100 MiB 限制。")
                                    output.write(chunk)
                with temporary.open("rb") as source:
                    if source.read(4) != b"%PDF":
                        raise ValueError("在线响应不是 PDF。")
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        return destination, paper["title"]
