"""论文解析、SQLite 来源记录、FTS5 与 Qdrant 检索。"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from qdrant_client import QdrantClient, models

from papertrail.config import Settings
from papertrail.embeddings import Embedder, create_embedder, normalized_vectors

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    paper_id TEXT PRIMARY KEY, title TEXT NOT NULL, filename TEXT NOT NULL,
    page_count INTEGER NOT NULL, parser_version TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS passages (
    chunk_id TEXT PRIMARY KEY, paper_id TEXT NOT NULL REFERENCES papers(paper_id),
    page INTEGER NOT NULL, text TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING fts5(chunk_id UNINDEXED, tokens);
CREATE TABLE IF NOT EXISTS embedding_cache (
    profile TEXT NOT NULL, text_hash TEXT NOT NULL, vector TEXT NOT NULL,
    PRIMARY KEY(profile, text_hash)
);
"""


def lexical_tokens(text: str) -> list[str]:
    """产生英文词与中文二元词，供 FTS5 索引及查询共用。"""
    tokens = re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", text.lower())
    for sequence in re.findall(r"[\u4e00-\u9fff]+", text):
        tokens.extend(
            sequence[index : index + 2] for index in range(max(1, len(sequence) - 1))
        )
    return tokens


def reciprocal_rank_fusion(rankings: list[list[str]], limit: int) -> list[str]:
    r"""使用 :math:`s(d)=\sum_r(60+rank_r(d))^{-1}` 融合排名。"""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(dict.fromkeys(ranking), start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (60 + rank)
    return sorted(scores, key=lambda key: (-scores[key], key))[:limit]


class PaperLibrary:
    """管理单个本地论文库；Qdrant 目录由一个进程独占。"""

    def __init__(self, settings: Settings, embedder: Embedder | None = None) -> None:
        self.settings = settings
        self.root = settings.data_dir
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "papers").mkdir(exist_ok=True)
        self.database = self.root / "library.sqlite3"
        self.embedder = embedder
        self.vector_client: QdrantClient | None = None
        self.lock = threading.RLock()
        self.collection = "papers_" + settings.embedding_profile
        with closing(self._connect()) as connection:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 1):
                raise ValueError("论文库版本不受支持，请保留原库后升级应用。")
            connection.executescript(SCHEMA)
            connection.execute("PRAGMA user_version=1")
            connection.commit()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def close(self) -> None:
        """释放 Qdrant 的进程锁与文件句柄。"""
        if self.vector_client is not None:
            self.vector_client.close()
            self.vector_client = None

    def list_papers(self) -> list[dict[str, Any]]:
        """列出已持久化论文和可检索片段数量。"""
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT p.*, COUNT(c.chunk_id) AS chunk_count FROM papers p "
                "LEFT JOIN passages c USING(paper_id) "
                "GROUP BY p.paper_id ORDER BY p.title"
            ).fetchall()
        return [dict(row) for row in rows]

    def get_paper(self, paper_id: str) -> dict[str, Any]:
        """按内容哈希读取论文元数据。"""
        for paper in self.list_papers():
            if paper["paper_id"] == paper_id:
                return paper
        raise ValueError("未找到该 paper_id。")

    def read_passage(self, chunk_id: str) -> dict[str, Any]:
        """读取一个片段，保留论文标题和 PDF 物理页码。"""
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT c.*, p.title FROM passages c JOIN papers p USING(paper_id) "
                "WHERE c.chunk_id=?",
                (chunk_id,),
            ).fetchone()
        if row is None:
            raise ValueError("未找到该 chunk_id。")
        passage = dict(row)
        if ":l" in chunk_id:
            bounds = re.search(r":l(\d+)-(\d+):", chunk_id)
            passage.update(page=None, source_type="text", evidence_level="fulltext")
            if bounds:
                passage["location"] = f"第 {int(bounds[1])}–{int(bounds[2])} 行"
        return passage

    def read_paper(
        self, paper_id: str, start: int = 0, limit: int = 5, page: int | None = None
    ) -> dict[str, Any]:
        """按物理页和片段顺序浏览资料，返回后续偏移位置。"""
        self.get_paper(paper_id)
        if start < 0 or not 1 <= limit <= 8 or (page is not None and page < 0):
            raise ValueError("start/page 不得为负，limit 需为 1–8。")
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT chunk_id FROM passages WHERE paper_id=? AND page>=? "
                "ORDER BY page,chunk_id LIMIT ? OFFSET ?",
                (paper_id, page or 0, limit + 1, start),
            ).fetchall()
        return {
            "matches": [self.read_passage(row[0]) for row in rows[:limit]],
            "next_start": start + limit if len(rows) > limit else None,
            "page_filter": page,
        }

    def read_neighbors(
        self, chunk_id: str, before: int = 1, after: int = 1
    ) -> dict[str, Any]:
        """浏览指定片段的相邻上下文，不要求先被搜索命中。"""
        passage = self.read_passage(chunk_id)
        if not 0 <= before <= 3 or not 0 <= after <= 3:
            raise ValueError("相邻窗口 before/after 需为 0–3。")
        with closing(self._connect()) as connection:
            ids = [
                row[0]
                for row in connection.execute(
                    "SELECT chunk_id FROM passages WHERE paper_id=? "
                    "ORDER BY page,chunk_id",
                    (passage["paper_id"],),
                )
            ]
        index = ids.index(chunk_id)
        return {
            "matches": [
                self.read_passage(identifier)
                for identifier in ids[max(0, index - before) : index + after + 1]
            ]
        }

    def ingest(
        self,
        path: Path,
        keyword_only: bool = False,
        title: str | None = None,
        fallback_title: str | None = None,
    ) -> dict[str, Any]:
        """解析 PDF 并事务性写入来源、FTS 索引和云端向量缓存。

        Parameters
        ----------
        path : pathlib.Path
            待导入的可提取文字 PDF。
        keyword_only : bool
            为 True 时不发送任何 Embedding 请求。
        title : str | None
            可选的人类可读标题；重复导入时仅更新此元数据。
        fallback_title : str | None
            新文件缺少元数据时的标题，不覆盖重复文件已有的标题。

        Returns
        -------
        dict
            论文标识、片段数、导入与向量化状态。
        """
        path = path.resolve()
        if path.suffix.lower() in {".md", ".txt"}:
            return self._ingest_text(path, keyword_only, title, fallback_title)
        if path.suffix.lower() != ".pdf" or not path.is_file():
            raise ValueError("请提供存在的 PDF 文件。")
        if path.stat().st_size > 100 * 1024 * 1024:
            raise ValueError("第一版限制单篇 PDF 不超过 100 MiB。")
        content = path.read_bytes()
        paper_id = hashlib.sha256(content).hexdigest()
        existing = {paper["paper_id"] for paper in self.list_papers()}
        if paper_id in existing:
            if title is not None:
                clean_title = re.sub(r"\s+", " ", title).strip()[:300]
                if not clean_title:
                    raise ValueError("论文标题不能为空。")
                with closing(self._connect()) as connection, connection:
                    connection.execute(
                        "UPDATE papers SET title=? WHERE paper_id=?",
                        (clean_title, paper_id),
                    )
            if not keyword_only and (self.settings.embedding_enabled or self.embedder):
                embedded = self.embed_pending(paper_id)
            else:
                embedded = 0
            return {
                "paper_id": paper_id,
                "status": "already_indexed",
                "processed_chunks": embedded,
            }
        reader = PdfReader(path)
        if reader.is_encrypted:
            raise ValueError("不支持加密 PDF，请先提供可正常读取的版本。")
        if len(reader.pages) > 500:
            raise ValueError("第一版限制单篇 PDF 不超过 500 页。")
        metadata = reader.metadata
        title = title or (str(metadata.title) if metadata and metadata.title else None)
        title = title or fallback_title or path.stem
        title = re.sub(r"\s+", " ", title).strip()[:300] or path.stem
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1800,
            chunk_overlap=200,
            separators=["\n\n", "\n", ". ", "。", " ", ""],
        )
        passages: list[dict[str, Any]] = []
        empty_pages: list[int] = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").replace("\x00", " ").strip()
            if not text:
                empty_pages.append(page_number)
            for ordinal, chunk in enumerate(splitter.split_text(text)):
                passages.append(
                    {
                        "chunk_id": f"{paper_id}:p{page_number:04d}:c{ordinal:04d}",
                        "paper_id": paper_id,
                        "page": page_number,
                        "text": chunk,
                    }
                )
        if not passages:
            raise ValueError("未提取到文本，可能是扫描件；第一版不执行本地 OCR。")
        use_embeddings = not keyword_only and bool(
            self.settings.embedding_enabled or self.embedder
        )
        if use_embeddings:
            self._ensure_embeddings([passage["text"] for passage in passages])
        destination = self.root / "papers" / f"{paper_id}.pdf"
        destination.write_bytes(content)
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "INSERT INTO papers VALUES (?, ?, ?, ?, ?)",
                (paper_id, title, destination.name, len(reader.pages), "pypdf-page-v1"),
            )
            connection.executemany(
                "INSERT INTO passages VALUES (:chunk_id, :paper_id, :page, :text)",
                passages,
            )
            connection.executemany(
                "INSERT INTO passages_fts VALUES (?, ?)",
                [
                    (item["chunk_id"], " ".join(lexical_tokens(item["text"])))
                    for item in passages
                ],
            )
        self.close()
        return {
            "paper_id": paper_id,
            "title": title,
            "status": "indexed",
            "chunk_count": len(passages),
            "empty_pages": empty_pages,
            "retrieval": "hybrid_ready" if use_embeddings else "keyword_only",
        }

    def _ingest_text(
        self,
        path: Path,
        keyword_only: bool,
        title: str | None,
        fallback_title: str | None,
    ) -> dict[str, Any]:
        """按原始行号索引 UTF-8/GB18030 文本，引用不伪造 PDF 页码。"""
        if not path.is_file() or path.stat().st_size > 5 * 1024 * 1024:
            raise ValueError("文本文件不存在或超过 5 MiB。")
        content = path.read_bytes()
        identifier = hashlib.sha256(content).hexdigest()
        if any(p["paper_id"] == identifier for p in self.list_papers()):
            count = (
                self.embed_pending(identifier)
                if not keyword_only
                and (self.settings.embedding_enabled or self.embedder)
                else 0
            )
            return {
                "paper_id": identifier,
                "status": "already_indexed",
                "processed_chunks": count,
            }
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = content.decode("gb18030")
        if "\x00" in text or not text.strip():
            raise ValueError("文本为空或包含不支持的二进制内容。")
        lines = text.splitlines()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1800, chunk_overlap=200)
        passages = []
        for start in range(0, len(lines), 40):
            end = min(start + 40, len(lines))
            for ordinal, part in enumerate(
                splitter.split_text("\n".join(lines[start:end]))
            ):
                passages.append(
                    {
                        "chunk_id": (
                            f"{identifier}:l{start + 1:06d}-{end:06d}:c{ordinal:04d}"
                        ),
                        "paper_id": identifier,
                        "page": 0,
                        "text": part,
                    }
                )
        use_embeddings = not keyword_only and bool(
            self.settings.embedding_enabled or self.embedder
        )
        if use_embeddings:
            self._ensure_embeddings([item["text"] for item in passages])
        name = f"{identifier}{path.suffix.lower()}"
        (self.root / "papers" / name).write_bytes(content)
        clean_title = (title or fallback_title or path.stem).strip()[:300]
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "INSERT INTO papers VALUES (?, ?, ?, 0, 'text-lines-v1')",
                (identifier, clean_title, name),
            )
            connection.executemany(
                "INSERT INTO passages VALUES (:chunk_id, :paper_id, :page, :text)",
                passages,
            )
            connection.executemany(
                "INSERT INTO passages_fts VALUES (?, ?)",
                [
                    (item["chunk_id"], " ".join(lexical_tokens(item["text"])))
                    for item in passages
                ],
            )
        self.close()
        return {
            "paper_id": identifier,
            "title": clean_title,
            "status": "indexed",
            "chunk_count": len(passages),
        }

    def _ensure_embeddings(self, texts: list[str]) -> None:
        if self.embedder is None:
            self.embedder = create_embedder(self.settings)
        unique = {hashlib.sha256(text.encode()).hexdigest(): text for text in texts}
        with closing(self._connect()) as connection:
            cached = {
                row[0]
                for row in connection.execute(
                    "SELECT text_hash FROM embedding_cache WHERE profile=?",
                    (self.settings.embedding_profile,),
                )
            }
        missing = [(key, text) for key, text in unique.items() if key not in cached]
        for start in range(0, len(missing), 10):
            batch = missing[start : start + 10]
            vectors = self.embedder.embed_documents([text for _, text in batch])
            if len(vectors) != len(batch):
                raise ValueError("Embedding 返回数量与请求不一致。")
            values = normalized_vectors(vectors, self.settings.embedding_dimensions)
            with closing(self._connect()) as connection, connection:
                connection.executemany(
                    "INSERT OR REPLACE INTO embedding_cache VALUES (?, ?, ?)",
                    [
                        (
                            self.settings.embedding_profile,
                            key,
                            json.dumps(vector.tolist()),
                        )
                        for (key, _), vector in zip(batch, values)
                    ],
                )

    def embed_pending(self, paper_id: str | None = None) -> int:
        """为已有文本补建当前模型的云端向量，不混用旧模型缓存。"""
        if paper_id:
            self.get_paper(paper_id)
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT text FROM passages" + (" WHERE paper_id=?" if paper_id else ""),
                (paper_id,) if paper_id else (),
            ).fetchall()
        self._ensure_embeddings([row[0] for row in rows])
        self.close()
        return len(rows)

    def _vectors(self) -> QdrantClient:
        if self.vector_client is not None:
            return self.vector_client
        # MCP 将同步检索放入工作线程；所有向量库访问均在 self.lock 内串行。
        client = QdrantClient(
            path=str(self.root / "qdrant"),
            force_disable_check_same_thread=True,
        )
        try:
            # SQLite 是事实来源；每次打开从缓存重建派生索引，避免跨库半写入。
            if client.collection_exists(self.collection):
                client.delete_collection(self.collection)
            client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(
                    size=self.settings.embedding_dimensions,
                    distance=models.Distance.COSINE,
                ),
            )
            with closing(self._connect()) as connection:
                rows = connection.execute("SELECT * FROM passages").fetchall()
                cache = {
                    row[0]: row[1]
                    for row in connection.execute(
                        "SELECT text_hash, vector FROM embedding_cache WHERE profile=?",
                        (self.settings.embedding_profile,),
                    )
                }
            points = []
            for row in rows:
                key = hashlib.sha256(row["text"].encode()).hexdigest()
                if key in cache:
                    points.append(
                        models.PointStruct(
                            id=str(uuid.uuid5(uuid.NAMESPACE_URL, row["chunk_id"])),
                            vector=json.loads(cache[key]),
                            payload={
                                "chunk_id": row["chunk_id"],
                                "paper_id": row["paper_id"],
                            },
                        )
                    )
            for start in range(0, len(points), 128):
                client.upsert(self.collection, points[start : start + 128])
        except BaseException:
            client.close()
            raise
        self.vector_client = client
        return client

    def search(
        self,
        query: str,
        paper_ids: list[str] | None = None,
        top_k: int = 5,
        mode: str = "auto",
    ) -> dict[str, Any]:
        """执行关键词、云端向量或 RRF 混合检索。

        Parameters
        ----------
        query : str
            问题或检索词。
        paper_ids : list[str] | None
            可选的论文范围，空列表表示不检索任何论文。
        top_k : int
            返回数量，范围为 1 到 8。
        mode : str
            auto、keyword、dense 或 hybrid；auto 在未配向量接口时明确降级。

        Returns
        -------
        dict
            实际检索模式、结果及配置限制说明。
        """
        if not query.strip() or len(query) > 2000:
            raise ValueError("检索问题必须为 1 到 2000 个字符。")
        if mode not in {"auto", "keyword", "dense", "hybrid"} or not 1 <= top_k <= 8:
            raise ValueError("检索模式或 top_k 不合法。")
        available = bool(self.settings.embedding_enabled or self.embedder)
        actual_mode = ("hybrid" if available else "keyword") if mode == "auto" else mode
        if actual_mode in {"dense", "hybrid"} and not available:
            raise ValueError("云端 Embedding 未配置，不能使用向量或混合检索。")
        if paper_ids is not None:
            if len(paper_ids) > 500:
                raise ValueError("单次知识库最多包含 500 份资料。")
            for paper_id in paper_ids:
                self.get_paper(paper_id)
        if paper_ids == []:
            return {"mode": actual_mode, "matches": [], "notice": "没有选定论文。"}
        rankings: list[list[str]] = []
        diagnostics: dict[str, Any] = {
            "requested_mode": mode,
            "paper_ids": paper_ids,
            "top_k": top_k,
            "embedding_profile": self.settings.embedding_profile,
            "keyword_candidates": [],
            "dense_candidates": [],
            "query_embedding_cache_hit": None,
        }
        notices: list[str] = []
        if mode == "auto" and not available:
            notices.append("未配置云端 Embedding，当前为关键词检索。")
        if actual_mode in {"dense", "hybrid"}:
            with closing(self._connect()) as connection:
                rows = connection.execute(
                    "SELECT paper_id, text FROM passages"
                ).fetchall()
                cached = {
                    row[0]
                    for row in connection.execute(
                        "SELECT text_hash FROM embedding_cache WHERE profile=?",
                        (self.settings.embedding_profile,),
                    )
                }
            selected = [
                row for row in rows if paper_ids is None or row["paper_id"] in paper_ids
            ]
            covered = sum(
                hashlib.sha256(row["text"].encode()).hexdigest() in cached
                for row in selected
            )
            diagnostics.update(selected_chunks=len(selected), vectorized_chunks=covered)
            if not covered:
                if mode != "auto":
                    raise ValueError("所选论文没有当前模型的向量，请先运行 embed。")
                actual_mode = "keyword"
                notices.append(
                    "所选论文没有当前模型的向量，当前使用关键词检索；"
                    "可运行 embed 补建。"
                )
            elif covered < len(selected):
                notices.append("部分片段尚无当前模型向量，向量检索只覆盖已向量化片段。")
        tokens = list(dict.fromkeys(lexical_tokens(query)))[:40]
        if actual_mode != "dense" and tokens:
            expression = " OR ".join('"' + token + '"' for token in tokens)
            parameters: list[Any] = [expression]
            scope = ""
            if paper_ids:
                scope = " AND c.paper_id IN (" + ",".join("?" for _ in paper_ids) + ")"
                parameters.extend(paper_ids)
            parameters.append(top_k * 3)
            with closing(self._connect()) as connection:
                rows = connection.execute(
                    "SELECT f.chunk_id, bm25(passages_fts) AS score "
                    "FROM passages_fts f "
                    "JOIN passages c USING(chunk_id) "
                    "WHERE passages_fts MATCH ?"
                    + scope
                    + " ORDER BY bm25(passages_fts) LIMIT ?",
                    parameters,
                ).fetchall()
            rankings.append([row[0] for row in rows])
            diagnostics["keyword_candidates"] = [
                {"chunk_id": row[0], "rank": rank, "bm25": row[1]}
                for rank, row in enumerate(rows, 1)
            ]
        if actual_mode in {"dense", "hybrid"}:
            if self.embedder is None:
                self.embedder = create_embedder(self.settings)
            query_hash = hashlib.sha256(query.encode()).hexdigest()
            with closing(self._connect()) as connection:
                cached_query = connection.execute(
                    "SELECT vector FROM embedding_cache "
                    "WHERE profile=? AND text_hash=?",
                    (self.settings.embedding_profile, query_hash),
                ).fetchone()
            if cached_query:
                vector = json.loads(cached_query[0])
            else:
                vector = normalized_vectors(
                    [self.embedder.embed_query(query)],
                    self.settings.embedding_dimensions,
                )[0].tolist()
                with closing(self._connect()) as connection, connection:
                    connection.execute(
                        "INSERT OR REPLACE INTO embedding_cache VALUES (?, ?, ?)",
                        (
                            self.settings.embedding_profile,
                            query_hash,
                            json.dumps(vector),
                        ),
                    )
            query_filter = (
                # 缓存观测写在查询完成后，不改变检索语义。
                None
                if paper_ids is None
                else models.Filter(
                    must=[
                        models.FieldCondition(
                            key="paper_id", match=models.MatchAny(any=paper_ids)
                        )
                    ]
                )
            )
            with self.lock:
                hits = (
                    self._vectors()
                    .query_points(
                        self.collection,
                        query=vector,
                        query_filter=query_filter,
                        limit=top_k * 3,
                        score_threshold=0.2,
                    )
                    .points
                )
            rankings.append(
                [str(hit.payload["chunk_id"]) for hit in hits if hit.payload]
            )
            diagnostics["query_embedding_cache_hit"] = cached_query is not None
            diagnostics["dense_candidates"] = [
                {"chunk_id": hit.payload["chunk_id"], "rank": rank, "cosine": hit.score}
                for rank, hit in enumerate(hits, 1)
                if hit.payload
            ]
        ids = reciprocal_rank_fusion(rankings, top_k)
        scores: dict[str, float] = {}
        for ranking in rankings:
            for rank, identifier in enumerate(dict.fromkeys(ranking), 1):
                scores[identifier] = scores.get(identifier, 0.0) + 1.0 / (60 + rank)
        diagnostics["fused_candidates"] = [
            {
                "chunk_id": identifier,
                "rrf_score": scores[identifier],
                "selected": identifier in ids,
            }
            for identifier in sorted(scores, key=lambda item: (-scores[item], item))
        ]
        return {
            "mode": actual_mode,
            "matches": [self.read_passage(chunk_id) for chunk_id in ids],
            "notice": " ".join(notices),
            "diagnostics": diagnostics,
        }
