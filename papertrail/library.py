"""论文解析、SQLite 来源记录、FTS5 与 Qdrant 检索门面。"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path
from typing import Any

from openai import APIConnectionError, APIStatusError
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from papertrail.config import Settings
from papertrail.embeddings import Embedder, create_embedder
from papertrail.indexing import (
    SCHEMA,
    clean_paper_title,
    format_passage_location,
    lexical_tokens,
    parse_pdf_document,
    parse_text_document,
    reciprocal_rank_fusion,
    reciprocal_rank_fusion_scores,
)
from papertrail.library_vectors import (
    build_keyword_query,
    build_qdrant_client,
    ensure_cached_embeddings,
    fill_passage_hashes,
    get_or_embed_query,
    paper_scope_filter,
    vector_coverage,
    vector_revision,
)
from papertrail.pdf_visual import find_figures, render_page
from papertrail.storage import open_sqlite

__all__ = [
    "SCHEMA",
    "PaperLibrary",
    "lexical_tokens",
    "reciprocal_rank_fusion",
]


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
        self._vector_stamp = ""
        self.lock = threading.RLock()
        self.collection = "papers_" + settings.embedding_profile
        with closing(self._connect()) as connection:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 1):
                raise ValueError("论文库版本不受支持，请保留原库后升级应用。")
            connection.executescript(SCHEMA)
            connection.execute("BEGIN IMMEDIATE")
            if version != 1:
                connection.execute("PRAGMA user_version=1")
            if not connection.execute(
                "SELECT 1 FROM passage_hashes LIMIT 1"
            ).fetchone():
                connection.execute(
                    "INSERT INTO passage_hashes(chunk_id,paper_id) "
                    # 向量同分时插入顺序影响名次，旧库必须沿用原片段顺序。
                    "SELECT chunk_id,paper_id FROM passages ORDER BY rowid"
                )
            fill_passage_hashes(connection)
            connection.commit()

    def _connect(self) -> sqlite3.Connection:
        return open_sqlite(self.database, foreign_keys=True)

    def close(self) -> None:
        """释放 Qdrant 的进程锁与文件句柄。"""
        with self.lock:
            if self.vector_client is not None:
                self.vector_client.close()
                self.vector_client = None
                self._vector_stamp = ""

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
        return self._papers_by_id([paper_id])[0]

    def _papers_by_id(self, paper_ids: list[str]) -> list[dict[str, Any]]:
        """批量查询元数据和片段数，保持请求顺序并拒绝不存在的论文。"""
        records: dict[str, dict[str, Any]] = {}
        with closing(self._connect()) as connection:
            for start in range(0, len(paper_ids), 500):
                batch = paper_ids[start : start + 500]
                marks = ",".join("?" for _ in batch)
                rows = connection.execute(
                    "SELECT p.*, (SELECT COUNT(*) FROM passages c "
                    "WHERE c.paper_id=p.paper_id) AS chunk_count FROM papers p "
                    f"WHERE p.paper_id IN ({marks})",
                    batch,
                )
                records.update((row["paper_id"], dict(row)) for row in rows)
        if any(key not in records for key in paper_ids):
            raise ValueError("未找到该 paper_id。")
        return [records[key] for key in paper_ids]

    def _validate_scope(self, paper_ids: list[str]) -> None:
        """仅查主键，避免为每个 ID 重复统计整个文献库。"""
        if len(paper_ids) > 500:
            raise ValueError("单次知识库最多包含 500 份资料。")
        if paper_ids:
            marks = ",".join("?" for _ in paper_ids)
            with closing(self._connect()) as connection:
                count = connection.execute(
                    f"SELECT COUNT(*) FROM papers WHERE paper_id IN ({marks})",
                    paper_ids,
                ).fetchone()[0]
            if count != len(set(paper_ids)):
                raise ValueError("未找到该 paper_id。")

    def _read_passages(self, ids: list[str]) -> list[dict[str, Any]]:
        """按命中顺序批量读取证据，保留页码与行号。"""
        if not ids:
            return []
        marks = ",".join("?" for _ in ids)
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT c.*, p.title FROM passages c JOIN papers p USING(paper_id) "
                f"WHERE c.chunk_id IN ({marks})",
                ids,
            )
            records = {
                row["chunk_id"]: format_passage_location(dict(row)) for row in rows
            }
        try:
            return [records[key] for key in ids]
        except KeyError as error:
            raise ValueError("未找到该 chunk_id。") from error

    def read_passage(self, chunk_id: str) -> dict[str, Any]:
        """读取一个片段，保留论文标题和 PDF 物理页码。"""
        return self._read_passages([chunk_id])[0]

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
            "matches": self._read_passages([row[0] for row in rows[:limit]]),
            "next_start": start + limit if len(rows) > limit else None,
            "page_filter": page,
        }

    def read_full_papers(self, paper_ids: list[str]) -> dict[str, Any]:
        """读取指定论文全部已入库文字片段，保留页码和证据 ID。"""
        if not paper_ids:
            raise ValueError("请指定至少一篇论文。")
        identifiers = list(dict.fromkeys(paper_ids))
        papers = self._papers_by_id(identifiers)
        matches: list[dict[str, Any]] = []
        with closing(self._connect()) as connection:
            for paper in papers:
                rows = connection.execute(
                    "SELECT c.*, p.title FROM passages c JOIN papers p USING(paper_id) "
                    "WHERE c.paper_id=? ORDER BY c.page, c.chunk_id",
                    (paper["paper_id"],),
                ).fetchall()
                matches.extend(format_passage_location(dict(row)) for row in rows)
        available_pages: dict[str, set[int | None]] = {}
        for item in matches:
            available_pages.setdefault(item["paper_id"], set()).add(item["page"])
        missing_pages = {
            paper["paper_id"]: [
                page
                for page in range(1, paper["page_count"] + 1)
                if page not in available_pages.get(paper["paper_id"], set())
            ]
            for paper in papers
            if paper["page_count"]
        }
        return {
            "papers": papers,
            "matches": matches,
            "complete_ingested_text": True,
            "pages_without_text": missing_pages,
        }

    def list_figures(self, paper_id: str) -> dict[str, Any]:
        """基于已入库页文本列出候选图号和图注。"""
        paper = self.get_paper(paper_id)
        if not paper["filename"].lower().endswith(".pdf"):
            raise ValueError("该资料不是 PDF。")
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT page, text FROM passages WHERE paper_id=? "
                "ORDER BY page, chunk_id",
                (paper_id,),
            ).fetchall()
        pages: dict[int, list[str]] = {}
        for row in rows:
            pages.setdefault(row["page"], []).append(row["text"])
        figures = []
        seen = set()
        for page, chunks in pages.items():
            for figure in find_figures("\n".join(chunks), page):
                key = (page, figure["figure"].lower())
                if key not in seen:
                    seen.add(key)
                    figures.append({"paper_id": paper_id, **figure})
        return {
            "paper_id": paper_id,
            "figures": figures,
            "page_count": paper["page_count"],
        }

    def view_pdf_page(
        self, paper_id: str, page: int, region: list[float] | None = None
    ) -> dict[str, Any]:
        """渲染论文页面或归一化矩形区域，保留可引用来源。"""
        paper = self.get_paper(paper_id)
        if not paper["filename"].lower().endswith(".pdf"):
            raise ValueError("该资料不是 PDF。")
        image = render_page(self.root / "papers" / paper["filename"], page)
        if region is not None:
            if len(region) != 4 or not all(0 <= n <= 1 for n in region):
                raise ValueError("region 需为 0–1 范围内的 [左, 上, 右, 下]。")
            left, top, right, bottom = region
            if left >= right or top >= bottom:
                raise ValueError("region 的右下角须在左上角之后。")
            box = (
                int(left * image.width),
                int(top * image.height),
                int(right * image.width),
                int(bottom * image.height),
            )
            if box[0] == box[2] or box[1] == box[3]:
                raise ValueError("region 太小，无法渲染。")
            image = image.crop(box)
        cache = self.root / "page_images"
        cache.mkdir(exist_ok=True)
        identity = hashlib.sha256(
            json.dumps([paper_id, page, region]).encode()
        ).hexdigest()
        target = cache / f"{identity}.png"
        image.save(target, format="PNG")
        evidence_id = f"{paper_id}:page-image:{page}:{identity[:12]}"
        return {
            "passage": {
                "chunk_id": evidence_id,
                "paper_id": paper_id,
                "title": paper["title"],
                "page": page,
                "text": "",
                "evidence_level": "page_image",
                "image_file": target.name,
                "region": region,
            }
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
            "matches": self._read_passages(
                ids[max(0, index - before) : index + after + 1]
            )
        }

    def _contains(self, paper_id: str) -> bool:
        """按主键判断是否已入库，不读取整份目录。"""
        with closing(self._connect()) as connection:
            return (
                connection.execute(
                    "SELECT 1 FROM papers WHERE paper_id=?", (paper_id,)
                ).fetchone()
                is not None
            )

    def _has_embedding_backend(self) -> bool:
        return bool(self.settings.embedding_enabled or self.embedder)

    def _store_document(
        self,
        paper_id: str,
        title: str,
        filename: str,
        page_count: int,
        parser_version: str,
        content: bytes,
        passages: list[dict[str, Any]],
        use_embeddings: bool,
    ) -> None:
        if use_embeddings:
            self._ensure_embeddings([item["text"] for item in passages])
        destination = self.root / "papers" / filename
        destination.write_bytes(content)
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "INSERT INTO papers VALUES (?, ?, ?, ?, ?)",
                (paper_id, title, filename, page_count, parser_version),
            )
            connection.executemany(
                "INSERT INTO passages VALUES (:chunk_id, :paper_id, :page, :text)",
                passages,
            )
            fill_passage_hashes(connection)
            connection.executemany(
                "INSERT INTO passages_fts VALUES (?, ?)",
                [
                    (item["chunk_id"], " ".join(lexical_tokens(item["text"])))
                    for item in passages
                ],
            )
        self.close()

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
        if self._contains(paper_id):
            if title is not None:
                clean_title = clean_paper_title(title, "")
                if not clean_title:
                    raise ValueError("论文标题不能为空。")
                with closing(self._connect()) as connection, connection:
                    connection.execute(
                        "UPDATE papers SET title=? WHERE paper_id=?",
                        (clean_title, paper_id),
                    )
            embedded = (
                self.embed_pending(paper_id)
                if not keyword_only and self._has_embedding_backend()
                else 0
            )
            return {
                "paper_id": paper_id,
                "status": "already_indexed",
                "processed_chunks": embedded,
            }
        parsed = parse_pdf_document(path, paper_id, title, fallback_title)
        use_embeddings = not keyword_only and self._has_embedding_backend()
        self._store_document(
            paper_id,
            parsed["title"],
            f"{paper_id}.pdf",
            parsed["page_count"],
            parsed["parser_version"],
            content,
            parsed["passages"],
            use_embeddings,
        )
        return {
            "paper_id": paper_id,
            "title": parsed["title"],
            "status": "indexed",
            "chunk_count": len(parsed["passages"]),
            "empty_pages": parsed["empty_pages"],
            "ocr_pages": parsed["ocr_pages"],
            "ocr_empty_pages": parsed["ocr_empty_pages"],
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
        if self._contains(identifier):
            count = (
                self.embed_pending(identifier)
                if not keyword_only and self._has_embedding_backend()
                else 0
            )
            return {
                "paper_id": identifier,
                "status": "already_indexed",
                "processed_chunks": count,
            }
        parsed = parse_text_document(path, content, identifier, title, fallback_title)
        use_embeddings = not keyword_only and self._has_embedding_backend()
        self._store_document(
            identifier,
            parsed["title"],
            f"{identifier}{path.suffix.lower()}",
            0,
            parsed["parser_version"],
            content,
            parsed["passages"],
            use_embeddings,
        )
        return {
            "paper_id": identifier,
            "title": parsed["title"],
            "status": "indexed",
            "chunk_count": len(parsed["passages"]),
        }

    def _ensure_embeddings(self, texts: list[str]) -> None:
        if self.embedder is None:
            self.embedder = create_embedder(self.settings)
        ensure_cached_embeddings(self._connect, self.settings, self.embedder, texts)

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
            with closing(self._connect()) as connection:
                if self._vector_stamp == vector_revision(connection):
                    return self.vector_client
            self.close()
        self.vector_client, self._vector_stamp = build_qdrant_client(
            self._connect,
            self.root / "qdrant",
            self.collection,
            self.settings,
        )
        return self.vector_client

    def search(
        self,
        query: str,
        paper_ids: list[str] | None = None,
        top_k: int = 5,
        mode: str = "auto",
    ) -> dict[str, Any]:
        """自动模式遇到向量传输故障时保留范围并降级，显式模式仍上报故障。

        Returns
        -------
        dict[str, Any]
            检索结果与分阶段耗时；降级原因不包含服务响应或凭据。
        """
        started = time.perf_counter()
        try:
            result = self._search(query, paper_ids, top_k, mode)
        except (
            OSError,
            TimeoutError,
            APIConnectionError,
            APIStatusError,
            ResponseHandlingException,
            UnexpectedResponse,
        ) as error:
            if mode != "auto":
                raise
            result = self._search(query, paper_ids, top_k, "keyword")
            result["notice"] = "向量服务暂不可用，已在相同资料范围内降级为关键词检索。"
            result["diagnostics"].update(
                requested_mode=mode,
                fallback={
                    "from": "hybrid",
                    "to": "keyword",
                    "error_type": type(error).__name__,
                },
            )
        result.setdefault("diagnostics", {})["total_seconds"] = (
            time.perf_counter() - started
        )
        return result

    def _search(
        self,
        query: str,
        paper_ids: list[str] | None = None,
        top_k: int = 5,
        mode: str = "auto",
    ) -> dict[str, Any]:
        """执行关键词、云端向量或 RRF 混合检索。"""
        if not query.strip() or len(query) > 2000:
            raise ValueError("检索问题必须为 1 到 2000 个字符。")
        if mode not in {"auto", "keyword", "dense", "hybrid"} or not 1 <= top_k <= 8:
            raise ValueError("检索模式或 top_k 不合法。")
        available = self._has_embedding_backend()
        actual_mode = ("hybrid" if available else "keyword") if mode == "auto" else mode
        if actual_mode in {"dense", "hybrid"} and not available:
            raise ValueError("云端 Embedding 未配置，不能使用向量或混合检索。")
        if paper_ids is not None:
            self._validate_scope(paper_ids)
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
            selected_count, covered = vector_coverage(
                self._connect, self.settings, paper_ids
            )
            diagnostics.update(
                selected_chunks=selected_count, vectorized_chunks=covered
            )
            if not covered:
                if mode != "auto":
                    raise ValueError("所选论文没有当前模型的向量，请先运行 embed。")
                actual_mode = "keyword"
                notices.append(
                    "所选论文没有当前模型的向量，当前使用关键词检索；"
                    "可运行 embed 补建。"
                )
            elif covered < selected_count:
                notices.append("部分片段尚无当前模型向量，向量检索只覆盖已向量化片段。")
        tokens = list(dict.fromkeys(lexical_tokens(query)))[:40]
        if actual_mode != "dense":
            keyword_query = build_keyword_query(tokens, paper_ids, top_k)
            if keyword_query is not None:
                keyword_started = time.perf_counter()
                sql, parameters = keyword_query
                with closing(self._connect()) as connection:
                    rows = connection.execute(sql, parameters).fetchall()
                rankings.append([row[0] for row in rows])
                diagnostics["keyword_candidates"] = [
                    {"chunk_id": row[0], "rank": rank, "bm25": row[1]}
                    for rank, row in enumerate(rows, 1)
                ]
                diagnostics["keyword_seconds"] = time.perf_counter() - keyword_started
        if actual_mode in {"dense", "hybrid"}:
            dense_started = time.perf_counter()
            if self.embedder is None:
                self.embedder = create_embedder(self.settings)
            vector, cache_hit = get_or_embed_query(
                self._connect, self.settings, self.embedder, query
            )
            with self.lock:
                hits = (
                    self._vectors()
                    .query_points(
                        self.collection,
                        query=vector,
                        query_filter=paper_scope_filter(paper_ids),
                        limit=top_k * 3,
                        score_threshold=0.2,
                    )
                    .points
                )
            rankings.append(
                [str(hit.payload["chunk_id"]) for hit in hits if hit.payload]
            )
            diagnostics["query_embedding_cache_hit"] = cache_hit
            diagnostics["dense_candidates"] = [
                {"chunk_id": hit.payload["chunk_id"], "rank": rank, "cosine": hit.score}
                for rank, hit in enumerate(hits, 1)
                if hit.payload
            ]
            diagnostics["dense_seconds"] = time.perf_counter() - dense_started
        fusion_started = time.perf_counter()
        scores = reciprocal_rank_fusion_scores(rankings)
        ordered = sorted(scores, key=lambda key: (-scores[key], key))
        ids = ordered[:top_k]
        diagnostics["fused_candidates"] = [
            {
                "chunk_id": identifier,
                "rrf_score": scores[identifier],
                "selected": identifier in ids,
            }
            for identifier in ordered
        ]
        diagnostics["fusion_seconds"] = time.perf_counter() - fusion_started
        diagnostics["original_query"] = query
        diagnostics["keyword_query_tokens"] = tokens
        return {
            "mode": actual_mode,
            "matches": self._read_passages(ids),
            "notice": " ".join(notices),
            "diagnostics": diagnostics,
        }
