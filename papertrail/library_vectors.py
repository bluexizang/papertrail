"""Embedding 缓存维护与本地 Qdrant 派生向量索引管理。"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any, Callable

from qdrant_client import QdrantClient, models

from papertrail.config import Settings
from papertrail.embeddings import Embedder, normalized_vectors
from papertrail.indexing import text_sha256


def ensure_cached_embeddings(
    connect: Callable[[], sqlite3.Connection],
    settings: Settings,
    embedder: Embedder,
    texts: list[str],
) -> None:
    """为尚未缓存的唯一文本批量生成并写入当前模型的规范化向量。"""
    unique = {text_sha256(text): text for text in texts}
    keys = list(unique)
    cached: set[str] = set()
    with closing(connect()) as connection:
        for start in range(0, len(keys), 500):
            part = keys[start : start + 500]
            marks = ",".join("?" for _ in part)
            cached.update(
                row[0]
                for row in connection.execute(
                    "SELECT text_hash FROM embedding_cache WHERE profile=? "
                    f"AND text_hash IN ({marks})",
                    (settings.embedding_profile, *part),
                )
            )
    missing = [(key, text) for key, text in unique.items() if key not in cached]
    for start in range(0, len(missing), 10):
        batch = missing[start : start + 10]
        vectors = embedder.embed_documents([text for _, text in batch])
        if len(vectors) != len(batch):
            raise ValueError("Embedding 返回数量与请求不一致。")
        values = normalized_vectors(vectors, settings.embedding_dimensions)
        with closing(connect()) as connection, connection:
            connection.executemany(
                "INSERT OR REPLACE INTO embedding_cache VALUES (?, ?, ?)",
                [
                    (
                        settings.embedding_profile,
                        key,
                        json.dumps(vector.tolist()),
                    )
                    for (key, _), vector in zip(batch, values)
                ],
            )


def get_or_embed_query(
    connect: Callable[[], sqlite3.Connection],
    settings: Settings,
    embedder: Embedder,
    query: str,
) -> tuple[list[float], bool]:
    """查询向量缓存命中时直接返回，否则请求并回写缓存。"""
    query_hash = text_sha256(query)
    with closing(connect()) as connection:
        cached_query = connection.execute(
            "SELECT vector FROM embedding_cache WHERE profile=? AND text_hash=?",
            (settings.embedding_profile, query_hash),
        ).fetchone()
    if cached_query:
        return json.loads(cached_query[0]), True
    vector = normalized_vectors(
        [embedder.embed_query(query)],
        settings.embedding_dimensions,
    )[0].tolist()
    with closing(connect()) as connection, connection:
        connection.execute(
            "INSERT OR REPLACE INTO embedding_cache VALUES (?, ?, ?)",
            (
                settings.embedding_profile,
                query_hash,
                json.dumps(vector),
            ),
        )
    return vector, False


def fill_passage_hashes(connection: sqlite3.Connection) -> None:
    """分批补齐旧版和新增片段的内容哈希，由调用方控制事务。"""
    while True:
        rows = connection.execute(
            "SELECT h.chunk_id, p.text FROM passage_hashes h "
            "JOIN passages p USING(chunk_id) WHERE h.text_hash IS NULL LIMIT 256"
        ).fetchall()
        if not rows:
            return
        connection.executemany(
            "UPDATE passage_hashes SET text_hash=? WHERE chunk_id=?",
            [(text_sha256(row[1]), row[0]) for row in rows],
        )


def vector_revision(connection: sqlite3.Connection) -> str:
    """读取与正文和向量写入同事务更新的版本标记。"""
    return connection.execute(
        "SELECT stamp FROM vector_revision WHERE id=1"
    ).fetchone()[0]


def build_qdrant_client(
    connect: Callable[[], sqlite3.Connection],
    qdrant_path: Path,
    collection: str,
    settings: Settings,
) -> tuple[QdrantClient, str]:
    """复用已完成且版本与点数一致的集合，异常中断时从 SQLite 恢复。"""
    client = QdrantClient(
        path=str(qdrant_path),
        force_disable_check_same_thread=True,
    )
    try:
        with closing(connect()) as connection, connection:
            # 在同一个读快照里取得版本和所有向量。写入全部成功后才设置完成标记。
            connection.execute("BEGIN")
            fill_passage_hashes(connection)
            stamp = vector_revision(connection)
            if client.collection_exists(collection):
                info = client.get_collection(collection)
                meta = info.config.metadata or {}
                if (
                    meta.get("revision") == stamp
                    and meta.get("count") == info.points_count
                ):
                    return client, stamp
                client.delete_collection(collection)
            client.create_collection(
                collection,
                vectors_config=models.VectorParams(
                    size=settings.embedding_dimensions,
                    distance=models.Distance.COSINE,
                ),
            )
            rows = connection.execute(
                "SELECT h.chunk_id, h.paper_id, c.vector FROM passage_hashes h "
                "JOIN embedding_cache c ON c.text_hash=h.text_hash AND c.profile=? "
                "ORDER BY h.rowid",
                (settings.embedding_profile,),
            )
            count = 0
            while batch := rows.fetchmany(128):
                points = [
                    models.PointStruct(
                        id=str(uuid.uuid5(uuid.NAMESPACE_URL, row["chunk_id"])),
                        vector=json.loads(row["vector"]),
                        payload={
                            "chunk_id": row["chunk_id"],
                            "paper_id": row["paper_id"],
                        },
                    )
                    for row in batch
                ]
                client.upsert(collection, points)
                count += len(points)
            client.update_collection(
                collection, metadata={"revision": stamp, "count": count}
            )
            return client, stamp
    except BaseException:
        client.close()
        raise


def vector_coverage(
    connect: Callable[[], sqlite3.Connection],
    settings: Settings,
    paper_ids: list[str] | None,
) -> tuple[int, int]:
    """按选定范围在库内统计向量覆盖率，不加载片段正文或向量。"""
    if paper_ids == []:
        return 0, 0
    scope = ""
    if paper_ids:
        scope = " WHERE h.paper_id IN (" + ",".join("?" for _ in paper_ids) + ")"
    with closing(connect()) as connection, connection:
        fill_passage_hashes(connection)
        row = connection.execute(
            "SELECT COUNT(*), COUNT(c.text_hash) FROM passage_hashes h "
            "LEFT JOIN embedding_cache c ON c.profile=? AND c.text_hash=h.text_hash"
            + scope,
            (settings.embedding_profile, *(paper_ids or [])),
        ).fetchone()
        return row[0], row[1]


def paper_scope_filter(paper_ids: list[str] | None) -> models.Filter | None:
    """将可选论文范围转换为 Qdrant 过滤条件。"""
    if paper_ids is None:
        return None
    return models.Filter(
        must=[
            models.FieldCondition(key="paper_id", match=models.MatchAny(any=paper_ids))
        ]
    )


def build_keyword_query(
    tokens: list[str], paper_ids: list[str] | None, top_k: int
) -> tuple[str, list[Any]] | None:
    """构造带论文范围过滤的 FTS5 BM25 SQL 查询与参数。"""
    if not tokens or paper_ids == []:
        return None
    expression = " OR ".join('"' + token + '"' for token in tokens)
    parameters: list[Any] = [expression]
    scope = ""
    if paper_ids:
        scope = " AND c.paper_id IN (" + ",".join("?" for _ in paper_ids) + ")"
        parameters.extend(paper_ids)
    parameters.append(top_k * 3)
    sql = (
        "SELECT f.chunk_id, bm25(passages_fts) AS score "
        "FROM passages_fts f "
        "JOIN passages c USING(chunk_id) "
        "WHERE passages_fts MATCH ?" + scope + " ORDER BY bm25(passages_fts) LIMIT ?"
    )
    return sql, parameters
