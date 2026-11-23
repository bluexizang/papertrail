"""管理逻辑知识库及其文献成员关系，底层复用当前论文索引。"""

from __future__ import annotations

import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any

from papertrail.uploads import clean_collection_name

DEFAULT_KNOWLEDGE_BASE_ID = "default"


class KnowledgeBaseRegistry:
    """分组共享的本地论文，而不为每个知识库复制索引与向量。

    Parameters
    ----------
    data_dir : Path
        当前 PaperTrail 本地数据目录。
    """

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.path = data_dir / "knowledge_bases.sqlite3"
        with closing(self.connect()) as connection, connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS knowledge_bases (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS knowledge_base_papers (
                    knowledge_base_id TEXT NOT NULL,
                    paper_id TEXT NOT NULL,
                    added REAL NOT NULL,
                    PRIMARY KEY(knowledge_base_id, paper_id),
                    FOREIGN KEY(knowledge_base_id)
                        REFERENCES knowledge_bases(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS papers_by_knowledge_base
                ON knowledge_base_papers(knowledge_base_id, paper_id);
                CREATE TABLE IF NOT EXISTS knowledge_base_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
            """)
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute(
                "INSERT OR IGNORE INTO knowledge_bases(id,name,created) "
                "VALUES(?,?,?)",
                (DEFAULT_KNOWLEDGE_BASE_ID, "默认知识库", time.time()),
            )

    def connect(self) -> sqlite3.Connection:
        """创建带外键检查的短生命周期连接。"""
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def list(self, existing_papers: list[str] | None = None) -> list[dict[str, Any]]:
        """列出知识库，并将升级前或 CLI 新入库资料纳入默认库。"""
        if existing_papers is not None:
            with closing(self.connect()) as connection, connection:
                migrated = connection.execute(
                    "SELECT 1 FROM knowledge_base_meta WHERE key='legacy_imported'"
                ).fetchone()
                if not migrated:
                    connection.executemany(
                        "INSERT OR IGNORE INTO knowledge_base_papers "
                        "(knowledge_base_id,paper_id,added) "
                        "SELECT ?,?,? WHERE NOT EXISTS ("
                        "SELECT 1 FROM knowledge_base_papers WHERE paper_id=?)",
                        [
                            (
                                DEFAULT_KNOWLEDGE_BASE_ID,
                                paper_id,
                                time.time(),
                                paper_id,
                            )
                            for paper_id in existing_papers
                        ],
                    )
                    connection.execute(
                        "INSERT INTO knowledge_base_meta(key,value) "
                        "VALUES('legacy_imported','1')"
                    )
        with closing(self.connect()) as connection:
            rows = connection.execute(
                "SELECT b.id,b.name,b.created,COUNT(p.paper_id) AS paper_count "
                "FROM knowledge_bases b LEFT JOIN knowledge_base_papers p "
                "ON p.knowledge_base_id=b.id GROUP BY b.id ORDER BY "
                "CASE WHEN b.id=? THEN 0 ELSE 1 END,b.created DESC",
                (DEFAULT_KNOWLEDGE_BASE_ID,),
            ).fetchall()
        return [dict(row) for row in rows]

    def create(self, name: str) -> dict[str, Any]:
        """新建空知识库；同名库以独立 ID 区分。"""
        label = clean_collection_name(name)
        identifier = uuid.uuid4().hex[:24]
        with closing(self.connect()) as connection, connection:
            connection.execute(
                "INSERT INTO knowledge_bases VALUES(?,?,?)",
                (identifier, label, time.time()),
            )
        return next(item for item in self.list() if item["id"] == identifier)

    def paper_ids(self, identifier: str) -> list[str]:
        """返回指定知识库内可研究的文献 ID。"""
        with closing(self.connect()) as connection:
            exists = connection.execute(
                "SELECT 1 FROM knowledge_bases WHERE id=?", (identifier,)
            ).fetchone()
            if not exists:
                raise ValueError("未找到该知识库，请重新选择。")
            rows = connection.execute(
                "SELECT paper_id FROM knowledge_base_papers "
                "WHERE knowledge_base_id=? ORDER BY paper_id",
                (identifier,),
            ).fetchall()
        return [row[0] for row in rows]

    def add_papers(self, identifier: str, paper_ids: list[str]) -> None:
        """把已入索引的文献关联到知识库，不复制文献正文。"""
        if not paper_ids:
            return
        with closing(self.connect()) as connection, connection:
            exists = connection.execute(
                "SELECT 1 FROM knowledge_bases WHERE id=?", (identifier,)
            ).fetchone()
            if not exists:
                raise ValueError("目标知识库不存在，资料已完成索引但未分组。")
            connection.executemany(
                "INSERT OR IGNORE INTO knowledge_base_papers "
                "(knowledge_base_id,paper_id,added) VALUES(?,?,?)",
                [(identifier, paper_id, time.time()) for paper_id in set(paper_ids)],
            )

    def delete(self, identifier: str) -> dict[str, Any]:
        """移除知识库分组，并把独占成员转到默认库。"""
        if identifier == DEFAULT_KNOWLEDGE_BASE_ID:
            raise ValueError("默认知识库不能删除；可以清理或另建知识库。")
        with closing(self.connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            exists = connection.execute(
                "SELECT 1 FROM knowledge_bases WHERE id=?", (identifier,)
            ).fetchone()
            if not exists:
                raise ValueError("未找到要删除的知识库。")
            members = [
                row[0]
                for row in connection.execute(
                    "SELECT paper_id FROM knowledge_base_papers "
                    "WHERE knowledge_base_id=?",
                    (identifier,),
                )
            ]
            connection.executemany(
                "INSERT OR IGNORE INTO knowledge_base_papers "
                "(knowledge_base_id,paper_id,added) VALUES(?,?,?)",
                [
                    (DEFAULT_KNOWLEDGE_BASE_ID, paper_id, time.time())
                    for paper_id in members
                ],
            )
            connection.execute("DELETE FROM knowledge_bases WHERE id=?", (identifier,))
        return {"deleted_id": identifier, "preserved_papers": len(members)}
