"""递归扫描知识库文件夹，持久化逐文件同步结果和当前资料范围。"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import stat
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Callable

from papertrail.config import Settings
from papertrail.library import PaperLibrary

SUFFIXES = {".pdf", ".md", ".txt"}
IGNORED = {".git", ".runtime", ".venv", "venv", "node_modules", "__pycache__"}


class FolderLibrary:
    """记录文件夹与当前文件版本，删除源文件时保留历史副本。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.database = settings.data_dir / "folders.sqlite3"
        with closing(self.connect()) as connection, connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS folders (
                    id TEXT PRIMARY KEY, path TEXT NOT NULL, updated REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS files (
                    folder_id TEXT NOT NULL, relative_path TEXT NOT NULL,
                    paper_id TEXT, status TEXT NOT NULL, error TEXT, seen TEXT,
                    PRIMARY KEY(folder_id, relative_path)
                );
            """)

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database, timeout=15)
        connection.row_factory = sqlite3.Row
        return connection

    def list(self) -> list[dict[str, Any]]:
        """返回知识库及逐文件状态，供界面显示和限定检索。"""
        with closing(self.connect()) as connection:
            result = [
                dict(row)
                for row in connection.execute(
                    "SELECT * FROM folders ORDER BY updated DESC"
                )
            ]
            for folder in result:
                folder["files"] = [
                    dict(row)
                    for row in connection.execute(
                        "SELECT relative_path, paper_id, status, error FROM files "
                        "WHERE folder_id=? ORDER BY relative_path",
                        (folder["id"],),
                    )
                ]
                folder["paper_ids"] = list(
                    dict.fromkeys(
                        item["paper_id"]
                        for item in folder["files"]
                        if item["status"] == "indexed" and item["paper_id"]
                    )
                )
        return result

    def current_ids(self, folder_id: str) -> list[str]:
        """返回指定文件夹目前可用的资料，避免越界读取其他知识库。"""
        for folder in self.list():
            if folder["id"] == folder_id:
                return folder["paper_ids"]
        raise ValueError("未找到该知识库文件夹。")

    def sync(
        self,
        directory: str,
        keyword_only: bool = False,
        progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """扫描用户选择的目录并增量入库，单个失败不阻断其余文件。

        Parameters
        ----------
        directory : str
            用户明确选择的本地文件夹。
        keyword_only : bool
            是否只建立关键词索引。
        progress : callable | None
            每个文件提交后的进度回调。

        Returns
        -------
        dict
            新增、复用、失败和缺失文件统计及详细状态。
        """
        root = Path(directory).expanduser().resolve()
        if not root.is_dir():
            raise ValueError("知识库文件夹不存在。")
        paths = []
        for parent, directories, names in os.walk(root, followlinks=False):
            directories[:] = [
                name
                for name in sorted(directories)
                if name not in IGNORED
                and not name.startswith(".")
                and not (Path(parent) / name).is_symlink()
                and not (
                    getattr(
                        (Path(parent) / name).stat(follow_symlinks=False),
                        "st_file_attributes",
                        0,
                    )
                    & stat.FILE_ATTRIBUTE_REPARSE_POINT
                )
                and (Path(parent) / name).resolve().is_relative_to(root)
            ]
            for name in sorted(names):
                path = Path(parent) / name
                if path.suffix.lower() in SUFFIXES and not path.is_symlink():
                    if path.resolve().is_relative_to(root):
                        paths.append(path)
                        if len(paths) > 500:
                            raise ValueError(
                                "单个知识库最多 500 个支持文件，请选择子文件夹。"
                            )
        folder_id = hashlib.sha256(str(root).casefold().encode()).hexdigest()[:24]
        if not paths and not any(item["id"] == folder_id for item in self.list()):
            raise ValueError("文件夹内没有 PDF、Markdown 或 TXT 文件。")
        revision = str(time.time_ns())
        with closing(self.connect()) as connection, connection:
            connection.execute(
                "INSERT OR REPLACE INTO folders VALUES (?, ?, ?)",
                (folder_id, str(root), time.time()),
            )
        library = PaperLibrary(self.settings)
        counts = {"indexed": 0, "reused": 0, "failed": 0}
        try:
            for number, path in enumerate(paths, 1):
                relative = str(path.relative_to(root))
                try:
                    result = library.ingest(
                        path, keyword_only, fallback_title=path.stem
                    )
                    paper_id, status, error = result["paper_id"], "indexed", None
                    counts[
                        "reused" if result["status"] == "already_indexed" else "indexed"
                    ] += 1
                except Exception as failure:
                    from papertrail.errors import error_summary

                    paper_id, status = None, "failed"
                    error = error_summary(
                        failure,
                        (
                            self.settings.deepseek_api_key,
                            self.settings.embedding_api_key,
                        ),
                    )[:500]
                    counts["failed"] += 1
                with closing(self.connect()) as connection, connection:
                    connection.execute(
                        "INSERT OR REPLACE INTO files VALUES (?, ?, ?, ?, ?, ?)",
                        (folder_id, relative, paper_id, status, error, revision),
                    )
                if progress:
                    progress(
                        {
                            "node": "folder",
                            "status": "running",
                            "current": number,
                            "total": len(paths),
                            "message": relative,
                            "file_status": status,
                        }
                    )
            with closing(self.connect()) as connection, connection:
                connection.execute(
                    "UPDATE files SET status='missing' WHERE folder_id=? AND seen<>?",
                    (folder_id, revision),
                )
        finally:
            library.close()
        folder = next(item for item in self.list() if item["id"] == folder_id)
        return {
            "folder_id": folder_id,
            "path": str(root),
            "total": len(paths),
            **counts,
            "files": folder["files"],
            "notice": "源文件缺失时保留历史副本，但不参与该文件夹当前检索。",
        }
