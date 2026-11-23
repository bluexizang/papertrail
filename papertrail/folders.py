"""递归扫描知识库文件夹，持久化逐文件同步结果和当前资料范围。"""

from __future__ import annotations

import hashlib
import os
import shutil
import sqlite3
import stat
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any, Callable

from papertrail.config import Settings
from papertrail.library import PaperLibrary
from papertrail.uploads import clean_collection_name, validated_files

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
                    id TEXT PRIMARY KEY, path TEXT NOT NULL, updated REAL NOT NULL,
                    name TEXT, source_kind TEXT NOT NULL DEFAULT 'linked'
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
                folder["name"] = folder["name"] or Path(folder["path"]).name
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

    def get(self, folder_id: str) -> dict[str, Any]:
        """读取一个引用库的元数据和当前资料范围。"""
        for folder in self.list():
            if folder["id"] == folder_id:
                return folder
        raise ValueError("未找到该 RAG 引用库。")

    def create_collection(self, name: str) -> dict[str, Any]:
        """创建可追加桌面文件的独立 RAG 引用库。

        Parameters
        ----------
        name : str
            用户可读名称，内部存储目录使用独立随机标识。

        Returns
        -------
        dict
            空引用库的元数据；不同库可以有相同名称。
        """
        name = clean_collection_name(name)
        root = (self.settings.data_dir / "collections" / uuid.uuid4().hex).resolve()
        root.mkdir(parents=True)
        identifier = hashlib.sha256(str(root).casefold().encode()).hexdigest()[:24]
        with closing(self.connect()) as connection, connection:
            connection.execute(
                "INSERT INTO folders(id, path, updated, name, source_kind) "
                "VALUES (?, ?, ?, ?, 'managed')",
                (identifier, str(root), time.time(), name),
            )
        return self.get(identifier)

    def collection_target(self, folder_id: str) -> Path:
        """只允许追加到应用管理的引用库，不写入用户关联的原始目录。"""
        folder = self.get(folder_id)
        root = Path(folder["path"]).resolve()
        collections = (self.settings.data_dir / "collections").resolve()
        if (
            folder["source_kind"] != "managed"
            or root.parent != collections
            or Path(folder["path"]).is_symlink()
            or not root.is_dir()
        ):
            raise ValueError("只能向应用管理的 RAG 引用库追加文件。")
        return root

    def import_files(
        self,
        paths: list[str],
        folder_id: str,
        keyword_only: bool = False,
        progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """在串行工作线程中复制桌面选择的文件并同步引用库。

        Parameters
        ----------
        paths : list[str]
            用户选择的原始文件路径，单次最多 50 份。
        folder_id : str
            应用管理的目标引用库。
        keyword_only : bool
            是否只建立关键词索引。
        progress : callable | None
            逐文件索引进度回调。

        Returns
        -------
        dict
            当前引用库的索引统计与逐文件状态。
        """
        sources = validated_files(paths)
        root = self.collection_target(folder_id)
        incoming = {path.name.casefold() for path in sources}
        existing = {
            path.relative_to(root).as_posix().casefold()
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in SUFFIXES
        }
        if len(existing | incoming) > 500:
            raise ValueError("单个 RAG 引用库最多 500 份文件。")
        for source in sources:
            destination = root / source.name
            if (
                not destination.resolve().is_relative_to(root)
                or source == destination.resolve()
                or destination.is_dir()
            ):
                raise ValueError("目标文件与已有目录结构冲突或指向原文件。")
        for source in sources:
            destination = root / source.name
            temporary = root / (".import-" + uuid.uuid4().hex)
            try:
                shutil.copyfile(source, temporary)
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        return self.sync(str(root), keyword_only, progress)

    def current_ids(self, folder_id: str) -> list[str]:
        """返回指定文件夹目前可用的资料，避免越界读取其他知识库。"""
        for folder in self.list():
            if folder["id"] == folder_id:
                return folder["paper_ids"]
        raise ValueError("未找到该知识库文件夹。")

    def delete_collection(self, folder_id: str) -> dict[str, Any]:
        """删除 RAG 检索范围；关联目录原件与全局知识索引保留。

        Parameters
        ----------
        folder_id : str
            RAG 范围的稳定 ID。

        Returns
        -------
        dict[str, Any]
            删除的范围及其来源类型。
        """
        folder = self.get(folder_id)
        if folder["source_kind"] == "managed":
            root = self.collection_target(folder_id)
            collections = (self.settings.data_dir / "collections").resolve()
            if root.parent != collections:
                raise ValueError("拒绝删除 RAG 库之外的目录。")
            shutil.rmtree(root)
        with closing(self.connect()) as connection, connection:
            connection.execute("DELETE FROM files WHERE folder_id=?", (folder_id,))
            connection.execute("DELETE FROM folders WHERE id=?", (folder_id,))
        return {
            "deleted_id": folder_id,
            "source_kind": folder["source_kind"],
            "preserved_papers": len(folder["paper_ids"]),
            "source_preserved": folder["source_kind"] == "linked",
        }

    def sync(
        self,
        directory: str,
        keyword_only: bool = False,
        progress: Callable[[dict[str, Any]], None] | None = None,
        max_files: int = 500,
        name: str | None = None,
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
        max_files : int
            本次扫描文件上限；桌面新建文件夹引用库时为 50。
        name : str | None
            可选引用库显示名称，不影响文件夹身份。

        Returns
        -------
        dict
            新增、复用、失败和缺失文件统计及详细状态。
        """
        root = Path(directory).expanduser().resolve()
        if not root.is_dir():
            raise ValueError("知识库文件夹不存在。")
        if not 1 <= max_files <= 500:
            raise ValueError("文件夹扫描上限必须为 1 到 500。")
        if name is not None:
            name = clean_collection_name(name)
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
            for filename in sorted(names):
                path = Path(parent) / filename
                if path.suffix.lower() in SUFFIXES and not path.is_symlink():
                    if path.resolve().is_relative_to(root):
                        paths.append(path)
                        if len(paths) > max_files:
                            raise ValueError(
                                f"本次最多导入 {max_files} 份支持文件，请选择子文件夹。"
                            )
        folder_id = hashlib.sha256(str(root).casefold().encode()).hexdigest()[:24]
        if not paths and not any(item["id"] == folder_id for item in self.list()):
            raise ValueError("文件夹内没有 PDF、Markdown 或 TXT 文件。")
        revision = str(time.time_ns())
        with closing(self.connect()) as connection, connection:
            connection.execute(
                "INSERT INTO folders(id, path, updated) VALUES (?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET updated=excluded.updated",
                (folder_id, str(root), time.time()),
            )
            if name is not None:
                connection.execute(
                    "UPDATE folders SET name=? WHERE id=?", (name, folder_id)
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
