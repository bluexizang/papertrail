"""统一本地 SQLite 连接配置与基础并发约定。"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path


def open_sqlite(
    path: Path,
    *,
    timeout: float = 15.0,
    row_factory: bool = True,
    foreign_keys: bool = False,
    wal: bool = False,
) -> sqlite3.Connection:
    """打开本地 SQLite 连接并统一超时、行映射、外键与 WAL 配置。

    Parameters
    ----------
    path : pathlib.Path
        SQLite 数据库文件路径。
    timeout : float, default=15.0
        锁等待超时时间（秒），同时用于 ``busy_timeout``。
    row_factory : bool, default=True
        为 True 时启用 ``sqlite3.Row`` 以支持按列名访问。
    foreign_keys : bool, default=False
        为 True 时启用 ``PRAGMA foreign_keys=ON``。
    wal : bool, default=False
        仅业务库初始化时请求 WAL。其他连接沿用现有日志模式与默认同步策略。

    Returns
    -------
    sqlite3.Connection
        已配置好的短生命周期数据库连接；调用方负责关闭。
    """
    connection = sqlite3.connect(path, timeout=timeout)
    try:
        if row_factory:
            connection.row_factory = sqlite3.Row
        if foreign_keys:
            connection.execute("PRAGMA foreign_keys=ON")
        if wal:
            _enable_wal(connection, timeout)
        return connection
    except BaseException:
        connection.close()
        raise


def _enable_wal(connection: sqlite3.Connection, timeout: float) -> None:
    """首次切换日志模式遇到锁升级冲突时限时重试，其他错误直接抛出。"""
    deadline = time.monotonic() + timeout
    delay = 0.005
    connection.execute("PRAGMA busy_timeout=0")
    try:
        while True:
            try:
                mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
                if mode != "wal":
                    mode = connection.execute("PRAGMA journal_mode=WAL").fetchone()[0]
                if mode != "wal":
                    raise sqlite3.OperationalError("数据库不支持 WAL 模式")
                return
            except sqlite3.OperationalError as error:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or "locked" not in str(error).lower():
                    raise
                time.sleep(min(delay, remaining))
                delay = min(delay * 2, 0.1)
    finally:
        connection.execute(f"PRAGMA busy_timeout={max(0, int(timeout * 1000))}")
