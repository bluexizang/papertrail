"""项目材料确认导出时，复核本会话仍有效的快照授权。"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from papertrail.project_grants import hold_grants
from papertrail.projects import register_snapshot_access


def export_grants(
    db: sqlite3.Connection, data_dir: Path, project: str, thread: str
) -> set[str]:
    """为本次查询绑定会话，并记下可用的授权快照，不读取任何快照正文。"""
    register_snapshot_access(db, data_dir, thread)
    return {
        row[0]
        for row in db.execute(
            """SELECT s.item_id FROM item_snapshots s
               JOIN snapshot_access a USING(item_id)
               WHERE s.project_id=? AND s.thread_id=? AND a.grants<>'[]'
                 AND snapshot_allowed(s.thread_id,a.grants)""",
            (project, thread),
        )
    }


@contextmanager
def confirm_grants(
    db: sqlite3.Connection, data_dir: Path, project: str, thread: str, used: set[str]
) -> Iterator[None]:
    """在已有的项目写事务内短暂阻止授权并发变更，复核后再写本机文件。

    Parameters
    ----------
    db, data_dir
        已固定项目内容的数据库连接及本地数据目录。
    project, thread, used
        项目、当前会话及生成材料时有效的授权快照编号。

    Notes
    -----
    仅在存在可用授权快照时打开已有资料库。不修改资料，锁一直保持到
    文件写入结束。授权库和导出文件并非同一事务，不能回收此前已有文件。
    """
    if not used:
        yield
        return
    with hold_grants(data_dir):
        if not used.issubset(export_grants(db, data_dir, project, thread)):
            raise ValueError("资料授权已变化，请重新预览。")
        yield
