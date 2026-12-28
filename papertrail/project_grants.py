"""按项目内实际依赖决定是否要在提交期间固定本机资料授权。"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path


def sensitive_inputs(
    db: sqlite3.Connection,
    versions: Iterable[tuple[str, int]],
    *,
    blocked_only: bool = False,
) -> bool:
    """沿目标版本的非移除关系和旧分支首版追查授权。

    Parameters
    ----------
    db
        项目事务的连接。条目编号在项目库内唯一。
    versions
        本次实际使用的条目与版本。使用冻结原文时还应传入首版。
    blocked_only
        为真时只检查无法核验或当前会话无权查看的上游，须先注册会话。

    Returns
    -------
    bool
        默认只读取授权标记，决定是否需要锁，不能代替锁内的会话核验。
    """
    roots = list(versions)
    if not roots:
        return False
    match = (
        "JOIN blocked_snapshots a ON a.item_id=u.id"
        if blocked_only
        else "JOIN snapshot_access a ON a.item_id=u.id WHERE a.grants<>'[]'"
    )
    # 同文修订只向前跳一版，避免把每对同文版本都作为递归边。
    return bool(
        db.execute(
            """WITH RECURSIVE upstream(id,v) AS (
                SELECT json_extract(value,'$[0]'),json_extract(value,'$[1]')
                FROM json_each(?)
                UNION SELECT l.source,l.source_v FROM upstream u JOIN claim_links l
                    ON l.target=u.id AND l.target_v=u.v WHERE l.relation<>'移除'
                UNION SELECT c.source,c.source_v FROM upstream u
                    JOIN detached_claim_copies c ON c.target=u.id AND c.target_v=u.v
                UNION SELECT p.item_id,1 FROM upstream u
                    JOIN item_snapshots s ON u.id=s.item_id
                    JOIN item_snapshots p ON p.item_id=substr(s.tool_call_id,6)
                    WHERE s.tool_call_id='copy:' || p.item_id
                UNION SELECT r.id,p.version FROM upstream u
                    JOIN item_revisions r ON r.id=u.id AND r.version=u.v
                    JOIN item_revisions p ON p.id=r.id AND p.version=(
                        SELECT max(version) FROM item_revisions
                        WHERE id=r.id AND version<r.version AND text=r.text)
            ) SELECT 1 FROM upstream u """
            + match
            + " LIMIT 1",
            (json.dumps(roots),),
        ).fetchone()
    )


@contextmanager
def hold_grants(data_dir: Path) -> Iterator[None]:
    """预留现有资料库的写锁。调用者需在锁内重新验证权限。

    Notes
    -----
    先取得项目写锁，再取得授权锁。用外层 ExitStack 持有本上下文直到项目
    提交或回滚。仅在加锁失败时转换报错，不掩盖项目写入或文件操作异常。
    资料库不写入数据，关闭连接即释放锁。
    """
    with ExitStack() as stack:
        try:
            uri = (data_dir / "user_memory.sqlite3").resolve().as_uri() + "?mode=rw"
            guard = stack.enter_context(
                closing(sqlite3.connect(uri, uri=True, timeout=1))
            )
            guard.execute("BEGIN IMMEDIATE")
        except (OSError, sqlite3.Error) as error:
            raise ValueError("资料授权暂时无法核验，请重新预览。") from error
        yield
