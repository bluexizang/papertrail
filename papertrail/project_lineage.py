"""在本机重建判断正文的来源限制，按复制当时的版本追踪。"""

from __future__ import annotations

import sqlite3

# branch_origins 的版本会在合并和解冲突时前移。旧库使用分叉时点恢复
# 最初的复制对。合并只能采用写入父版本时分支中最新的同文版本，且不能
# 晚于最后一次合并。旧库没有逐次合并凭据，只按符合这些条件的记录保守复核。
_LEGACY_PAIRS = """
WITH events AS (
    SELECT id,project_id,version,
           row_number() OVER (PARTITION BY project_id ORDER BY rowid) AS seq
    FROM item_revisions
), initial AS (
    SELECT o.child,o.parent,max(e.version) AS parent_v
    FROM branch_origins o JOIN project_branches b USING(branch_id)
    JOIN events e ON e.id=o.parent AND e.project_id=b.parent_id AND e.seq<=b.through
    GROUP BY o.child,o.parent
)
SELECT p.id,p.version,c.id,c.version
FROM initial i JOIN item_revisions p ON p.id=i.parent AND p.version=i.parent_v
JOIN item_revisions c ON c.id=i.child AND c.version=(
    SELECT min(r.version) FROM item_revisions r WHERE r.id=i.child AND r.text=p.text
)
WHERE p.rowid<c.rowid AND c.text=p.text
UNION
SELECT c.id,c.version,p.id,p.version
FROM branch_origins o JOIN project_branches b USING(branch_id)
JOIN item_revisions p ON p.id=o.parent AND p.version<=o.parent_version
                        AND p.project_id=b.parent_id
JOIN item_revisions c ON c.id=o.child AND c.version<=o.child_version
                        AND c.project_id=b.branch_id
WHERE p.text=c.text AND p.rowid>c.rowid AND NOT EXISTS (
    SELECT 1 FROM item_revisions n WHERE n.id=c.id AND n.version>c.version
        AND n.rowid<p.rowid
)
"""

# roots 沿冻结快照找到原件，使同一份人工摘录经多次分叉仍属人工来源。
# linked 只看当前指定版本的实际关系。required 额外沿同文后续修订、复制和
# 下游判断传播原有义务。两者取差集，解除后重新核准同一有效来源可恢复。
# UNION 对 (条目, 版本, 来源) 去重，避免菱形依赖或旧库环无限展开。
# 同一条目、同一正文只连到下次出现的版本。递归仍可到达全部后继，
# 包括恢复旧正文的修订，避免为每一对同文版本重复生成边。
_DETACHED = """
WITH RECURSIVE roots(id,origin) AS (
    SELECT s.item_id,s.item_id FROM item_snapshots s
    WHERE s.tool_call_id NOT IN ('manual-excerpt','manual-transfer')
      AND NOT EXISTS (
          SELECT 1 FROM item_snapshots p
          WHERE s.tool_call_id='copy:' || p.item_id
                AND p.item_id=substr(s.tool_call_id,6)
                AND s.turn_id=p.turn_id AND s.scope_id=p.scope_id
                AND s.source_json=p.source_json
      )
    UNION
    SELECT c.item_id,r.origin FROM roots r
    JOIN item_snapshots p ON p.item_id=r.id
    JOIN item_snapshots c ON c.tool_call_id='copy:' || p.item_id
        AND c.turn_id=p.turn_id AND c.scope_id=p.scope_id
        AND c.source_json=p.source_json
),
linked(id,version,origin) AS (
    SELECT r.id,r.version,s.origin FROM roots s JOIN item_revisions r ON r.id=s.id
    UNION
    SELECT l.target,l.target_v,p.origin FROM linked p JOIN claim_links l
        ON l.source=p.id AND l.source_v=p.version AND l.relation<>'移除'
),
successors(id,version,next_v) AS (
    SELECT id,version,lead(version) OVER (PARTITION BY id,text ORDER BY version)
    FROM item_revisions
),
required(id,version,origin) AS (
    SELECT id,version,origin FROM linked
    UNION
    SELECT r.id,r.next_v,x.origin FROM required x JOIN successors r
        ON r.id=x.id AND r.version=x.version WHERE r.next_v IS NOT NULL
    UNION
    SELECT c.target,c.target_v,x.origin FROM required x JOIN detached_claim_copies c
        ON c.source=x.id AND c.source_v=x.version
    UNION
    SELECT l.target,l.target_v,x.origin FROM required x JOIN claim_links l
        ON l.source=x.id AND l.source_v=x.version AND l.relation<>'移除'
)
SELECT DISTINCT i.project_id,x.id,x.version FROM required x
JOIN research_items i ON i.id=x.id
WHERE NOT EXISTS (
    SELECT 1 FROM linked kept WHERE kept.id=x.id AND kept.version=x.version
        AND kept.origin=x.origin
)
"""

_CURRENT = """
SELECT d.project_id,d.id FROM detached_claim_revisions d
WHERE NOT EXISTS (
    SELECT 1 FROM item_revisions newer WHERE newer.id=d.id AND newer.version>d.version
)
"""

# 复制记录只保留同一项目库内的编号和版本。快照、授权或正文不进入映射表。
DETACHED_SCHEMA = f"""
CREATE INDEX IF NOT EXISTS snapshot_copy_lookup
    ON item_snapshots(tool_call_id,turn_id,scope_id);
CREATE TABLE IF NOT EXISTS detached_claim_copies (
    source TEXT NOT NULL, source_v INTEGER NOT NULL,
    target TEXT NOT NULL, target_v INTEGER NOT NULL,
    PRIMARY KEY(source,source_v,target,target_v),
    FOREIGN KEY (source,source_v) REFERENCES item_revisions(id,version),
    FOREIGN KEY (target,target_v) REFERENCES item_revisions(id,version)
);
CREATE VIEW IF NOT EXISTS detached_claim_revisions AS {_DETACHED};
CREATE VIEW IF NOT EXISTS detached_claims AS {_CURRENT};
"""
MIGRATE_COPIES = f"INSERT OR IGNORE INTO detached_claim_copies {_LEGACY_PAIRS};"


def legacy_guard(db: sqlite3.Connection) -> None:
    """对旧库按需安装连接私有视图，不需先运行项目命令或写入旧库。

    Parameters
    ----------
    db : sqlite3.Connection
        已启动只读事务、注册当前会话授权函数的项目连接。
    """
    row = db.execute(
        "SELECT sql FROM main.sqlite_master WHERE type='view' AND name='pending_claims'"
    ).fetchone()
    if not row or "detached_claims" in row[0]:
        return
    if not db.execute(
        "SELECT 1 FROM main.sqlite_master WHERE name='detached_claim_copies'"
    ).fetchone():
        branched = db.execute(
            "SELECT count(*) FROM main.sqlite_master WHERE type='table' "
            "AND name IN ('branch_origins','project_branches')"
        ).fetchone()[0]
        pairs = _LEGACY_PAIRS if branched == 2 else "SELECT NULL,0,NULL,0 WHERE 0"
        db.execute(
            "CREATE TEMP VIEW detached_claim_copies"
            "(source,source_v,target,target_v) AS "
            + pairs
        )
    db.execute("CREATE TEMP VIEW detached_claim_revisions AS " + _DETACHED)
    db.execute("CREATE TEMP VIEW detached_claims AS " + _CURRENT)
    missing = ""
    if "blocked_snapshots" not in row[0]:
        missing = (
            "UNION SELECT project_id,item_id FROM main.item_snapshots "
            "WHERE tool_call_id<>'manual-excerpt'"
        )
    db.execute(
        f"""CREATE TEMP VIEW pending_claims AS
        WITH RECURSIVE affected(project_id,id) AS (
            SELECT project_id,id FROM detached_claims
            {missing}
            UNION
            SELECT l.project_id,l.target FROM main.current_claim_links l
            JOIN affected a ON l.project_id=a.project_id AND l.source=a.id
        )
        SELECT project_id,id FROM main.pending_claims
        UNION SELECT project_id,id FROM affected"""
    )
