"""本地研究项目、会话归属和追加式研究记录。"""

from __future__ import annotations

import json
import secrets
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from typing import Any

from papertrail.project_display import blocked_versions, hide_entry, other_session_items
from papertrail.project_grants import hold_grants, sensitive_inputs
from papertrail.project_lineage import DETACHED_SCHEMA, MIGRATE_COPIES
from papertrail.storage import open_sqlite
from papertrail.user_memory import profile_snapshot

CAPTURE_REASON = "首版输入版本自动记录，仅用于失效追踪，不代表证据支持。"

NOTE_KINDS = {
    "question": "问题",
    "decision": "决策",
    "failure": "失败",
    "goal": "目标",
    "constraint": "约束",
    "progress": "进度",
    "experiment": "实验",
}
ITEM_KINDS = (*NOTE_KINDS, "hypothesis", "finding")

_SCHEMA = (
    """
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS project_threads (
    thread_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id),
    UNIQUE (project_id, thread_id)
);
CREATE TABLE IF NOT EXISTS matrix_cache (
    project_id TEXT NOT NULL REFERENCES projects(id),
    paper_id TEXT NOT NULL,
    field TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    result TEXT NOT NULL,
    digest TEXT NOT NULL,
    PRIMARY KEY (project_id, paper_id, field)
);
CREATE TABLE IF NOT EXISTS matrix_edits (
    project_id TEXT NOT NULL,
    paper_id TEXT NOT NULL,
    field TEXT NOT NULL,
    version INTEGER NOT NULL CHECK(version > 0),
    thread_id TEXT NOT NULL,
    source_hash TEXT NOT NULL,
    value TEXT NOT NULL,
    reason TEXT NOT NULL,
    citation TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (project_id, paper_id, field, version),
    FOREIGN KEY (project_id, thread_id)
        REFERENCES project_threads(project_id, thread_id)
);
CREATE TABLE IF NOT EXISTS research_items (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id),
    kind TEXT NOT NULL,
    UNIQUE (project_id, id)
);
CREATE TABLE IF NOT EXISTS item_revisions (
    project_id TEXT NOT NULL,
    id TEXT NOT NULL,
    version INTEGER NOT NULL CHECK(version > 0),
    text TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id, version),
    FOREIGN KEY (project_id, id) REFERENCES research_items(project_id, id),
    FOREIGN KEY (project_id, thread_id)
        REFERENCES project_threads(project_id, thread_id)
);
CREATE TABLE IF NOT EXISTS retired_notes (
    item_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    project_id TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (item_id,version),
    FOREIGN KEY (project_id,item_id) REFERENCES research_items(project_id,id),
    FOREIGN KEY (item_id,version) REFERENCES item_revisions(id,version),
    FOREIGN KEY (project_id,thread_id) REFERENCES project_threads(project_id,thread_id)
);
CREATE TABLE IF NOT EXISTS learning_marks (
    project_id TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('待学习','待复习','已掌握')),
    PRIMARY KEY (thread_id, item_id),
    FOREIGN KEY (project_id, item_id) REFERENCES research_items(project_id, id),
    FOREIGN KEY (item_id, version) REFERENCES item_revisions(id, version),
    FOREIGN KEY (project_id, thread_id)
        REFERENCES project_threads(project_id, thread_id)
);
CREATE TABLE IF NOT EXISTS item_snapshots (
    item_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    scope_id TEXT NOT NULL,
    turn_id TEXT NOT NULL,
    tool_call_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK(kind IN ('hypothesis', 'finding')),
    source_index INTEGER NOT NULL CHECK(source_index > 0),
    source_json TEXT NOT NULL,
    UNIQUE (project_id, thread_id, scope_id, turn_id, tool_call_id, kind, source_index),
    FOREIGN KEY (project_id, item_id) REFERENCES research_items(project_id, id),
    FOREIGN KEY (project_id, thread_id)
        REFERENCES project_threads(project_id, thread_id)
);
CREATE TABLE IF NOT EXISTS experiment_snapshots (
    project_id TEXT NOT NULL,
    item_id TEXT PRIMARY KEY,
    version INTEGER NOT NULL,
    path_hash TEXT NOT NULL,
    line INTEGER NOT NULL CHECK(line > 0),
    source_json TEXT NOT NULL,
    FOREIGN KEY (project_id, item_id) REFERENCES research_items(project_id, id),
    FOREIGN KEY (item_id, version) REFERENCES item_revisions(id, version)
);
CREATE INDEX IF NOT EXISTS experiment_snapshots_by_path
ON experiment_snapshots(project_id, path_hash);
CREATE TABLE IF NOT EXISTS source_invalidations (
    project_id TEXT NOT NULL,
    item_id TEXT PRIMARY KEY,
    version INTEGER NOT NULL,
    FOREIGN KEY (project_id, item_id) REFERENCES research_items(project_id, id),
    FOREIGN KEY (item_id, version) REFERENCES item_revisions(id, version)
);
CREATE TABLE IF NOT EXISTS finding_reviews (
    seq INTEGER PRIMARY KEY,
    project_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    thread_id TEXT NOT NULL,
    verdict TEXT NOT NULL CHECK(verdict IN ('支持','反驳','证据不足')),
    reason TEXT NOT NULL,
    token TEXT NOT NULL UNIQUE,
    snapshot_hash TEXT NOT NULL,
    index_state TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (project_id, item_id) REFERENCES research_items(project_id, id),
    FOREIGN KEY (item_id, version) REFERENCES item_revisions(id, version),
    FOREIGN KEY (project_id, thread_id)
        REFERENCES project_threads(project_id, thread_id)
);
CREATE INDEX IF NOT EXISTS finding_reviews_item ON finding_reviews(item_id, seq);
CREATE TABLE IF NOT EXISTS claim_links (
    project_id TEXT NOT NULL, target TEXT NOT NULL, target_v INTEGER NOT NULL,
    source TEXT NOT NULL, source_v INTEGER NOT NULL,
    relation TEXT NOT NULL CHECK(relation IN ('支持','反驳','限定','移除')),
    reason TEXT NOT NULL, review_seq INTEGER NOT NULL,
    copied INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (target,target_v,source),
    CHECK(target <> source),
    FOREIGN KEY (project_id,target) REFERENCES research_items(project_id,id),
    FOREIGN KEY (project_id,source) REFERENCES research_items(project_id,id),
    FOREIGN KEY (target,target_v) REFERENCES item_revisions(id,version),
    FOREIGN KEY (source,source_v) REFERENCES item_revisions(id,version)
);
CREATE INDEX IF NOT EXISTS claim_links_by_source ON claim_links(source,source_v);
CREATE VIEW IF NOT EXISTS current_claim_links AS
SELECT l.*,
    CASE WHEN l.copied THEN '跨分支待确认'
         WHEN EXISTS (SELECT 1 FROM item_revisions r
                      WHERE r.id=l.source AND r.version>l.source_v) THEN '来源已修订'
         WHEN EXISTS (SELECT 1 FROM retired_notes t
                      WHERE t.item_id=l.source AND t.version=l.source_v)
              THEN '来源已停用'
         WHEN EXISTS (SELECT 1 FROM finding_reviews f WHERE f.item_id=l.source
                      AND f.seq>l.review_seq) THEN '复核意见已更新'
    END AS problem
FROM claim_links l
WHERE l.relation <> '移除' AND NOT EXISTS (
    SELECT 1 FROM item_revisions r WHERE r.id=l.target AND r.version>l.target_v
);
CREATE TABLE IF NOT EXISTS snapshot_access (
    item_id TEXT PRIMARY KEY REFERENCES item_snapshots(item_id),
    grants TEXT NOT NULL
);
CREATE VIEW IF NOT EXISTS blocked_snapshots AS
SELECT s.project_id,s.item_id,
    CASE WHEN a.item_id IS NULL THEN '旧版或跨分支输入无法核验'
         ELSE '原会话资料授权已变化或不可用' END AS reason
FROM item_snapshots s LEFT JOIN snapshot_access a USING(item_id)
WHERE (a.item_id IS NULL AND s.tool_call_id <> 'manual-excerpt')
   OR (a.grants <> '[]' AND NOT snapshot_allowed(s.thread_id,a.grants));
"""
    + DETACHED_SCHEMA
    + """
CREATE VIEW IF NOT EXISTS pending_claims AS
WITH RECURSIVE affected(project_id,id) AS (
    SELECT project_id,target FROM current_claim_links WHERE problem IS NOT NULL
    UNION SELECT project_id,item_id FROM blocked_snapshots
    UNION SELECT project_id,id FROM detached_claims
    UNION
    SELECT l.project_id,l.target FROM current_claim_links l
    JOIN affected a ON a.id=l.source AND a.project_id=l.project_id
)
SELECT project_id,id FROM affected;
CREATE TABLE IF NOT EXISTS project_branches (
    branch_id TEXT PRIMARY KEY REFERENCES projects(id),
    parent_id TEXT NOT NULL REFERENCES projects(id),
    through INTEGER NOT NULL CHECK(through > 0)
);
CREATE TABLE IF NOT EXISTS branch_origins (
    branch_id TEXT NOT NULL REFERENCES project_branches(branch_id),
    child TEXT PRIMARY KEY REFERENCES research_items(id),
    parent TEXT NOT NULL REFERENCES research_items(id),
    child_version INTEGER NOT NULL,
    parent_version INTEGER NOT NULL,
    UNIQUE (branch_id, parent)
);
CREATE TABLE IF NOT EXISTS project_column_aliases (
    project_id TEXT NOT NULL REFERENCES projects(id),
    original TEXT NOT NULL CHECK(length(original) BETWEEN 1 AND 60),
    target TEXT NOT NULL CHECK(length(target) BETWEEN 1 AND 60),
    PRIMARY KEY (project_id, original),
    CHECK(original <> target)
);
CREATE TABLE IF NOT EXISTS question_watches (
    project_id TEXT NOT NULL,
    item_id TEXT PRIMARY KEY,
    version INTEGER NOT NULL,
    field TEXT NOT NULL,
    keyword TEXT NOT NULL,
    FOREIGN KEY (project_id, item_id) REFERENCES research_items(project_id, id)
);
CREATE TABLE IF NOT EXISTS watch_scans (
    item_id TEXT NOT NULL REFERENCES question_watches(item_id) ON DELETE CASCADE,
    thread_id TEXT NOT NULL REFERENCES project_threads(thread_id),
    fingerprints TEXT NOT NULL,
    PRIMARY KEY (item_id, thread_id)
);
COMMIT;
"""
)

_READ = """
SELECT i.id, i.kind, r.text, r.version, r.thread_id, r.created_at
FROM research_items AS i JOIN item_revisions AS r USING (project_id, id)
WHERE i.project_id = ?
"""


def _clean(value: str, label: str, limit: int) -> str:
    """验证名称或正文并去除首尾空白。"""
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= limit:
        raise ValueError(f"{label}长度应为 1–{limit} 个字符。")
    return value.strip()


def register_snapshot_access(
    db: sqlite3.Connection, data_dir: Path, thread: str | None = None
) -> None:
    """在本次项目事务中复核原会话授权，构造模型输入时限制为同一会话。"""
    cache: dict[str, set[str]] = {}

    def allowed(origin: str, grants: str) -> bool:
        """授权摘要和字段版本均须有效，损坏的记录保守降级。"""
        if thread is not None and origin != thread:
            return False
        if origin not in cache:
            cache[origin] = set(profile_snapshot(data_dir, origin)[1])
        try:
            required = json.loads(grants)
            return (
                isinstance(required, list)
                and bool(required)
                and all(key in cache[origin] for key in required)
            )
        except (ValueError, TypeError, RecursionError):
            return False

    db.create_function("snapshot_allowed", 2, allowed)


class ProjectStore:
    """通过独立 SQLite 文件保存项目及其跨会话研究记录。

    Parameters
    ----------
    path : Path
        项目数据库文件路径，父目录不存在时自动创建。

    Notes
    -----
    写操作先取得 SQLite 写锁，绑定检查、版本比较和追加在同一事务完成。
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(open_sqlite(path, wal=True, foreign_keys=True)) as db:
            prior = db.execute(
                "SELECT sql FROM sqlite_master "
                "WHERE type='view' AND name='pending_claims'"
            ).fetchone()
            schema = _SCHEMA
            revisions = db.execute(
                "SELECT sql FROM sqlite_master "
                "WHERE type='view' AND name='detached_claim_revisions'"
            ).fetchone()
            if revisions and "r.version>x.version AND r.text=old.text" in revisions[0]:
                # 仅替换枚举全部同文后继的旧视图，不重建复制映射。
                schema = schema.replace(
                    "BEGIN IMMEDIATE;",
                    "BEGIN IMMEDIATE; DROP VIEW IF EXISTS detached_claim_revisions;",
                )
            if prior and "detached_claims" not in prior[0]:
                # 升级视图与补登记旧分支映射同一事务完成，不改历史正文与修订。
                schema = schema.replace(
                    "BEGIN IMMEDIATE;",
                    "BEGIN IMMEDIATE; DROP VIEW IF EXISTS pending_claims;",
                ).replace("COMMIT;", MIGRATE_COPIES + "COMMIT;")
            db.executescript(schema)

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        """为一次操作打开短连接，异常时回滚。"""
        with closing(open_sqlite(self.path, foreign_keys=True)) as db, db:
            register_snapshot_access(db, self.path.parent)
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db

    def _guard_inputs(
        self,
        guards: ExitStack,
        db: sqlite3.Connection,
        thread: str,
        versions: Iterable[tuple[str, int]],
        *,
        new_profile: bool = False,
    ) -> None:
        """固定本次写入依赖的授权，再为随后核验清空连接上的旧授权缓存。

        Parameters
        ----------
        guards
            在项目写事务之前进入的上下文栈，项目提交或回滚后才会释放。
        db, thread, versions
            项目写连接、已绑定的会话和输入的具体版本。
        new_profile
            新回答使用了个人资料，尚无可供追溯的快照。
        """
        if new_profile or sensitive_inputs(db, versions):
            guards.enter_context(hold_grants(self.path.parent))
        register_snapshot_access(db, self.path.parent, thread)

    @staticmethod
    def _check_project(db: sqlite3.Connection, project_id: str) -> None:
        """检查项目，区分不存在与尚无条目。"""
        row = db.execute("SELECT 1 FROM projects WHERE id=?", (project_id,)).fetchone()
        if row is None:
            raise ValueError("研究项目不存在。")

    @staticmethod
    def _check_binding(db: sqlite3.Connection, project_id: str, thread_id: str) -> None:
        """仅允许已绑定到指定项目的会话写入。"""
        if not db.execute(
            "SELECT 1 FROM project_threads WHERE project_id=? AND thread_id=?",
            (project_id, thread_id),
        ).fetchone():
            raise ValueError("当前会话未绑定到该研究项目。")

    def create(self, name: str, *, thread_id: str | None = None) -> dict[str, str]:
        """创建项目，可选择在同一事务中绑定会话。

        Parameters
        ----------
        name : str
            项目名称。
        thread_id : str, optional
            需绑定的会话编号。已有其他归属时整笔创建回滚。
        """
        name = _clean(name, "项目名", 100)
        with self._transaction(write=True) as db:
            identifier = secrets.token_hex(6)
            if not db.execute(
                "INSERT INTO projects(id, name) VALUES (?, ?) "
                "ON CONFLICT(name) DO NOTHING",
                (identifier, name),
            ).rowcount:
                raise ValueError("已有同名研究项目。")
            if thread_id is not None:
                self._bind(db, thread_id, identifier)
            return {"id": identifier, "name": name}

    def list_projects(self) -> list[dict[str, str]]:
        """按创建时间从新到旧返回所有项目。"""
        with self._transaction() as db:
            rows = db.execute("SELECT id, name FROM projects ORDER BY rowid DESC")
            return [dict(row) for row in rows]

    def column_aliases(self, project_id: str) -> dict[str, str]:
        """读取当前项目独立设置的矩阵栏目映射，分支不继承父项目设置。"""
        with self._transaction() as db:
            self._check_project(db, project_id)
            rows = db.execute(
                "SELECT original, target FROM project_column_aliases "
                "WHERE project_id=? ORDER BY original",
                (project_id,),
            )
            return dict(rows)

    def set_column_alias(
        self, project_id: str, thread_id: str, original: str, target: str | None
    ) -> None:
        """仅修改项目的矩阵展示，不改动发现正文或原始证据。

        Parameters
        ----------
        project_id, thread_id : str
            项目及其已绑定的操作会话。
        original : str
            原始栏目名，去除首尾空白后最多 60 字。
        target : str or None
            目标栏目名，长度限制同原名。传入 None 可取消该映射。

        Raises
        ------
        ValueError
            会话未绑定、栏目名无效或映射会形成链或循环。
        """
        original = _clean(original, "原始栏目名", 60)
        with self._transaction(write=True) as db:
            self._check_binding(db, project_id, thread_id)
            if target is None:
                db.execute(
                    "DELETE FROM project_column_aliases "
                    "WHERE project_id=? AND original=?",
                    (project_id, original),
                )
                return
            target = _clean(target, "目标栏目名", 60)
            # 允许多个原名归并到同一目标，但原名集合与目标集合必须互斥。
            if (
                original == target
                or db.execute(
                    "SELECT 1 FROM project_column_aliases "
                    "WHERE project_id=? AND (original=? OR target=?) LIMIT 1",
                    (project_id, target, original),
                ).fetchone()
            ):
                raise ValueError("栏目映射不能形成链或循环，请先取消相关映射。")
            db.execute(
                "INSERT INTO project_column_aliases(project_id, original, target) "
                "VALUES (?, ?, ?) ON CONFLICT(project_id, original) "
                "DO UPDATE SET target=excluded.target",
                (project_id, original, target),
            )

    def bind(self, thread_id: str, project_id: str) -> None:
        """重复绑定同一项目无副作用，切换项目需另开会话。"""
        with self._transaction(write=True) as db:
            self._check_project(db, project_id)
            self._bind(db, thread_id, project_id)

    @staticmethod
    def _bind(db: sqlite3.Connection, thread_id: str, project_id: str) -> None:
        """在调用方持有的写事务内绑定会话，拒绝改绑。"""
        if not isinstance(thread_id, str) or not thread_id.strip():
            raise ValueError("会话编号不能为空。")
        db.execute(
            "INSERT INTO project_threads(thread_id, project_id) VALUES (?, ?) "
            "ON CONFLICT(thread_id) DO NOTHING",
            (thread_id, project_id),
        )
        row = db.execute(
            "SELECT project_id FROM project_threads WHERE thread_id=?", (thread_id,)
        ).fetchone()
        if row["project_id"] != project_id:
            raise ValueError("当前会话已绑定其他研究项目，请另开会话。")

    def current(self, thread_id: str) -> dict[str, str] | None:
        """返回当前会话绑定的项目，未绑定返回 None。"""
        with self._transaction() as db:
            row = db.execute(
                "SELECT p.id, p.name FROM projects p "
                "JOIN project_threads t ON p.id=t.project_id WHERE t.thread_id=?",
                (thread_id,),
            ).fetchone()
            return dict(row) if row else None

    def add(
        self, project_id: str, kind: str, text: str, thread_id: str
    ) -> dict[str, Any]:
        """创建研究条目并原子写入首版正文。"""
        if kind not in ITEM_KINDS:
            raise ValueError("条目类型应为 " + "、".join(ITEM_KINDS))
        with self._transaction(write=True) as db:
            self._check_binding(db, project_id, thread_id)
            return self._insert_item(db, project_id, kind, text, thread_id)

    def _insert_item(
        self,
        db: sqlite3.Connection,
        project_id: str,
        kind: str,
        text: str,
        thread_id: str,
    ) -> dict[str, Any]:
        """在已检查会话归属的写事务内创建首版。"""
        identifier = secrets.token_hex(6)
        db.execute(
            "INSERT INTO research_items(id, project_id, kind) VALUES (?, ?, ?)",
            (identifier, project_id, kind),
        )
        return self._append(db, project_id, identifier, 1, text, thread_id)

    def latest_review(self, project_id: str, item_id: str) -> dict[str, Any] | None:
        """只查当前项目内指定发现的最近人工意见，调用方核对适用版本。"""
        with self._transaction() as db:
            row = db.execute(
                "SELECT seq,version,verdict,reason,index_state,snapshot_hash "
                "FROM finding_reviews WHERE project_id=? AND item_id=? "
                "ORDER BY seq DESC LIMIT 1",
                (project_id, item_id),
            ).fetchone()
            return dict(row) if row else None

    def save_snapshot(
        self,
        project_id: str,
        thread_id: str,
        kind: str,
        text: str,
        source: dict[str, Any],
        *,
        expected_versions: dict[str, int] | None = None,
        expected_review: tuple[str, int] | None = None,
        profile_grants: list[str] | None = None,
    ) -> dict[str, Any]:
        """在保存首版条目的事务内冻结出处和证据。

        Parameters
        ----------
        project_id, thread_id : str
            项目及已绑定的来源会话。
        kind : str
            仅接受 hypothesis 或 finding。
        text : str
            新条目正文。
        source : dict
            含范围、轮次、工具调用编号、从 1 起的序号、证据列表及原始载荷。
        expected_versions : dict, optional
            派生记录依赖的条目及版本，在写入事务内复核。
        expected_review : tuple, optional
            来源发现与预览时的最新复核序号，零值表示尚未复核。
        profile_grants : list[str], optional
            来源会话的授权批次摘要与字段版本，不含个人资料值。

        Returns
        -------
        dict
            来源首次入库时返回首版，重复保存时返回原条目的最新版。
        """
        if kind not in ("hypothesis", "finding") or not isinstance(source, dict):
            raise ValueError("仅支持冻结假设或发现的来源。")
        ids = tuple(source.get(k) for k in ("scope_id", "turn_id", "tool_call_id"))
        index = source.get("index")
        evidence = source.get("evidence")
        if (
            not all(isinstance(value, str) and value.strip() for value in ids)
            or type(index) is not int
            or not 1 <= index <= 2**63 - 1
            or not isinstance(evidence, list)
            or not all(isinstance(item, dict) for item in evidence)
            or not isinstance(source.get("payload"), dict)
        ):
            raise ValueError("请检查来源编号、序号、证据和原始载荷。")
        key = (project_id, thread_id, *ids, kind, index)
        grants = list(profile_grants or [])
        versions = dict(expected_versions or {})
        with ExitStack() as guards, self._transaction(write=True) as db:
            self._check_binding(db, project_id, thread_id)
            if versions and ids[2] == "manual-transfer":
                prior = db.execute(
                    "SELECT item_id FROM item_snapshots WHERE project_id=? "
                    "AND turn_id=? AND tool_call_id=? AND kind=?",
                    (project_id, ids[1], ids[2], kind),
                ).fetchone()
            else:
                prior = db.execute(
                    "SELECT item_id FROM item_snapshots WHERE project_id=? "
                    "AND thread_id=? AND scope_id=? AND turn_id=? AND tool_call_id=? "
                    "AND kind=? AND source_index=?",
                    key,
                ).fetchone()
            inputs = set(versions.items())
            if expected_review is not None:
                inputs.add((expected_review[0], 1))
            if prior:
                item_id = prior["item_id"]
                newest = db.execute(
                    "SELECT max(version) FROM item_revisions WHERE id=?", (item_id,)
                ).fetchone()[0]
                inputs.update(((item_id, 1), (item_id, newest)))
            self._guard_inputs(guards, db, thread_id, inputs, new_profile=bool(grants))
            if grants and not set(grants).issubset(
                profile_snapshot(self.path.parent, thread_id)[1]
            ):
                raise ValueError("本轮用户资料授权已变化，请重新提问。")
            for entry, version in versions.items():
                if self._latest(db, project_id, entry)["version"] != version:
                    raise ValueError("来源条目已修改，请重新预览。")
                self._check_snapshot(db, entry)
                if db.execute(
                    "SELECT 1 FROM retired_notes WHERE item_id=? AND version=? "
                    "UNION ALL SELECT 1 FROM pending_claims WHERE id=?",
                    (entry, version, entry),
                ).fetchone():
                    raise ValueError("来源已停用或待复核，请重新核对。")
            if expected_review is not None:
                origin, seen = expected_review
                current = db.execute(
                    "SELECT COALESCE(MAX(seq),0) FROM finding_reviews "
                    "WHERE project_id=? AND item_id=?",
                    (project_id, origin),
                ).fetchone()[0]
                if current != seen:
                    raise ValueError("来源的人工复核已更新，请重新预览。")
            if inputs and inputs.intersection(blocked_versions(db, project_id)):
                raise ValueError("来源依据待复核或授权受限，请重新核对。")
            if prior:
                self._check_snapshot(db, prior["item_id"])
                return self._latest(db, project_id, prior["item_id"])
            try:
                frozen = json.dumps(source, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise ValueError("来源必须可以序列化为 JSON。") from exc
            item = self._insert_item(db, project_id, kind, text, thread_id)
            db.execute(
                "INSERT INTO item_snapshots(project_id, thread_id, scope_id, turn_id, "
                "tool_call_id, kind, source_index, item_id, source_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (*key, item["id"], frozen),
            )
            db.execute(
                "INSERT INTO snapshot_access VALUES (?,?)",
                (item["id"], json.dumps(grants)),
            )
            for entry, version in versions.items():
                db.execute(
                    """INSERT INTO claim_links
                       (project_id,target,target_v,source,source_v,relation,reason,review_seq)
                       SELECT ?,?,1,?,?,'限定',?,coalesce(max(seq),0)
                       FROM finding_reviews WHERE item_id=?""",
                    (project_id, item["id"], entry, version, CAPTURE_REASON, entry),
                )
            return item

    def _display_blocks(
        self, db: sqlite3.Connection, project_id: str, thread_id: str | None
    ) -> set[tuple[str, int]]:
        """面向用户时复核当前会话。底层归档和复制操作按原样读取。"""
        if thread_id is None:
            return set()
        self._check_binding(db, project_id, thread_id)
        register_snapshot_access(db, self.path.parent, thread_id)
        return blocked_versions(db, project_id)

    def snapshot(
        self, project_id: str, item_id: str, *, thread_id: str | None = None
    ) -> dict[str, Any]:
        """读取首版冻结来源。交互入口同时检查首版和当前版本的授权。"""
        with self._transaction() as db:
            blocked = self._display_blocks(db, project_id, thread_id)
            if blocked:
                version = self._latest(db, project_id, item_id)["version"]
                if (item_id, 1) in blocked or (item_id, version) in blocked:
                    raise ValueError("依据待复核或授权受限，不能展开原文。")
            row = db.execute(
                "SELECT source_json FROM item_snapshots "
                "WHERE project_id=? AND item_id=?",
                (project_id, item_id),
            ).fetchone()
            if row is None:
                raise ValueError("当前项目中未找到该条目的来源快照。")
            return json.loads(row["source_json"])

    @staticmethod
    def _latest(
        db: sqlite3.Connection, project_id: str, item_id: str
    ) -> dict[str, Any]:
        """在当前事务中按项目读取条目最新版本。"""
        row = db.execute(
            _READ + " AND i.id=? ORDER BY version DESC LIMIT 1",
            (project_id, item_id),
        ).fetchone()
        if row is None:
            raise ValueError("当前项目中没有该条目。")
        return dict(row)

    def mark_learning(
        self,
        project_id: str,
        thread_id: str,
        item_id: str,
        version: int,
        status: str,
        *,
        expected: str | None = None,
    ) -> None:
        """在同一写事务核对归属和版本，个人自评不改动项目条目。"""
        if status not in {"待学习", "待复习", "已掌握"}:
            raise ValueError("自评应为待学习、待复习或已掌握。")
        with ExitStack() as guards, self._transaction(write=True) as db:
            self._check_binding(db, project_id, thread_id)
            latest = self._latest(db, project_id, item_id)
            if latest["version"] != version:
                raise ValueError("条目版本已变化，请重新查看学习路线。")
            self._guard_inputs(guards, db, thread_id, [(item_id, version)])
            if db.execute(
                "SELECT 1 FROM retired_notes WHERE item_id=? AND version=? "
                "UNION ALL SELECT 1 FROM pending_claims WHERE id=?",
                (item_id, version, item_id),
            ).fetchone():
                raise ValueError("学习材料已停用、待复核或授权受限，请刷新。")
            if expected is not None:
                mark = db.execute(
                    "SELECT version,status FROM learning_marks "
                    "WHERE thread_id=? AND item_id=? AND project_id=?",
                    (thread_id, item_id, project_id),
                ).fetchone()
                previous = "待学习"
                if mark:
                    previous = (
                        mark["status"] if mark["version"] == version else "版本更新"
                    )
                if expected != previous:
                    raise ValueError("其他窗口已更新自评，请刷新后重试。")
            db.execute(
                "INSERT INTO learning_marks("
                "project_id,thread_id,item_id,version,status) "
                "VALUES(?,?,?,?,?) ON CONFLICT(thread_id,item_id) DO UPDATE SET "
                "version=excluded.version,status=excluded.status",
                (project_id, thread_id, item_id, version, status),
            )

    def items(self, project_id: str) -> list[dict[str, Any]]:
        """按最近修订优先返回项目内各条目的最新版。"""
        with self._transaction() as db:
            self._check_project(db, project_id)
            rows = db.execute(
                _READ + " AND r.version=(SELECT MAX(version) FROM item_revisions "
                "WHERE id=i.id) ORDER BY r.rowid DESC",
                (project_id,),
            )
            return [dict(row) for row in rows]

    def revise(
        self,
        project_id: str,
        item_id: str,
        expected_version: int,
        text: str,
        thread_id: str,
    ) -> dict[str, Any]:
        """仅在读取版本与当前版本相同时追加修订。

        Raises
        ------
        ValueError
            版本冲突、项目归属不符或条目不存在时拒绝写入。
        """
        with ExitStack() as guards, self._transaction(write=True) as db:
            self._check_binding(db, project_id, thread_id)
            row = self._latest(db, project_id, item_id)
            if type(expected_version) is not int or row["version"] != expected_version:
                raise ValueError("版本冲突，请重新读取条目后再修改。")
            if item_id in other_session_items(db, project_id, thread_id):
                raise ValueError("资料授权仅限原会话，不能修订该条目。")
            self._guard_inputs(guards, db, thread_id, [(item_id, expected_version)])
            return self._append(
                db,
                project_id,
                item_id,
                expected_version + 1,
                text,
                thread_id,
            )

    @staticmethod
    def _check_snapshot(db: sqlite3.Connection, item_id: str) -> None:
        """冻结来源失效后，改写正文不能替换首版原文。"""
        if db.execute(
            "SELECT 1 FROM blocked_snapshots WHERE item_id=?", (item_id,)
        ).fetchone():
            raise ValueError("首版输入无法核验，不展开快照，仅保留历史。请重新收录。")
        if db.execute(
            "SELECT 1 FROM source_invalidations WHERE item_id=?", (item_id,)
        ).fetchone():
            raise ValueError("首版原文已停用，请重新查找并收录新的来源。")

    @staticmethod
    def _append(
        db: sqlite3.Connection,
        project_id: str,
        item_id: str,
        version: int,
        text: str,
        thread_id: str,
    ) -> dict[str, Any]:
        """在调用方持有的项目写事务中追加正文并保留来源会话。"""
        if version > 1:
            ProjectStore._check_snapshot(db, item_id)
        text = _clean(text, "条目正文", 16000)
        db.execute(
            "INSERT INTO item_revisions(project_id, id, version, text, thread_id) "
            "VALUES (?, ?, ?, ?, ?)",
            (project_id, item_id, version, text, thread_id),
        )
        if version > 1:
            # 正文更正不能静默抹去依赖。关系变更在同一事务中替换相应一条。
            db.execute(
                """INSERT INTO claim_links
                SELECT project_id,target,?,source,source_v,relation,reason,
                       review_seq,copied
                FROM claim_links WHERE target=? AND target_v=? AND relation<>'移除'""",
                (version, item_id, version - 1),
            )
        row = db.execute(
            _READ + " AND i.id=? AND r.version=?", (project_id, item_id, version)
        ).fetchone()
        return dict(row)

    def timeline(
        self,
        project_id: str,
        through: int | None = None,
        *,
        thread_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """按写入顺序追溯版本，指定序号时重建该时点的项目内容。

        Parameters
        ----------
        project_id : str
            当前项目编号。
        through : int, optional
            项目内从一开始的修订序号，包含该次修订。
        thread_id : str, optional
            展示历史时传入当前会话。隐藏受限内容但保留序号，避免改变历史切片。
        """
        with self._transaction() as db:
            self._check_project(db, project_id)
            blocked = self._display_blocks(db, project_id, thread_id)
            rows = db.execute(_READ + " ORDER BY r.rowid", (project_id,))
            events = [dict(row, sequence=n) for n, row in enumerate(rows, 1)]
            for event in events:
                if (event["id"], event["version"]) in blocked:
                    event["labels"] = hide_entry(event, original_only=False)
        if through is None:
            return events
        if type(through) is not int or not 1 <= through <= len(events):
            raise ValueError("请选择 /project timeline 中的有效序号。")
        latest = {event["id"]: event for event in events[:through]}
        return sorted(latest.values(), key=lambda event: event["sequence"])

    def evidence_index(
        self, project_id: str, *, thread_id: str | None = None
    ) -> list[dict[str, Any]]:
        """将同项目的首版证据与条目 ID 关联，用于本机批量复核。"""
        with self._transaction() as db:
            self._check_project(db, project_id)
            blocked = self._display_blocks(db, project_id, thread_id)
            rows = db.execute(
                """SELECT s.item_id,s.source_json,
                          (SELECT max(version) FROM item_revisions r
                           WHERE r.id=s.item_id) AS latest
                   FROM item_snapshots s WHERE s.project_id=? ORDER BY s.rowid""",
                (project_id,),
            )
            return [
                dict(entry, item_id=row["item_id"])
                for row in rows
                if (row["item_id"], 1) not in blocked
                and (row["item_id"], row["latest"]) not in blocked
                for entry in json.loads(row["source_json"])["evidence"]
            ]

    def history(self, project_id: str, item_id: str) -> list[dict[str, Any]]:
        """仅在所属项目中按版本升序返回条目的全部正文和来源会话。"""
        with self._transaction() as db:
            rows = db.execute(
                _READ + " AND i.id=? ORDER BY version",
                (project_id, item_id),
            ).fetchall()
            if not rows:
                raise ValueError("当前项目中没有该条目。")
            return [dict(row) for row in rows]
