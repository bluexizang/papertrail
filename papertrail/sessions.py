"""SQLite 会话状态、研究笔记及作用域内的对话档案。"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
import uuid
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

from papertrail.knowledge_scope import check_resume_scope
from papertrail.project_memory import NOTE_PREFIX
from papertrail.project_visibility import archived_sources, visible_history
from papertrail.session_archive import (
    SESSION_SCHEMA,
    compact_messages_to_capacity,
    extract_timeline_events,
    verified_response_index,
)
from papertrail.storage import open_sqlite

__all__ = ["SessionStore", "verified_response_index"]


def _has_message(raw: str, targets: set[str]) -> bool:
    """只认消息自身的标识，正文与工具参数中提及的标识不建立授权依赖。"""
    return any(item["data"].get("id") in targets for item in json.loads(raw))


def _encoded_id(target: str) -> str:
    """与归档序列化保持一致，使引号或反斜杠不能绕开候选预筛。"""
    return json.dumps(target, ensure_ascii=False)


class SessionStore:
    """事务化保存会话，并通过租约阻止同会话并行写入。

    Parameters
    ----------
    data_dir : Path
        本地运行数据目录。
    """

    def __init__(
        self,
        data_dir: Path,
        context_capacity: int = 5000000,
        session_token_limit: int = 10000000,
    ) -> None:
        data_dir.mkdir(parents=True, exist_ok=True)
        self.context_capacity = context_capacity
        self.session_token_limit = session_token_limit
        self.path = data_dir / "sessions.sqlite3"
        # 仅缓存最近一次已提交的消息快照，重启后由数据库唯一约束去重。
        self._archive_key: tuple[str, str, str] | None = None
        self._archived: dict[str, dict[str, Any]] = {}
        with closing(open_sqlite(self.path, wal=True)) as connection:
            connection.executescript(SESSION_SCHEMA)
            connection.execute("BEGIN IMMEDIATE")
            columns = {row[1] for row in connection.execute("PRAGMA table_info(turns)")}
            if "status" not in columns:
                connection.execute(
                    "ALTER TABLE turns ADD COLUMN status TEXT NOT NULL DEFAULT 'ready'"
                )
            connection.commit()

    def connect(self) -> sqlite3.Connection:
        """建立短生命周期连接。"""
        return open_sqlite(self.path)

    def get(self, identifier: str) -> dict[str, Any] | None:
        """返回当前持久状态，不取得执行权。"""
        with closing(self.connect()) as connection:
            row = connection.execute(
                "SELECT state FROM sessions WHERE id=?", (identifier,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def acquire(self, identifier: str, owner: str) -> dict[str, Any] | None:
        """原子取得五分钟租约；未过期的运行不可被并发覆盖。"""
        with closing(self.connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM sessions WHERE id=?", (identifier,)
            ).fetchone()
            if row and row["owner"] and row["lease_until"] > time.time():
                raise ValueError("该会话正在执行，请等待结束或取消当前任务。")
            state = json.loads(row["state"]) if row else None
            connection.execute(
                "INSERT INTO sessions VALUES (?, ?, ?, ?) ON CONFLICT(id) "
                "DO UPDATE SET owner=excluded.owner, lease_until=excluded.lease_until",
                (
                    identifier,
                    json.dumps(state or {}, ensure_ascii=False),
                    owner,
                    time.time() + 300,
                ),
            )
            self._ensure_meta(connection, identifier)
        return state

    def save(
        self,
        identifier: str,
        owner: str,
        state: dict[str, Any],
        release: bool = False,
        *,
        dispatch_check: Callable[[], None] | None = None,
    ) -> None:
        """提交一个模型或工具步骤，终态同时写入对话档案。

        Parameters
        ----------
        dispatch_check
            仅派发前提供。获得写锁后同步核验来源，失败时回滚本次计数。

        Notes
        -----
        原执行者可以保存已经收到的回执，但不得延长过期租约。若已有新
        执行者接管，旧执行者的归档和状态修改全部回滚。
        """
        key = (identifier, owner, state.get("scope_id", ""))
        previous = self._archived if key == self._archive_key else {}
        snapshots: dict[str, dict[str, Any]] = {}
        pending = state.get("context_events_pending", [])
        saved = {**state, "context_events_pending": []} if pending else state
        with closing(self.connect()) as connection, connection:
            if dispatch_check is not None:
                # 等待写锁期间可能撤权、过期或被接管，不能依赖锁外快照。
                connection.execute("BEGIN IMMEDIATE")
                self._check_execution(connection, identifier, owner)
                dispatch_check()
            for event in pending:
                connection.execute(
                    "INSERT OR IGNORE INTO context_originals VALUES (?,?,?,?)",
                    (
                        identifier,
                        state["scope_id"],
                        event["target_id"],
                        event["original"],
                    ),
                )
                connection.execute(
                    "INSERT INTO context_events"
                    "(session_id,scope,target_id,action,payload,created) "
                    "VALUES(?,?,?,?,?,?)",
                    (
                        identifier,
                        state["scope_id"],
                        event["target_id"],
                        event["action"],
                        json.dumps(event["payload"], ensure_ascii=False),
                        time.time(),
                    ),
                )
            for message in state.get("messages", []):
                data = message.get("data", {})
                message_id = data.get("id")
                if not message_id or message_id in snapshots:
                    message_id = uuid.uuid4().hex
                    data["id"] = message_id
                if previous.get(message_id) == message:
                    snapshots[message_id] = previous[message_id]
                    continue
                snapshots[message_id] = deepcopy(message)
                raw = json.dumps(message, ensure_ascii=False, sort_keys=True)
                digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
                connection.execute(
                    "INSERT OR IGNORE INTO context_messages"
                    "(session_id,scope,message_id,digest,payload,created) "
                    "VALUES(?,?,?,?,?,?)",
                    (
                        identifier,
                        state.get("scope_id", ""),
                        message_id,
                        digest,
                        raw,
                        time.time(),
                    ),
                )
            if not connection.in_transaction:
                connection.execute("BEGIN IMMEDIATE")
            payload = json.dumps(saved, ensure_ascii=False)
            now = time.time()
            changed = connection.execute(
                "UPDATE sessions SET state=?, owner=?, lease_until="
                "CASE WHEN ? THEN 0 WHEN lease_until>? THEN ? ELSE lease_until END "
                "WHERE id=? AND owner=? AND (? OR lease_until>?)",
                (
                    payload,
                    None if release else owner,
                    release,
                    now,
                    now + 300,
                    identifier,
                    owner,
                    dispatch_check is None,
                    now,
                ),
            ).rowcount
            if changed != 1:
                raise RuntimeError("会话执行权已失效，拒绝覆盖状态。")
            connection.execute(
                "UPDATE session_meta SET updated=?, title=CASE WHEN title=? "
                "THEN ? ELSE title END WHERE id=?",
                (
                    time.time(),
                    identifier,
                    state.get("question", identifier)[:80],
                    identifier,
                ),
            )
            exists = connection.execute(
                "SELECT 1 FROM turns WHERE id=?", (state.get("turn_id"),)
            ).fetchone()
            if (
                state.get("messages")
                and state.get("turn_id")
                and (release or not exists)
            ):
                messages = state["messages"]
                current = max(
                    index
                    for index, message in enumerate(messages)
                    if message["type"] == "human"
                )
                connection.execute(
                    "INSERT INTO turns"
                    "(id,session_id,scope,question,answer,messages,created,status) "
                    "VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
                    "answer=excluded.answer,messages=excluded.messages,status=excluded.status",
                    (
                        state["turn_id"],
                        identifier,
                        state["scope_id"],
                        state["question"],
                        state.get("result", {}).get("markdown", ""),
                        json.dumps(messages[current:], ensure_ascii=False),
                        time.time(),
                        state.get("status", "running"),
                    ),
                )
            if release and state.get("messages"):
                saved = {**saved}
                saved["messages"] = compact_messages_to_capacity(
                    state["messages"],
                    set(state.get("context_pins", [])),
                    self.context_capacity,
                )
                connection.execute(
                    "UPDATE sessions SET state=? WHERE id=?",
                    (json.dumps(saved, ensure_ascii=False), identifier),
                )
        # 事务成功后再变更内存视图。写入失败时保留待提交事件供恢复。
        if pending:
            state["context_events_pending"] = []
        if release and state.get("messages"):
            state["messages"] = saved["messages"]
        self._archive_key = None if release else key
        self._archived = {} if release else snapshots

    def recall(
        self, identifier: str, scope_id: str, query: str, limit: int = 5
    ) -> list[dict[str, Any]]:
        """在当前资料范围的历史问答中执行字面查找。"""
        if not 1 <= limit <= 10 or not 1 <= len(query.strip()) <= 200:
            raise ValueError("历史查找词需为 1–200 字符，limit 需为 1–10。")
        with closing(self.connect()) as connection:
            rows = connection.execute(
                "SELECT id,question,answer,created, "
                "CASE WHEN instr(messages,?) THEN messages END AS messages FROM turns "
                "WHERE session_id=? AND scope=? AND "
                "(instr(lower(question),lower(?))>0 "
                "OR instr(lower(answer),lower(?))>0) "
                "ORDER BY created DESC LIMIT ?",
                (NOTE_PREFIX, identifier, scope_id, query, query, limit),
            ).fetchall()
        filtered = visible_history(
            self.path.with_name("projects.sqlite3"), identifier, rows
        )
        return [
            {key: row[key] for key in ("id", "question", "answer", "created")}
            for row in filtered
        ]

    def check_archived_context(
        self, identifier: str, scope_id: str, target: str
    ) -> dict[str, Any] | None:
        """从同一条已核验的轮次记录返回窗口外消息。

        Returns
        -------
        dict or None
            唯一可核验的原始消息。单条消息先于整轮落盘时，可能缺少同轮
            问题及上游来源，不能用它补齐缺失的轮次。
        """
        with closing(self.connect()) as connection:
            rows = connection.execute(
                "SELECT question,messages,status FROM turns "
                "WHERE session_id=? AND scope=? AND instr(messages,?)",
                (identifier, scope_id, _encoded_id(target)),
            ).fetchall()
        matches = [
            (row, message)
            for row in rows
            for message in json.loads(row["messages"])
            if message["data"].get("id") == target
        ]
        if not matches:
            return None
        if len(matches) != 1:
            raise ValueError("无法核实指定上下文的唯一归档轮次。")
        row, message = matches[0]
        if row["status"] == "running":
            raise ValueError("原始轮次尚未完成归档，请先恢复该轮。")
        if not visible_history(
            self.path.with_name("projects.sqlite3"), identifier, [row]
        ):
            raise ValueError("原始上下文包含已变更或无法核验的项目手记或资料授权。")
        return message

    def recalled_sources(
        self, identifier: str, scope_id: str, targets: list[str], *, by_turn: bool
    ) -> list[str]:
        """为回读的问答或消息提取同一会话、同一资料范围的来源版本。"""
        if not targets:
            return []
        identifiers = set(targets)
        if by_turn:
            condition = "id IN (" + ",".join("?" for _ in targets) + ")"
        else:
            condition = "(" + " OR ".join("instr(messages,?)" for _ in targets) + ")"
            targets = [_encoded_id(target) for target in targets]
        with closing(self.connect()) as connection:
            rows = connection.execute(
                "SELECT messages FROM turns WHERE session_id=? AND scope=? "
                "AND instr(messages,?) AND " + condition,
                (identifier, scope_id, NOTE_PREFIX, *targets),
            )
            return sorted({
                pin
                for row in rows
                if by_turn or _has_message(row[0], identifiers)
                for pin in archived_sources(row[0])
            })

    def save_evidence(
        self, identifier: str, scope: str, evidence: dict[str, Any]
    ) -> None:
        """完整证据分表存储，避免每步重写全部历史正文。"""
        if not evidence:
            return
        with closing(self.connect()) as connection, connection:
            connection.executemany(
                "INSERT OR REPLACE INTO evidence VALUES (?, ?, ?, ?)",
                [
                    (identifier, scope, key, json.dumps(value, ensure_ascii=False))
                    for key, value in evidence.items()
                ],
            )

    def context_original(
        self, session_id: str, scope: str, target_id: str
    ) -> str | None:
        """读取本地归档原文。模型回读另需核验原轮及当前来源授权。"""
        with closing(self.connect()) as connection:
            row = connection.execute(
                "SELECT content FROM context_originals "
                "WHERE session_id=? AND scope=? AND id=?",
                (session_id, scope, target_id),
            ).fetchone()
            if row is None:
                row = connection.execute(
                    "SELECT payload FROM context_messages "
                    "WHERE session_id=? AND scope=? "
                    "AND message_id=? ORDER BY sequence LIMIT 1",
                    (session_id, scope, target_id),
                ).fetchone()
                return str(json.loads(row[0])["data"]["content"]) if row else None
        return str(row[0])

    def latest_context_action(
        self, session_id: str, scope: str, target_id: str, event_id: int | None = None
    ) -> dict[str, Any] | None:
        """读取最近一次操作的旧视图，供模型回滚。"""
        with closing(self.connect()) as connection:
            row = connection.execute(
                "SELECT payload FROM context_events WHERE session_id=? AND scope=? "
                "AND target_id=? AND (? IS NULL OR event_id=?) "
                "ORDER BY event_id DESC LIMIT 1",
                (session_id, scope, target_id, event_id, event_id),
            ).fetchone()
        return json.loads(row[0]) if row else None

    def context_action_history(
        self, session_id: str, scope: str, target_id: str
    ) -> list[dict[str, Any]]:
        """列出指定条目的最近操作，供模型选择回滚版本。"""
        with closing(self.connect()) as connection:
            rows = connection.execute(
                "SELECT event_id,action,payload,created FROM context_events "
                "WHERE session_id=? AND scope=? AND target_id=? "
                "ORDER BY event_id DESC LIMIT 20",
                (session_id, scope, target_id),
            ).fetchall()
        return [
            {
                "event_id": row[0],
                "action": row[1],
                "created": row[3],
                "replacement_preview": event.get("text", "")[:300],
                "sources": event.get("sources"),
            }
            for row in rows
            for event in (json.loads(row[2]),)
        ]

    def get_evidence(
        self, identifier: str, scope: str, chunk_id: str
    ) -> dict[str, Any] | None:
        """按会话与范围取回已归档的原文。"""
        with closing(self.connect()) as connection:
            row = connection.execute(
                "SELECT payload FROM evidence WHERE session_id=? AND scope=? AND id=?",
                (identifier, scope, chunk_id),
            ).fetchone()
        return json.loads(row[0]) if row else None

    def matching_session_ids(self, prefix: str) -> list[str]:
        """按大小写匹配所有有轮次的会话，至多返回两个编号。

        Parameters
        ----------
        prefix : str
            完整编号或其前缀。沿用会话 ID 的字符集，不接受模式字符。

        Returns
        -------
        list[str]
            按编号升序排列，完整匹配始终在前。两项已足以识别歧义。
        """
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", prefix):
            raise ValueError("会话 ID 只允许 1 至 64 位字母、数字、下划线和连字符。")
        with closing(self.connect()) as connection:
            rows = connection.execute(
                "SELECT id FROM sessions WHERE id GLOB ? "
                "AND json_extract(state,'$.turn_id') IS NOT NULL ORDER BY id LIMIT 2",
                (prefix + "*",),
            )
            return [row["id"] for row in rows]

    def list_sessions(
        self, limit: int = 30, *, offset: int = 0
    ) -> list[dict[str, Any]]:
        """按最近活动分页返回有轮次的会话，保留旧版数据库的对话。"""
        with closing(self.connect()) as connection:
            rows = connection.execute(
                "SELECT s.id, COALESCE(m.title,"
                "json_extract(s.state,'$.question'),s.id) AS title, "
                "COALESCE(m.updated,(SELECT MAX(created) FROM turns "
                "WHERE session_id=s.id),0) AS updated, "
                "json_extract(s.state,'$.status') AS status, "
                "(SELECT COUNT(*) FROM turns WHERE session_id=s.id) AS turns "
                "FROM sessions s LEFT JOIN session_meta m ON m.id=s.id "
                "WHERE json_extract(s.state,'$.turn_id') IS NOT NULL "
                "ORDER BY updated DESC,s.rowid DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [dict(row) for row in rows]

    def history(
        self, identifier: str, limit: int = 20, scope_id: str | None = None
    ) -> list[dict[str, Any]]:
        """读取用户可见历史，包含进行中、暂停与失败的轮次。"""
        with closing(self.connect()) as connection:
            rows = connection.execute(
                "SELECT id,question,answer,status,scope,created FROM turns "
                "WHERE session_id=? AND (? IS NULL OR scope=?) "
                "ORDER BY created DESC,rowid DESC LIMIT ?",
                (identifier, scope_id, scope_id, limit),
            ).fetchall()
        return list(reversed([dict(row) for row in rows]))

    def context_history(
        self, identifier: str, limit: int = 20, scope_id: str | None = None
    ) -> list[dict[str, Any]]:
        """为模型上下文提供短历史与已交付结论的证据索引。"""
        with closing(self.connect()) as connection:
            rows = connection.execute(
                "SELECT id,question,answer,status,scope,messages,created FROM turns "
                "WHERE session_id=? AND (? IS NULL OR scope=?) "
                "ORDER BY created DESC,rowid DESC LIMIT ?",
                (identifier, scope_id, scope_id, limit),
            ).fetchall()
        result = []
        rows = visible_history(
            self.path.with_name("projects.sqlite3"), identifier, rows
        )
        for row in reversed(rows):
            item = dict(row)
            sources = archived_sources(item["messages"])
            if sources:
                item["note_sources"] = sources
            item["evidence_index"] = verified_response_index(
                item.pop("messages"), item.get("status", "")
            )
            result.append(item)
        return result

    def history_details(self, identifier: str, limit: int = 20) -> list[dict[str, Any]]:
        """返回本地对话的推理和工具时间线，观察摘录限制为 2000 字符。"""
        with closing(self.connect()) as connection:
            rows = connection.execute(
                "SELECT id,messages FROM turns WHERE session_id=? "
                "ORDER BY created DESC,rowid DESC LIMIT ?",
                (identifier, limit),
            ).fetchall()
        return [
            {"id": row["id"], "events": extract_timeline_events(row["messages"])}
            for row in reversed(rows)
        ]

    def preferences(self, identifier: str) -> dict[str, Any]:
        """读取当前会话的输出与上下文设置。"""
        with closing(self.connect()) as connection:
            row = connection.execute(
                "SELECT preferences FROM session_meta WHERE id=?", (identifier,)
            ).fetchone()
        return json.loads(row[0]) if row else {}

    def set_preference(self, identifier: str, key: str, value: Any) -> dict[str, Any]:
        """保存可在终端和桌面共用的会话偏好。"""
        if key not in {"deepseek_thinking"} or not isinstance(value, bool):
            raise ValueError("不支持的会话偏好。")
        with closing(self.connect()) as connection, connection:
            if not connection.execute(
                "SELECT 1 FROM sessions WHERE id=?", (identifier,)
            ).fetchone():
                raise ValueError("请先在此会话发送一条消息。")
            self._ensure_meta(connection, identifier)
            row = connection.execute(
                "SELECT preferences FROM session_meta WHERE id=?", (identifier,)
            ).fetchone()
            preferences = json.loads(row[0])
            preferences[key] = value
            connection.execute(
                "UPDATE session_meta SET preferences=?,updated=? WHERE id=?",
                (json.dumps(preferences), time.time(), identifier),
            )
        return preferences

    def _ensure_meta(self, connection: sqlite3.Connection, identifier: str) -> None:
        created = connection.execute(
            "INSERT OR IGNORE INTO session_meta"
            "(id,title,created,updated,token_limit) VALUES(?,?,?,?,?)",
            (
                identifier,
                identifier,
                time.time(),
                time.time(),
                self.session_token_limit,
            ),
        ).rowcount
        if not created:
            return
        row = connection.execute(
            "SELECT state FROM sessions WHERE id=?", (identifier,)
        ).fetchone()
        state = json.loads(row[0]) if row else {}
        archived = [
            json.loads(item[0])
            for item in connection.execute(
                "SELECT messages FROM turns WHERE session_id=?", (identifier,)
            )
        ]
        archived.append(state.get("messages", []))
        seen: set[str] = set()
        for messages in archived:
            for message in messages:
                data = message.get("data", {})
                usage = data.get("usage_metadata") or {}
                if message.get("type") != "ai" or not usage.get("total_tokens"):
                    continue
                key = data.get("id") or json.dumps(
                    data, sort_keys=True, ensure_ascii=False
                )
                request_id = (
                    "legacy-" + hashlib.sha256((identifier + key).encode()).hexdigest()
                )
                if request_id in seen:
                    continue
                seen.add(request_id)
                connection.execute(
                    "INSERT OR IGNORE INTO model_requests"
                    "(id,session_id,turn_id,reserved,status,input_tokens,"
                    "output_tokens,total_tokens,created) "
                    "VALUES(?,?,'legacy',?,'settled',?,?,?,0)",
                    (
                        request_id,
                        identifier,
                        usage["total_tokens"],
                        usage.get("input_tokens", 0),
                        usage.get("output_tokens", 0),
                        usage["total_tokens"],
                    ),
                )

    def budget(self, identifier: str, state: dict[str, Any]) -> dict[str, Any]:
        """合并服务实际用量与尚未确认的请求预留，不把估算当账单。"""
        with closing(self.connect()) as connection, connection:
            self._ensure_meta(connection, identifier)
            return self._budget_snapshot(connection, identifier, state)

    @staticmethod
    def _budget_snapshot(
        connection: sqlite3.Connection, identifier: str, state: dict[str, Any]
    ) -> dict[str, Any]:
        """在调用方事务内汇总账本，避免持锁期间把所有请求搬到 Python。"""
        meta = connection.execute(
            "SELECT token_limit,preferences FROM session_meta WHERE id=?", (identifier,)
        ).fetchone()
        totals = connection.execute(
            """
            SELECT COALESCE(sum(CASE WHEN turn_id=:turn AND status='settled'
                               THEN total_tokens ELSE 0 END),0) AS turn_settled,
                   COALESCE(sum(CASE WHEN turn_id=:turn AND status!='settled'
                               THEN reserved ELSE 0 END),0) AS turn_held,
                   COALESCE(sum(CASE WHEN status='settled'
                               THEN total_tokens ELSE reserved END),0) AS session_used,
                   COALESCE(sum(CASE WHEN status!='settled'
                               THEN reserved ELSE 0 END),0) AS held,
                   count(CASE WHEN status!='settled' THEN 1 END) AS unconfirmed
            FROM model_requests WHERE session_id=:session
            """,
            {"session": identifier, "turn": state.get("turn_id")},
        ).fetchone()

        used = max(
            state.get("token_usage", {}).get("total_tokens", 0),
            state.get("budget_baseline", 0) + totals["turn_settled"],
        ) + totals["turn_held"]
        return {
            "turn_used": used,
            "turn_limit": state.get("limits", {}).get("tokens", 2000000),
            "session_used": totals["session_used"],
            "session_limit": meta["token_limit"],
            "held_tokens": totals["held"],
            "unconfirmed_requests": totals["unconfirmed"],
            "preferences": json.loads(meta["preferences"]),
        }

    @staticmethod
    def _check_execution(
        connection: sqlite3.Connection, identifier: str, owner: str
    ) -> None:
        """在派发计数的写事务内核验会话执行权，检查本身不续租。

        Raises
        ------
        RuntimeError
            租约过期、已释放或已由另一运行接管。
        """
        row = connection.execute(
            "SELECT lease_until FROM sessions WHERE id=? AND owner=?",
            (identifier, owner),
        ).fetchone()
        if not owner or row is None or row[0] <= time.time():
            raise RuntimeError("会话执行权已失效，拒绝派发请求。")

    def release_unsent(self, request_id: str) -> None:
        """仅撤销调用方确认尚未派发的单笔预留，保留未知和已结算记录。"""
        with closing(self.connect()) as connection, connection:
            connection.execute(
                "DELETE FROM model_requests WHERE id=? AND status='reserved'",
                (request_id,),
            )

    def reserve_request(
        self,
        identifier: str,
        owner: str,
        state: dict[str, Any],
        request_id: str,
        expected: int,
    ) -> dict[str, Any] | None:
        """在同一会话执行租约下预留一次请求额度；不足时不发请求。"""
        with closing(self.connect()) as connection, connection:
            # 先取得写事务，后来的预留或接管必须等本次判断和插入一起提交。
            connection.execute("BEGIN IMMEDIATE")
            self._check_execution(connection, identifier, owner)
            budget = self._budget_snapshot(connection, identifier, state)
            for resource in ("turn", "session"):
                if budget[resource + "_used"] + expected > budget[resource + "_limit"]:
                    return {
                        "resource": resource + "_tokens",
                        "needed": expected,
                        **budget,
                    }
            connection.execute(
                "INSERT INTO model_requests"
                "(id,session_id,turn_id,reserved,status,created) VALUES(?,?,?,?,?,?)",
                (
                    request_id,
                    identifier,
                    state["turn_id"],
                    expected,
                    "reserved",
                    time.time(),
                ),
            )
        return None

    def settle_request(self, request_id: str, usage: dict[str, Any] | None) -> None:
        """收到 usage 后精确记账；失败或缺 usage 时保留估算额度。"""
        with closing(self.connect()) as connection, connection:
            if usage is None:
                connection.execute(
                    "UPDATE model_requests SET status='unknown' "
                    "WHERE id=? AND status='reserved'",
                    (request_id,),
                )
            else:
                connection.execute(
                    "UPDATE model_requests SET status='settled',input_tokens=?,"
                    "output_tokens=?,total_tokens=? WHERE id=?",
                    (
                        usage.get("input_tokens", 0),
                        usage.get("output_tokens", 0),
                        usage.get("total_tokens", 0),
                        request_id,
                    ),
                )

    def adjust_budget(
        self,
        identifier: str,
        resource: str,
        value: int,
        *,
        replace_value: bool = False,
        defaults: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """追加或设置额度；活动中的会话不可被终端另行改写。"""
        if value <= 0 or resource not in {
            "tokens",
            "session",
            "models",
            "searches",
            "tools",
            "output",
            "context",
        }:
            raise ValueError(
                "额度必须为正数；资源为 "
                "tokens/session/models/searches/tools/output/context。"
            )
        with closing(self.connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM sessions WHERE id=?", (identifier,)
            ).fetchone()
            if not row:
                raise ValueError("会话尚无消息，请先开始一次对话。")
            if row["owner"] and row["lease_until"] > time.time():
                raise ValueError("会话正在执行，请先等待结束或暂停。")
            state = json.loads(row["state"])
            # 调整预算会触发暂停轮次续跑。在同一写事务内核对，拒绝时不更改额度。
            if state.get("status") == "paused":
                check_resume_scope(state, multiple=False)
            self._ensure_meta(connection, identifier)
            meta = connection.execute(
                "SELECT * FROM session_meta WHERE id=?", (identifier,)
            ).fetchone()
            preferences = json.loads(meta["preferences"])
            limits = state.setdefault(
                "limits",
                defaults
                or {"tokens": 2000000, "models": 60, "searches": 60, "tools": 200},
            )
            if resource == "session":
                target = value if replace_value else meta["token_limit"] + value
                connection.execute(
                    "UPDATE session_meta SET token_limit=? WHERE id=?",
                    (target, identifier),
                )
            elif resource in {"output", "context"}:
                key = (
                    "max_output_tokens"
                    if resource == "output"
                    else "max_context_tokens"
                )
                current = preferences.get(
                    key, 32768 if resource == "output" else 262144
                )
                target = value if replace_value else current + value
                maximum = 393216 if resource == "output" else 950000
                minimum = 64 if resource == "output" else 4096
                if not minimum <= target <= maximum:
                    raise ValueError(f"{resource} 需为 {minimum}–{maximum}。")
                preferences[key] = target
            else:
                limits[resource] = value if replace_value else limits[resource] + value
                if replace_value:
                    key = {
                        "tokens": "turn_token_budget",
                        "models": "max_model_rounds",
                        "searches": "max_retrieval_rounds",
                        "tools": "max_tool_calls",
                    }[resource]
                    preferences[key] = value
            connection.execute(
                "UPDATE sessions SET state=? WHERE id=?",
                (json.dumps(state, ensure_ascii=False), identifier),
            )
            connection.execute(
                "UPDATE session_meta SET preferences=?,updated=? WHERE id=?",
                (json.dumps(preferences), time.time(), identifier),
            )
        return state
