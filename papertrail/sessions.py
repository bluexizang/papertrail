"""SQLite 会话状态、研究笔记及作用域内的对话档案。"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any


def verified_response_index(
    messages: str | list[dict[str, Any]], status: str = "ready"
) -> list[dict[str, Any]]:
    """从已交付的响应工具调用中提取可回读的结论索引。

    Parameters
    ----------
    messages : str | list[dict[str, Any]]
        LangChain 序列化后的单轮消息。
    status : str
        轮次状态；只有已完成轮次允许进入历史索引。

    Returns
    -------
    list[dict[str, Any]]
        含原文摘要与 chunk_id 的索引，不代替原始回答或证据。
    """
    if status != "ready":
        return []
    try:
        items = json.loads(messages) if isinstance(messages, str) else messages
    except (TypeError, json.JSONDecodeError):
        return []
    if not isinstance(items, list):
        return []

    feedback_by_call: dict[str, dict[str, Any]] = {}
    for item in items:
        if item.get("type") != "tool":
            continue
        data = item.get("data", {})
        if data.get("name") != "respond":
            continue
        try:
            feedback = json.loads(data.get("content", ""))
        except (TypeError, json.JSONDecodeError):
            continue
        if feedback.get("status") == "delivered":
            feedback_by_call[str(data.get("tool_call_id", ""))] = feedback

    for item in reversed(items):
        if item.get("type") != "ai":
            continue
        data = item.get("data", {})
        for call in reversed(data.get("tool_calls", [])):
            if call.get("name") != "respond":
                continue
            call_id = str(call.get("id", ""))
            if call_id not in feedback_by_call:
                continue
            arguments = call.get("args", {})
            result: list[dict[str, Any]] = []
            for fact in arguments.get("facts", []):
                evidence_ids = list(
                    dict.fromkeys(
                        citation.get("chunk_id", "")
                        for citation in fact.get("citations", [])
                        if citation.get("chunk_id")
                    )
                )
                if evidence_ids:
                    result.append(
                        {
                            "kind": "fact",
                            "text": str(fact.get("text", ""))[:500],
                            "evidence_ids": evidence_ids[:8],
                        }
                    )
            for analysis in arguments.get("analyses", []):
                evidence_ids = list(
                    dict.fromkeys(
                        str(identifier)
                        for identifier in analysis.get("basis", [])
                        if identifier
                    )
                )
                if evidence_ids:
                    result.append(
                        {
                            "kind": "analysis",
                            "text": str(analysis.get("text", ""))[:500],
                            "evidence_ids": evidence_ids[:8],
                        }
                    )
            return result[:6]
    return []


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
        with closing(self.connect()) as connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY, state TEXT NOT NULL,
                    owner TEXT, lease_until REAL NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS turns (
                    id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
                    scope TEXT NOT NULL, question TEXT NOT NULL,
                    answer TEXT NOT NULL, messages TEXT NOT NULL, created REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS turns_by_session
                ON turns(session_id, created);
                CREATE TABLE IF NOT EXISTS evidence (
                    session_id TEXT, scope TEXT, id TEXT, payload TEXT NOT NULL,
                    PRIMARY KEY(session_id, scope, id)
                );
                CREATE TABLE IF NOT EXISTS session_meta (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, created REAL NOT NULL,
                    updated REAL NOT NULL, token_limit INTEGER NOT NULL,
                    preferences TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS model_requests (
                    id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
                    turn_id TEXT NOT NULL, reserved INTEGER NOT NULL,
                    status TEXT NOT NULL, input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS requests_by_session
                ON model_requests(session_id, turn_id);
            """)
            columns = {row[1] for row in connection.execute("PRAGMA table_info(turns)")}
            if "status" not in columns:
                connection.execute(
                    "ALTER TABLE turns ADD COLUMN status TEXT NOT NULL DEFAULT 'ready'"
                )
            connection.commit()

    def connect(self) -> sqlite3.Connection:
        """建立短生命周期连接。"""
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        return connection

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
        self, identifier: str, owner: str, state: dict[str, Any], release: bool = False
    ) -> None:
        """提交一个模型或工具步骤，终态同时写入对话档案。"""
        with closing(self.connect()) as connection, connection:
            changed = connection.execute(
                "UPDATE sessions SET state=?, owner=?, lease_until=? "
                "WHERE id=? AND owner=?",
                (
                    json.dumps(state, ensure_ascii=False),
                    None if release else owner,
                    0 if release else time.time() + 300,
                    identifier,
                    owner,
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
                messages = state["messages"]
                while (
                    len(json.dumps(messages, ensure_ascii=False))
                    > self.context_capacity
                ):
                    next_turn = next(
                        (
                            index
                            for index in range(1, len(messages))
                            if messages[index]["type"] == "human"
                        ),
                        None,
                    )
                    if next_turn is None:
                        break
                    messages = messages[next_turn:]
                state["messages"] = messages
                connection.execute(
                    "UPDATE sessions SET state=? WHERE id=?",
                    (json.dumps(state, ensure_ascii=False), identifier),
                )

    def recall(
        self, identifier: str, scope_id: str, query: str, limit: int = 5
    ) -> list[dict[str, Any]]:
        """在当前资料范围的历史问答中执行字面查找。"""
        if not 1 <= limit <= 10 or not 1 <= len(query.strip()) <= 200:
            raise ValueError("历史查找词需为 1–200 字符，limit 需为 1–10。")
        with closing(self.connect()) as connection:
            rows = connection.execute(
                "SELECT id,question,answer,created FROM turns "
                "WHERE session_id=? AND scope=? AND "
                "(instr(lower(question),lower(?))>0 "
                "OR instr(lower(answer),lower(?))>0) "
                "ORDER BY created DESC LIMIT ?",
                (identifier, scope_id, query, query, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def save_evidence(
        self, identifier: str, scope: str, evidence: dict[str, Any]
    ) -> None:
        """完整证据分表存储，避免每步重写全部历史正文。"""
        with closing(self.connect()) as connection, connection:
            connection.executemany(
                "INSERT OR REPLACE INTO evidence VALUES (?, ?, ?, ?)",
                [
                    (identifier, scope, key, json.dumps(value, ensure_ascii=False))
                    for key, value in evidence.items()
                ],
            )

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

    def list_sessions(self, limit: int = 30) -> list[dict[str, Any]]:
        """按最近活动返回会话；旧数据库的对话也可直接读取。"""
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
                "ORDER BY updated DESC,s.rowid DESC LIMIT ?",
                (limit,),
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
        for row in reversed(rows):
            item = dict(row)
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
        result = []
        for row in reversed(rows):
            events = []
            for message in json.loads(row["messages"]):
                data = message.get("data", {})
                if message.get("type") == "ai":
                    reasoning = data.get("additional_kwargs", {}).get(
                        "reasoning_content"
                    )
                    if reasoning:
                        events.append({"kind": "reasoning", "text": reasoning})
                    for call in data.get("tool_calls", []):
                        events.append(
                            {
                                "kind": "tool_call",
                                "name": call.get("name"),
                                "arguments": call.get("args", {}),
                            }
                        )
                elif message.get("type") == "tool":
                    events.append(
                        {
                            "kind": "tool_result",
                            "name": data.get("name"),
                            "text": str(data.get("content", ""))[:2000],
                        }
                    )
            result.append({"id": row["id"], "events": events})
        return result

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
            meta = connection.execute(
                "SELECT * FROM session_meta WHERE id=?", (identifier,)
            ).fetchone()
            rows = connection.execute(
                "SELECT turn_id,status,reserved,total_tokens FROM model_requests "
                "WHERE session_id=?",
                (identifier,),
            ).fetchall()
        current = [row for row in rows if row["turn_id"] == state.get("turn_id")]

        def held(items: list[Any]) -> int:
            return sum(row["reserved"] for row in items if row["status"] != "settled")

        settled = sum(
            row["total_tokens"] for row in current if row["status"] == "settled"
        )
        used = max(
            state.get("token_usage", {}).get("total_tokens", 0),
            state.get("budget_baseline", 0) + settled,
        ) + held(current)
        return {
            "turn_used": used,
            "turn_limit": state.get("limits", {}).get("tokens", 2000000),
            "session_used": sum(
                row["total_tokens"] for row in rows if row["status"] == "settled"
            )
            + held(rows),
            "session_limit": meta["token_limit"],
            "held_tokens": held(rows),
            "unconfirmed_requests": sum(row["status"] != "settled" for row in rows),
            "preferences": json.loads(meta["preferences"]),
        }

    def reserve_request(
        self,
        identifier: str,
        owner: str,
        state: dict[str, Any],
        request_id: str,
        expected: int,
    ) -> dict[str, Any] | None:
        """在同一会话执行租约下预留一次请求额度；不足时不发请求。"""
        budget = self.budget(identifier, state)
        for resource in ("turn", "session"):
            if budget[resource + "_used"] + expected > budget[resource + "_limit"]:
                return {"resource": resource + "_tokens", "needed": expected, **budget}
        with closing(self.connect()) as connection, connection:
            row = connection.execute(
                "SELECT owner FROM sessions WHERE id=?", (identifier,)
            ).fetchone()
            if not row or row[0] != owner:
                raise RuntimeError("会话执行权已失效，拒绝发起模型请求。")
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
