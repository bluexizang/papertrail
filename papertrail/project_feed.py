"""授权后在前台定时检查固定 arXiv 分类，问题、判断和匹配短语仅在本机使用。"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import secrets
import shlex
import sqlite3
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from threading import Event
from typing import Any
from urllib.parse import urlencode

from papertrail.config import PYTHON
from papertrail.projects import ProjectStore
from papertrail.scholarly import ARXIV_ID, ATOM, plain_text

_CATEGORIES = (
    "cs.LG",
    "cs.CV",
    "cs.CL",
    "cs.AI",
    "cs.IR",
    "cs.RO",
    "stat.ML",
    "eess.IV",
)
_HELP = (
    '/project feed 问题ID 判断ID cs.LG 间隔秒 次数 "影响短语"\n'
    "/project feed-status 问题ID · /project feed-stop 问题ID\n"
    "请先使用 /project watch 绑定问题关键词。间隔 60–604800 秒，次数 1–100。"
    "分类：" + "、".join(_CATEGORIES)
)
_INVALID = "授权已撤销、版本或追踪范围变化，停止请求。"
_FAILED = "分类请求失败，已计一次，未更新去重记录。"
_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS feed_previews(
    thread TEXT NOT NULL,question TEXT NOT NULL REFERENCES question_watches(item_id)
    ON DELETE CASCADE, token TEXT NOT NULL, fingerprint TEXT NOT NULL,
    expires REAL NOT NULL,PRIMARY KEY(thread,question))""",
    """CREATE TABLE IF NOT EXISTS feed_permissions(
    thread TEXT NOT NULL,question TEXT NOT NULL REFERENCES question_watches(item_id)
    ON DELETE CASCADE, claim TEXT NOT NULL, category TEXT NOT NULL,
    phrase TEXT NOT NULL,
    period INTEGER NOT NULL, budget INTEGER NOT NULL, fingerprint TEXT NOT NULL,
    generation TEXT NOT NULL,active INTEGER NOT NULL,used INTEGER NOT NULL,
    due REAL NOT NULL,PRIMARY KEY(thread,question))""",
    """CREATE TABLE IF NOT EXISTS feed_notices(
    thread TEXT NOT NULL,question TEXT NOT NULL REFERENCES question_watches(item_id)
    ON DELETE CASCADE,rule TEXT NOT NULL,source TEXT NOT NULL,notice TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY(thread,question,rule,source))""",
)
Row = dict[str, Any]


def _now() -> float:
    """持久化时间使用 UTC Unix 秒，测试可注入受控时钟。"""
    return time.time()


def _digest(values: list[Any]) -> str:
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def _schema(db: sqlite3.Connection) -> None:
    """按需建表。取消原问题追踪时同时撤销该问题下所有会话授权。"""
    for sql in _SCHEMA:
        db.execute(sql)


def _line(value: str) -> str:
    """禁止终端控制符和换行拼接伪命令。"""
    if not value.strip() or not value.isprintable():
        raise ValueError("关键词与影响短语必须是非空单行文本。")
    return value.strip()


def _binding(
    db: sqlite3.Connection,
    thread: str,
    question: str,
    claim: str,
    category: str,
    phrase: str,
    period: int,
    budget: int,
) -> Row:
    """校验问题、已有判断、手动追踪与授权参数，返回不可外发的本机条件。"""
    if (
        not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]{0,63}", thread)
        or not re.fullmatch(r"[a-f0-9]{12}", question)
        or category not in _CATEGORIES
        or not 60 <= period <= 604800
        or not 1 <= budget <= 100
        or not 2 <= len(_line(phrase)) <= 120
    ):
        raise ValueError(_HELP)
    row = db.execute(
        "SELECT project_id FROM project_threads WHERE thread_id=?", (thread,)
    ).fetchone()
    if not row:
        raise ValueError("请先绑定项目。")
    project = row[0]
    q = ProjectStore._latest(db, project, question)
    c = ProjectStore._latest(db, project, claim)
    watch = db.execute(
        "SELECT * FROM question_watches WHERE project_id=? AND item_id=?",
        (project, question),
    ).fetchone()
    if (
        not watch
        or watch["version"] != q["version"]
        or q["kind"] != "question"
        or c["kind"] not in {"decision", "finding", "hypothesis", "failure"}
    ):
        raise ValueError("需有效的问题追踪和当前项目的判断。")
    for item in (q, c):
        if db.execute(
            """SELECT 1 FROM retired_notes WHERE item_id=? AND version=?
            UNION ALL SELECT 1 FROM pending_claims WHERE id=?
            UNION ALL SELECT 1 FROM source_invalidations WHERE item_id=? LIMIT 1""",
            (item["id"], item["version"], item["id"], item["id"]),
        ).fetchone():
            raise ValueError("问题或判断已停用、待复核。")
    keyword = _line(watch["keyword"])
    if keyword.casefold() == phrase.casefold():
        raise ValueError("影响短语需要提供不同于追踪关键词的条件。")
    review = db.execute(
        "SELECT coalesce(max(seq),0) FROM finding_reviews WHERE item_id=?", (claim,)
    ).fetchone()[0]
    rule = _digest(
        [
            project,
            thread,
            question,
            q["version"],
            claim,
            c["version"],
            review,
            watch["field"],
            keyword,
            category,
            phrase,
        ]
    )
    return {
        "fingerprint": _digest([rule, period, budget]),
        "rule": rule,
        "keyword": keyword,
        "qv": q["version"],
        "cv": c["version"],
    }


def _active(
    db: sqlite3.Connection, thread: str, question: str, generation: str | None = None
) -> Row:
    """重新验证授权代次，禁止旧执行器在停订后接管新的授权。"""
    if not db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='feed_permissions'"
    ).fetchone():
        raise ValueError(_INVALID)
    row = db.execute(
        "SELECT * FROM feed_permissions WHERE thread=? AND question=?",
        (thread, question),
    ).fetchone()
    if not row or not row["active"] or (generation and generation != row["generation"]):
        raise ValueError(_INVALID)
    data = _binding(
        db,
        thread,
        question,
        row["claim"],
        row["category"],
        row["phrase"],
        row["period"],
        row["budget"],
    )
    if data["fingerprint"] != row["fingerprint"]:
        raise ValueError(_INVALID)
    return {**dict(row), **data}


def feed_command(store: ProjectStore, thread_id: str, args: list[str]) -> str:
    """在终端授权、撤销或查看记录，命令本身永不联网。

    Parameters
    ----------
    store, thread_id
        项目库和当前会话。
    args
        含 feed、feed-save、feed-status 或 feed-stop 的分词命令。
    """
    if args in (["feed"], ["feed", "--help"]):
        return _HELP
    if len(args) < 2:
        raise ValueError(_HELP)
    action = args[0]
    with store._transaction(write=True) as db:
        _schema(db)
        if action in {"feed-stop", "feed-status"} and len(args) == 2:
            key = (thread_id, args[1])
            if action == "feed-stop":
                db.execute(
                    "DELETE FROM feed_previews WHERE thread=? AND question=?", key
                )
                db.execute(
                    "UPDATE feed_permissions SET active=0 "
                    "WHERE thread=? AND question=?",
                    key,
                )
                return "本会话该问题已停订，未发送请求不再执行，已发出的响应将被丢弃。"
            data = _active(db, *key)
            notes = db.execute(
                """SELECT created_at,notice FROM feed_notices
                WHERE thread=? AND question=? AND rule=?
                ORDER BY rowid DESC LIMIT 20""",
                (*key, data["rule"]),
            )
            return "\n".join(
                [
                    f"分类 {data['category']} · 已使用 "
                    f"{data['used']}/{data['budget']} 次"
                    f" · 间隔 {data['period']} 秒 · 最近最多 20 条提醒",
                    *(f"{r[0]} UTC · {r[1]}" for r in notes),
                ]
            )
        save = action == "feed-save"
        fields = args[2:] if save else args[1:]
        if action not in {"feed", "feed-save"} or len(fields) != 6:
            raise ValueError(_HELP)
        question, claim, category, delay, count, phrase = fields
        if not re.fullmatch("[0-9]{1,6}", delay) or not re.fullmatch(
            "[0-9]{1,3}", count
        ):
            raise ValueError(_HELP)
        period, budget = int(delay), int(count)
        phrase = _line(phrase)
        data = _binding(
            db, thread_id, question, claim, category, phrase, period, budget
        )
        key = (thread_id, question)
        digest = data["fingerprint"]
        if not save:
            token = secrets.token_hex(12)
            db.execute(
                "INSERT OR REPLACE INTO feed_previews VALUES(?,?,?,?,?)",
                (*key, token, digest, _now() + 600),
            )
            return (
                f"拟授权 · 问题 {question} v{data['qv']} · 判断 {claim} v{data['cv']}\n"
                f"本机同句匹配 · {data['keyword']} + {phrase}\n"
                f"仅向 https://export.arxiv.org/api/query 查询 {category} "
                "最近 50 条摘要，"
                f"服务可见分类及网络地址。问题正文、判断和匹配词不发送。\n"
                f"每 {period} 秒，最多 {budget} 次，失败计次。"
                "确认后替换本会话该问题旧授权，需另行启动前台脚本。十分钟内确认：\n"
                + shlex.join(["/project", "feed-save", token, *fields])
            )
        ok = db.execute(
            """DELETE FROM feed_previews WHERE thread=? AND question=?
            AND token=? AND fingerprint=? AND expires>?""",
            (*key, args[1], digest, _now()),
        )
        if ok.rowcount != 1:
            raise ValueError("授权预览已变化或过期，请重新预览。")
        db.execute(
            """INSERT OR REPLACE INTO feed_permissions
            VALUES(?,?,?,?,?,?,?,?,?,1,0,0)""",
            (
                *key,
                claim,
                category,
                phrase,
                period,
                budget,
                digest,
                secrets.token_hex(16),
            ),
        )
        return (
            f"已授权，未联网。会话 {thread_id} · 问题 {question}。"
            f"在项目根目录用 PowerShell 手动启动：\n"
            f"& '{PYTHON}' -B scripts/project_feed.py --thread {thread_id} "
            f"--question {question} --online\n"
            f"撤销用 /project feed-stop {question}"
        )


def _connection() -> http.client.HTTPConnection:
    """只允许固定 HTTPS 站点，禁止环境代理、任意 URL、跳转或下载附件。"""
    return http.client.HTTPSConnection("export.arxiv.org", timeout=12)


def _fetch(
    category: str, store: ProjectStore, thread: str, question: str, generation: str
) -> list[tuple[str, str, str]]:
    """只发送固定分类参数；拒绝错误页、外部实体及非预期来源的条目。"""
    if category not in _CATEGORIES:
        raise ValueError(_INVALID)
    url = "/api/query?" + urlencode(
        {
            "search_query": "cat:" + category,
            "max_results": 50,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
    )
    try:
        with closing(_connection()) as conn:
            conn.connect()
            # 连接准备和等待响应时均不占写锁，只将实际发出请求与停订串行化。
            with store._transaction(write=True) as db:
                _active(db, thread, question, generation)
                conn.request(
                    "GET",
                    url,
                    headers={
                        "Accept": "application/atom+xml",
                        "User-Agent": "PaperTrail local research reader",
                    },
                )
            with conn.getresponse() as reply:
                if reply.status != 200 or reply.headers.get_content_type() not in {
                    "application/atom+xml",
                    "application/xml",
                    "text/xml",
                }:
                    raise ValueError
                raw = reply.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError
        text = raw.decode("utf-8-sig")
        if re.search(r"<!DOCTYPE|<!ENTITY|\x00", text, re.I):
            raise ValueError
        document = ET.fromstring(text)
        if document.tag != "{" + ATOM["a"] + "}feed":
            raise ValueError
        papers = []
        entries = document.findall("a:entry", ATOM)
        if len(entries) > 50:
            raise ValueError
        for entry in entries:
            if category not in {
                node.get("term") for node in entry.findall("a:category", ATOM)
            }:
                continue
            src = entry.findtext("a:id", "", ATOM).strip()
            prefix = re.fullmatch(
                r"https?://arxiv\.org/abs/([a-zA-Z0-9./-]{1,64})", src
            )
            if not prefix or not ARXIV_ID.fullmatch(prefix[1]):
                continue
            title = plain_text(entry.findtext("a:title", "", ATOM))
            abstract = plain_text(entry.findtext("a:summary", "", ATOM))
            if (
                title
                and abstract
                and len(title) <= 500
                and len(abstract) <= 12000
                and title.isprintable()
                and abstract.isprintable()
            ):
                papers.append((prefix[1], title, abstract))
        return papers
    except (ValueError, OSError, http.client.HTTPException, ET.ParseError):
        raise ValueError(_FAILED) from None


def _matches(data: Row, papers: list[tuple[str, str, str]]) -> list[tuple[str, str]]:
    """按同句双短语生成待核对线索，只记录原句、版本化标识及其出处。"""

    def pattern(text: str) -> re.Pattern[str]:
        return re.compile(
            r"(?<![a-zA-Z0-9_])" + re.escape(text) + r"(?![a-zA-Z0-9_])", re.I
        )

    topic, impact = pattern(data["keyword"]), pattern(data["phrase"])
    results = []
    for identifier, title, abstract in papers:
        for sentence in re.split(r"(?<=[.!?。！？])\s+|[。！？]", abstract):
            if (
                len(sentence) > 700
                or not topic.search(sentence)
                or not impact.search(sentence)
            ):
                continue
            source = f"https://arxiv.org/abs/{identifier}"
            notice = (
                f"观点待复核 · 问题 {data['question']} v{data['qv']} · "
                f"判断 {data['claim']} v{data['cv']} · {title} · {source} · "
                f"摘要原句「{sentence}」 · 仅同句命中，未改动判断。"
            )
            results.append((identifier, notice))
            break
    return results


def _rate_directory() -> Path:
    """默认同一系统账户共用时钟，可与常规检索指定同一共享目录。"""
    shared = os.getenv("PAPERTRAIL_SCHOLARLY_RATE_DIR")
    return Path(shared).resolve() if shared else Path.home() / ".papertrail" / "rate"


def _check(
    store: ProjectStore, thread: str, question: str, generation: str
) -> tuple[float, str]:
    """避免等待时持有项目写锁，所有本机订阅在独立数据库竞争同一个连接名额。"""
    with store._transaction() as db:
        data = _active(db, thread, question, generation)
    if data["used"] >= data["budget"]:
        return -1, "授权次数已用尽。"
    delay = data["due"] - _now()
    if delay > 0:
        return delay, ""
    root = _rate_directory()
    root.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(root / "arxiv.guard.sqlite3", timeout=0)) as guard:
        try:
            guard.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower():
                return 0.25, ""
            raise
        with closing(sqlite3.connect(root / "clock.sqlite3")) as clock:
            clock.execute(
                "CREATE TABLE IF NOT EXISTS request_clock "
                "(provider TEXT PRIMARY KEY, last_request REAL NOT NULL)"
            )
            previous = clock.execute(
                "SELECT last_request FROM request_clock WHERE provider='arxiv'"
            ).fetchone()
            if previous and (delay := previous[0] + 3.1 - _now()) > 0:
                return delay, ""
            return _reserved_check(store, thread, question, generation, clock)


def _reserved_check(
    store: ProjectStore,
    thread: str,
    question: str,
    generation: str,
    clock: sqlite3.Connection,
) -> tuple[float, str]:
    """先原子占用一次预算，不在网络等待期间阻塞停订，结果写入前重新核验。"""
    key = (thread, question)
    with store._transaction(write=True) as db:
        data = _active(db, *key, generation)
        if data["used"] >= data["budget"]:
            return -1, "授权次数已用尽。"
        now = _now()
        wait = data["due"] - now
        if wait > 0:
            return wait, ""
        db.execute(
            "UPDATE feed_permissions SET used=used+1,due=? "
            "WHERE thread=? AND question=?",
            (now + data["period"], *key),
        )
    with store._transaction() as db:
        _active(db, *key, generation)

    def mark() -> None:
        with clock:
            clock.execute(
                "INSERT OR REPLACE INTO request_clock VALUES('arxiv',?)", (_now(),)
            )

    mark()
    try:
        matches = _matches(data, _fetch(data["category"], store, *key, generation))
    except ValueError:
        with store._transaction() as db:
            _active(db, *key, generation)
        return 0, _FAILED
    finally:
        mark()
    added = []
    with store._transaction(write=True) as db:
        _active(db, *key, generation)
        for identifier, notice in matches:
            inserted = db.execute(
                """INSERT OR IGNORE INTO feed_notices
                (thread,question,rule,source,notice) VALUES(?,?,?,?,?)""",
                (*key, data["rule"], identifier, notice),
            )
            if inserted.rowcount:
                added.append(notice)
    return 0, "\n".join(
        [f"检查 {data['used'] + 1}/{data['budget']} · 新增提醒 {len(added)}", *added]
    )


def run_feed(
    store: ProjectStore, thread: str, question: str, stop: Event
) -> Iterator[str]:
    """执行一份现有授权，在前台等待下一次检查，退出后不创建常驻进程。

    Parameters
    ----------
    store, thread, question
        当前项目库、已授权的会话及问题编号。
    stop
        调用方的本机退出信号，仅终止本次执行，授权撤销使用 feed-stop。

    Yields
    ------
    str
        每次检查结果和新提醒，后续可用 feed-status 在本机查看。
    """
    with store._transaction() as db:
        generation = _active(db, thread, question)["generation"]
    while not stop.is_set():
        wait, text = _check(store, thread, question, generation)
        if text:
            yield text
        if wait < 0 or stop.wait(min(wait, 1.0)):
            break
