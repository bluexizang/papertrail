"""用当前项目和单篇授权托管本地规则复核，断点不复制整段原文。"""

from __future__ import annotations

import asyncio
import json
import re
import secrets
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from papertrail.citations import compact_text
from papertrail.evidence_ranking import SELECTED, EvidenceRanker
from papertrail.project_reading import (
    _hash,
    _quote,
    reading_passages,
    selection_command,
)
from papertrail.projects import ProjectStore
from papertrail.review_agents import ReviewBudget, run_review

Row = dict[str, Any]
_HELP = (
    "/project review-agents single|team 论文ID 问题\n"
    "/project review-agents resume 任务ID\n"
    "single 串行共享回执，team 独立阅读和反查。单篇简单事实题只读。"
    "仅本机规则，输出候选摘录。已完成任务可重开。"
)
_INVALID = "任务不存在或不属于当前项目和会话。"
_STALE = "任务断点、论文版本或复核配置已变化，请重新发起复核。"
_RACE = "另一执行已更新该任务，请重新续跑。"
_SCHEMA = """
CREATE TABLE IF NOT EXISTS project_review_runs (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    paper_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    snapshot TEXT NOT NULL,
    digest TEXT NOT NULL,
    FOREIGN KEY (project_id, thread_id)
        REFERENCES project_threads(project_id, thread_id)
)
"""


def _citations(state: Row) -> Iterator[Row]:
    """遍历提案、已核验摘录和去重后的合并结果。"""
    for group in ("drafts", "done"):
        for citations in state[group].values():
            yield from citations
    yield from state["result"].get("citations", [])


def _references(state: Row, parts: dict[str, str], *, restore: bool) -> None:
    """在断点副本上双向转换原文前缀与规范化摘录位置。"""
    for receipt in state["receipts"]:
        for item in receipt["items"]:
            text = parts[item["chunk_id"]]
            if restore:
                item["text"] = text[: item.pop("length")]
            else:
                prefix = item.pop("text")
                if not text.startswith(prefix):
                    raise ValueError(_STALE)
                item["length"] = len(prefix)
    for citation in _citations(state):
        text = compact_text(parts[citation["chunk_id"]])
        if restore:
            start, stop = citation.pop("span")
            citation["quote"] = text[start:stop]
        elif "quote" in citation:
            # 合并结果可能与角色完成记录引用同一字典。
            quote = citation.pop("quote")
            begin = text.index(quote)
            citation["span"] = [begin, begin + len(quote)]


def _span(text: str, quote: str) -> tuple[int, int]:
    """将空白规范化后的精确摘录映射回原始字符区间。"""
    pattern = r"\s+".join(re.escape(word) for word in quote.split())
    match = re.search(pattern, text)
    if not match or len(quote) < 8:
        raise ValueError(_STALE)
    return match.span()


@dataclass
class _Task:
    """一次调用仅持有 ID 与版本，不保留跨线程 SQLite 连接。"""

    store: ProjectStore
    project: str
    thread: str
    task: str
    paper: str
    version: str
    parts: dict[str, str]
    revision: int = 0

    @property
    def owner(self) -> tuple[str, ...]:
        return self.task, self.project, self.thread, self.paper

    @property
    def source(self) -> str:
        """绑定同篇不同任务、定位版本及排序器配置。"""
        return _hash(["project-review-v1", self.owner, self.version, SELECTED])

    async def save(self, state: Row) -> None:
        """在单次短事务内核对绑定和上一版，避免并发续跑覆盖。"""
        _references(state, self.parts, restore=False)
        body = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
        new = self.revision + 1
        digest = _hash([self.source, new, body])
        with self.store._transaction(write=True) as db:
            self.store._check_binding(db, self.project, self.thread)
            if not self.revision:
                db.execute(_SCHEMA)
                db.execute(
                    "INSERT INTO project_review_runs "
                    "(id,project_id,thread_id,paper_id,revision,snapshot,digest) "
                    "VALUES(?,?,?,?,?,?,?)",
                    (*self.owner, new, body, digest),
                )
            elif not db.execute(
                "UPDATE project_review_runs SET revision=?,snapshot=?,digest=? "
                "WHERE id=? AND project_id=? AND thread_id=? AND paper_id=? "
                "AND revision=?",
                (new, body, digest, *self.owner, self.revision),
            ).rowcount:
                raise ValueError(_RACE)
        self.revision = new

    def load(self) -> Row:
        """授权和原文版本校验后，再恢复业务断点。"""
        with self.store._transaction() as db:
            self.store._check_binding(db, self.project, self.thread)
            row = db.execute(
                "SELECT revision,snapshot,digest FROM project_review_runs "
                "WHERE id=? AND project_id=? AND thread_id=? AND paper_id=?",
                self.owner,
            ).fetchone()
        if not row:
            raise ValueError(_INVALID)
        self.revision, body, digest = row
        if digest != _hash([self.source, self.revision, body]):
            raise ValueError(_STALE)
        try:
            state = json.loads(body)
            if state["source_version"] != self.source or state["paper_ids"] != [
                self.paper
            ]:
                raise ValueError(_STALE)
            _references(state, self.parts, restore=True)
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(_STALE) from exc
        return state

    async def run(self, mode: str, question: str, resume: Row | None) -> Row:
        """仅在实际需要检索时构建本次调用的单篇内存索引。"""
        ranker = None

        async def search(query: str, ids: list[str], top_k: int) -> list[Row]:
            nonlocal ranker
            if ids != [self.paper]:
                raise ValueError("检索超出授权。")
            if ranker is None:
                ranker = EvidenceRanker(self.parts)
            return [
                {"paper_id": self.paper, "chunk_id": key, "text": self.parts[key]}
                for key in ranker.rank(query, top_k)
            ]

        limits = dict(resume["budget"]) if resume else {}
        if resume and resume["status"] == "paused":
            # 明示续跑时只补足下个批次，不清空失败消耗。
            kind = resume["error"].split()[0]
            if kind not in ("calls", "decisions"):
                raise ValueError(_STALE)
            active = set(resume["roles"]) - resume["done"].keys()
            count = (
                len(resume["pending"])
                if kind == "calls"
                else len(active - resume["pending"].keys() - resume["drafts"].keys())
            )
            if mode == "single":
                count = 1
            limits["max_" + kind] = resume["usage"][kind] + count
        return await run_review(
            question,
            [self.paper],
            mode=mode,
            search=search,
            source_version=self.source,
            budget=ReviewBudget(**limits),
            resume=resume,
            save=self.save,
        )


def _find_task(
    store: ProjectStore,
    project: str,
    thread: str,
    allowed: list[str] | None,
    task: str | None = None,
) -> tuple[str, str] | None:
    """只查当前会话的任务号与论文号，未指定任务时找最近获准的一项。"""
    with store._transaction() as db:
        store._check_binding(db, project, thread)
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='project_review_runs'"
        ).fetchone():
            return None
        sql = (
            "SELECT id,paper_id FROM project_review_runs "
            "WHERE project_id=? AND thread_id=?"
        )
        parameters = [project, thread]
        if task:
            sql += " AND id=?"
            parameters.append(task)
        for key, paper in db.execute(sql + " ORDER BY rowid DESC", parameters):
            if not re.fullmatch("[0-9a-f]{24}", key):
                continue
            if allowed is None or paper in allowed:
                return key, paper
            if task:
                raise ValueError("论文不在当前资料范围内。")
    return None


def _render(task: _Task, state: Row, rows: list[Row]) -> str:
    """展示本轮限定证据、角色重叠与可复制定位命令。"""
    usage, budget = state["usage"], state["budget"]
    counts = {role: [] for role in state["roles"]}
    for receipt in state["receipts"]:
        counts[receipt["role"]].extend(i["chunk_id"] for i in receipt["items"])
    common = set(counts["reader"]) & set(counts.get("counter", []))
    reads = [key for keys in counts.values() for key in keys]
    labels = {"reader": "阅读", "counter": "反证"}
    lines = [
        f"研究复核 · 任务 {task.task} · {state['status']}",
        f"本机规则 · {state['mode']} · 论文 {task.paper} · {state['question']}",
        f"预算 · 检索 {usage['calls']}/{budget['max_calls']}"
        f" · 每次最多 {budget['top_k']} 段"
        f" · 决策 {usage['decisions']}/{budget['max_decisions']}"
        f" · 原文 {usage['chars']}/{budget['max_chars']} 字符",
        "角色 · "
        + "，".join(f"{labels[r]}角色 {len(keys)} 段次" for r, keys in counts.items())
        + f" · 跨角色重叠 {len(common)} 段"
        + f" · 题内重复 {len(reads) - len(set(reads))} 次",
        f"/project review-agents resume {task.task}",
    ]
    if state["status"] != "completed":
        lines.append(state["error"])
        if state["status"] == "paused":
            lines.append("执行上述续跑命令会补足下一批所需的本机规则额度。")
        return "\n".join(lines)
    lines.append(state["result"]["summary"])
    lines.append("仅核对出处。通用反查词可能命中无关段落，请逐段核实。")
    positions = {row["chunk_id"]: i for i, row in enumerate(rows, 1)}
    for c in state["result"]["citations"]:
        number = positions[c["chunk_id"]]
        row = rows[number - 1]
        start, stop = _span(row["text"], c["quote"])
        origin = "、".join(
            labels[r]
            for r in state["roles"]
            if any(
                i["chunk_id"] == c["chunk_id"] and i["quote"] == c["quote"]
                for i in state["done"][r]
            )
        )
        lines.extend(
            [
                f"{origin}候选 · " + _quote(row, number, start, stop),
                selection_command(
                    task.version, task.paper, number, start, stop, "批判"
                ),
            ]
        )
    return "\n".join(lines)


def review_agents_command(
    store: ProjectStore, thread_id: str, args: list[str], allowed: list[str] | None
) -> str:
    """从同步工作线程启动或恢复已授权的单篇本机复核。

    Parameters
    ----------
    store, thread_id
        当前项目存储与发起会话。
    args
        用 split(maxsplit=3) 保留完整问题，或提供 resume 和任务编号。
    allowed
        当前有效论文范围。None 代表未限定，空列表拒绝读取。

    Returns
    -------
    str
        仅返回通过当前授权和版本检查的任务状态及原文选区。
    """
    project = store.current(thread_id)
    if not project:
        raise ValueError("请先绑定研究项目。")
    pid = project["id"]
    if args == ["review-agents"]:
        latest = _find_task(store, pid, thread_id, allowed)
        if latest:
            return (
                _HELP
                + "\n当前范围最近创建的任务"
                + f"\n/project review-agents resume {latest[0]}"
            )
        return _HELP
    if args == ["review-agents", "--help"]:
        return _HELP
    resume = None
    if len(args) == 3 and args[:2] == ["review-agents", "resume"]:
        task_id = args[2]
        if not re.fullmatch("[a-f0-9]{24}", task_id):
            raise ValueError(_HELP)
        found = _find_task(store, pid, thread_id, allowed, task_id)
        if not found:
            raise ValueError(_INVALID)
        _, paper = found
    elif (
        len(args) == 4 and args[0] == "review-agents" and args[1] in ("single", "team")
    ):
        _, mode, paper, question = args
        if not 1 <= len(question.strip()) <= 2000 or not question.isprintable():
            raise ValueError("问题须为 1 至 2000 个可打印字符。")
        task_id = secrets.token_hex(12)
    else:
        raise ValueError(_HELP)
    rows = reading_passages(store, paper, allowed)
    if not rows:
        raise ValueError("当前范围内没有可用原文。")
    version = _hash([pid, thread_id, rows])
    task = _Task(
        store,
        pid,
        thread_id,
        task_id,
        paper,
        version,
        {r["chunk_id"]: r["text"] for r in rows},
    )
    if args[1] == "resume":
        resume = task.load()
        mode, question = resume["mode"], resume["question"]
    state = asyncio.run(task.run(mode, question, resume))
    current = reading_passages(store, paper, allowed)
    if (
        _hash([pid, thread_id, current]) != version
        or store.current(thread_id) != project
    ):
        raise ValueError(_STALE)
    return _render(task, state, current)
