"""在显式论文范围内，按同一总预算串行复核或独立采集再合并。"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any, Literal

from langchain_core.runnables import Runnable, RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from papertrail.citations import Citation, compact_text
from papertrail.claim_review import passage_digest
from papertrail.review_counterevidence import CounterIndex
from papertrail.review_policy import local_decision, roles_for

Snapshot = dict[str, Any]
Search = Callable[[str, list[str], int], Awaitable[list[dict[str, Any]]]]
Save = Callable[[Snapshot], Awaitable[None]]


@dataclass(frozen=True)
class ReviewBudget:
    """共享总量限制，字符数按实际进入回执的原文累计。"""

    max_calls: int = 4
    top_k: int = 3
    max_chars: int = 12_000
    max_decisions: int = 6

    def __post_init__(self) -> None:
        if any(type(n) is not int or n <= 0 for n in asdict(self).values()):
            raise ValueError("复核预算必须为正整数。")
        if self.top_k > 8:
            raise ValueError("每次检索最多返回 8 段。")


class _Search(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    action: Literal["search"]
    query: str = Field(min_length=1, max_length=2000)


class _Stop(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["stop"]
    citations: list[Citation] = Field(max_length=16)


_DECISION = TypeAdapter(_Search | _Stop)


def _digest(data: Any) -> str:
    """按稳定 JSON 格式检查断点意外变更，不作为授权凭据。"""
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def _active(state: Snapshot) -> list[str]:
    """单上下文等待读取结束再反查，独立上下文可并行。"""
    remaining = [r for r in state["roles"] if r not in state["done"]]
    return remaining[:1] if state["mode"] == "single" else remaining


def _remaining(state: Snapshot, role: str) -> int:
    """预分原文字数，避免先完成的角色占用另一角色的上下文。"""
    used = sum(
        len(item["text"])
        for receipt in state["receipts"]
        if receipt["role"] == role
        for item in receipt["items"]
    )
    return state["budget"]["max_chars"] // len(state["roles"]) - used


def _view(state: Snapshot, role: str) -> Snapshot:
    """只复制可见字段，避免策略改写范围、预算或其他分支。"""
    visible = [
        r for r in state["receipts"] if state["mode"] == "single" or r["role"] == role
    ]
    return deepcopy(
        {
            "role": role,
            "question": state["question"],
            "paper_ids": state["paper_ids"],
            "receipts": visible,
            "can_search": sum(r["role"] == role for r in visible) < 2
            and _remaining(state, role) >= 8,
        }
    )


def _receipt(state: Snapshot, role: str, rows: list[dict[str, Any]]) -> Snapshot:
    """验证返回范围和原文一致性后才允许策略看到结果。"""
    if not isinstance(rows, list) or len(rows) > state["budget"]["top_k"]:
        raise ValueError("非法回执数量。")
    known = {i["chunk_id"]: i["digest"] for r in state["receipts"] for i in r["items"]}
    items = []
    remaining = _remaining(state, role)
    slots = min(len(rows), remaining // 8)
    truncated = slots < len(rows)
    for index, row in enumerate(rows):
        item = {k: row[k] for k in ("paper_id", "chunk_id", "text")}
        if not all(isinstance(v, str) and v.strip() for v in item.values()):
            raise ValueError("原文回执缺少有效标识或正文。")
        if item["paper_id"] not in state["paper_ids"]:
            raise ValueError("结果超出论文范围。")
        key = item["chunk_id"]
        digest = passage_digest(item)
        if known.setdefault(key, digest) != digest:
            raise ValueError("同一片段的原文发生变化。")
        if index >= slots:
            continue
        limit = remaining // (slots - index)
        truncated |= len(item["text"]) > limit
        item["text"] = item["text"][:limit]
        remaining -= len(item["text"])
        items.append({**item, "digest": digest})
    return {
        "role": role,
        "query": state["pending"][role],
        "step": 1 + sum(r["role"] == role for r in state["receipts"]),
        "items": items,
        "truncated": truncated,
    }


def _verify(state: Snapshot, role: str, proposed: list[Snapshot]) -> list[Snapshot]:
    """只承认本角色实际读取且逐字匹配的原文，不推断支持或反驳。"""
    items = [i for r in state["receipts"] if r["role"] == role for i in r["items"]]
    verified = []
    for citation in proposed:
        quote = compact_text(citation["quote"])
        match = next(
            (
                i
                for i in items
                if i["chunk_id"] == citation["chunk_id"]
                and quote in compact_text(i["text"])
            ),
            None,
        )
        if len(quote) < 8 or not match:
            raise ValueError("摘录未通过本角色原文核验。")
        verified.append(
            {
                "role": role,
                "paper_id": match["paper_id"],
                "chunk_id": match["chunk_id"],
                "quote": quote,
            }
        )
    return verified


@dataclass
class _Coordinator:
    """所有写操作由协调器串行处理，角色与工具只得到输入副本。"""

    policy: Runnable
    search: Search | CounterIndex
    save: Save | None

    async def checkpoint(self, state: Snapshot) -> Snapshot:
        """持久化完整业务断点，调用方写入失败时直接中止。"""
        state.pop("checksum", None)
        state["checksum"] = _digest(state)
        if self.save:
            await self.save(deepcopy(state))
        return state

    async def _batch(
        self,
        state: Snapshot,
        roles: list[str],
        kind: str,
        invoke: Callable[[str], Awaitable[Any]],
        accept: Callable[[str, Any], None],
    ) -> Snapshot:
        """批量预扣，逐项落盘，失败不回滚其他项，取消时回收余下任务。"""
        if state["usage"][kind] + len(roles) > state["budget"]["max_" + kind]:
            state.update(status="paused", error=f"{kind} 额度不足，请追加后续跑。")
            return await self.checkpoint(state)
        state["usage"][kind] += len(roles)
        await self.checkpoint(state)

        async def attempt(role: str) -> tuple[str, Any]:
            try:
                return role, await invoke(role)
            except Exception as exc:
                return role, exc

        tasks = [asyncio.create_task(attempt(role)) for role in roles]
        try:
            for finished in asyncio.as_completed(tasks):
                role, output = await finished
                try:
                    if isinstance(output, Exception):
                        raise output
                    accept(role, output)
                except Exception as exc:
                    state.update(
                        status="failed",
                        error=f"{role} {kind} 失败（{type(exc).__name__}）。",
                    )
                await self.checkpoint(state)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        return state

    async def allocate(self, state: Snapshot) -> Snapshot:
        """每个待分配角色只获得一次策略调用，已有提案不重复请求。"""
        if state["budget"]["max_chars"] < 8 * len(state["roles"]):
            state.update(status="paused", error="每个角色至少需 8 字原文额度。")
            return await self.checkpoint(state)
        views = {
            r: _view(state, r)
            for r in _active(state)
            if r not in state["pending"] and r not in state["drafts"]
        }

        async def invoke(role: str) -> Any:
            return await self.policy.ainvoke(deepcopy(views[role]))

        def accept(role: str, raw: Any) -> None:
            action = _DECISION.validate_python(raw)
            if isinstance(action, _Stop):
                if not any(r["role"] == role for r in state["receipts"]):
                    raise ValueError("角色尚未执行本轮检索。")
                state["drafts"][role] = [c.model_dump() for c in action.citations]
                return
            if not views[role]["can_search"] or any(
                r["role"] == role and r["query"] == action.query
                for r in state["receipts"]
            ):
                raise ValueError("重复或超出角色检索上限。")
            state["pending"][role] = action.query

        return await self._batch(state, list(views), "decisions", invoke, accept)

    async def collect(self, state: Snapshot) -> Snapshot:
        """只调注入的异步只读检索器，按固定角色顺序整理回执。"""
        roles = [r for r in _active(state) if r in state["pending"]]
        if not roles:
            return state

        async def invoke(role: str) -> Any:
            if isinstance(self.search, CounterIndex):
                return await self.search.select(
                    state["question"],
                    state["pending"][role],
                    role,
                    state["budget"]["top_k"],
                    paired="counter" in state["roles"],
                    seen={
                        i["chunk_id"]
                        for r in state["receipts"]
                        if r["role"] == role
                        for i in r["items"]
                    },
                )
            return await self.search(
                state["pending"][role],
                list(state["paper_ids"]),
                state["budget"]["top_k"],
            )

        def accept(role: str, rows: Any) -> None:
            receipt = _receipt(state, role, rows)
            state["usage"]["chars"] += sum(len(i["text"]) for i in receipt["items"])
            state["receipts"].append(receipt)
            state["receipts"].sort(
                key=lambda r: (state["roles"].index(r["role"]), r["step"])
            )
            del state["pending"][role]

        return await self._batch(state, roles, "calls", invoke, accept)

    async def verify(self, state: Snapshot) -> Snapshot:
        """拒绝跨角色引用，失败后仅重做对应提案。"""
        for role in list(state["drafts"]):
            try:
                state["done"][role] = _verify(state, role, state["drafts"].pop(role))
            except ValueError as exc:
                state.update(status="failed", error=f"{role} {exc}")
        return await self.checkpoint(state)

    async def merge(self, state: Snapshot) -> Snapshot:
        """按角色顺序去重，明确区分候选反例与已证伪结论。"""
        citations = []
        seen = set()
        for role in state["roles"]:
            for item in state["done"][role]:
                key = (item["chunk_id"], item["quote"])
                if key not in seen:
                    seen.add(key)
                    citations.append(item)
        summary = (
            f"已核对 {len(citations)} 条原文摘录，语义与结论需另行判断。"
            if citations
            else "未取得可核对摘录，证据不足。"
        )
        if "counter" in state["roles"] and not state["done"]["counter"]:
            summary += "反证检索未提交摘录，不能据此排除反例。"
        if any(r["truncated"] for r in state["receipts"]):
            summary += "部分原文受字符额度限制，仅核对可见摘录。"
        state.update(
            status="completed", result={"summary": summary, "citations": citations}
        )
        return await self.checkpoint(state)

    async def run(self, state: Snapshot) -> Snapshot:
        """由 LangGraph 控制依赖、暂停、失败和合并时机。"""
        graph = StateGraph(dict)
        graph.add_edge(START, "allocate")
        for name, node, following in (
            ("allocate", self.allocate, "collect"),
            ("collect", self.collect, "verify"),
            ("verify", self.verify, "allocate"),
        ):
            graph.add_node(name, node)

            def route(s: Snapshot, target: str = following) -> str:
                if s["status"] != "running":
                    return END
                return target if _active(s) else "merge"

            graph.add_conditional_edges(name, route)
        graph.add_node("merge", self.merge)
        graph.add_edge("merge", END)
        # 图执行检查点限定于本次调用，跨进程续跑使用 save 已提交的逐项回执。
        compiled = graph.compile(checkpointer=InMemorySaver())
        return await compiled.ainvoke(
            state, config={"configurable": {"thread_id": state["fingerprint"]}}
        )


async def run_review(
    question: str,
    paper_ids: list[str],
    *,
    mode: Literal["single", "team"],
    search: Search | CounterIndex,
    source_version: str,
    budget: ReviewBudget = ReviewBudget(),
    policy: Runnable | None = None,
    policy_version: str = "rules-v1",
    resume: Snapshot | None = None,
    save: Save | None = None,
) -> Snapshot:
    """启动或恢复一个独立的限域复核图。

    Parameters
    ----------
    question, paper_ids
        具体问题与调用方已重新授权的非空论文列表。
    mode
        single 串行共享回执，team 独立阅读和反查。
    search
        异步检索函数，依次接收查询、论文列表、top_k，返回含
        paper_id、chunk_id、text 的字典列表。单篇 team 实验可显式
        传入 CounterIndex，按反查线索预分候选。
    source_version, policy_version
        所选原文与策略版本。自定义无跨调用记忆的 Runnable 须自报版本。
    budget
        累计检索、决策和回执字符额度。单角色最多两次成功检索。
    policy
        接收本角色视图的 LangChain Runnable，返回 search 或 stop 字典。
    resume, save
        完整 JSON 断点与异步持久化函数。失败调用不退额度。

    Returns
    -------
    dict
        可保存的完整状态。默认仅执行规则策略，不评估生成式回答质量。
    """
    if mode not in {"single", "team"} or not question.strip() or len(question) > 2000:
        raise ValueError("请提供有效复核模式与 1–2000 字符的问题。")
    if (
        not isinstance(paper_ids, list)
        or not paper_ids
        or not all(
            isinstance(p, str) and p.strip() and p.strip() == p for p in paper_ids
        )
    ):
        raise ValueError("必须显式选择有效论文。")
    if (
        not source_version.strip()
        or not policy_version.strip()
        or ((policy is None) != (policy_version == "rules-v1"))
    ):
        raise ValueError("请提供原文版本和独立的自定义策略版本。")
    ids = sorted(set(paper_ids))
    identity = dict(
        schema=1,
        question=question.strip(),
        paper_ids=ids,
        mode=mode,
        roles=roles_for(question, len(ids)),
        source_version=source_version,
        policy_version=policy_version,
    )
    if isinstance(search, CounterIndex):
        if mode != "team" or ids != [search.paper_id]:
            raise ValueError("反查分区仅适用于已授权的同一篇论文和 team 模式。")
        identity["allocation"] = "counter-partition-v1"
    fingerprint = _digest({**identity, "top_k": budget.top_k})
    if resume is None:
        state = dict(
            **identity,
            fingerprint=fingerprint,
            receipts=[],
            done={},
            drafts={},
            pending={},
            result={},
            usage={"decisions": 0, "calls": 0, "chars": 0},
        )
    else:
        state = deepcopy(resume)
        checksum = state.pop("checksum", None)
        if (
            checksum != _digest(state)
            or state["fingerprint"] != fingerprint
            or any(state.get(k) != value for k, value in identity.items())
        ):
            raise ValueError("断点损坏，或范围、问题、策略、检索参数、原文已变更。")
        if any(v > getattr(budget, k) for k, v in state["budget"].items()):
            raise ValueError("续跑不能缩减已分配额度。")
        if state["status"] == "completed":
            return deepcopy(resume)
    state.update(status="running", error="", budget=asdict(budget))
    engine = _Coordinator(policy or RunnableLambda(local_decision), search, save)
    return await engine.run(state)
