"""单轮研究依赖计划，随 LangGraph 状态一起提交。"""

import hashlib
import json
from collections.abc import Callable
from graphlib import CycleError, TopologicalSorter
from typing import Annotated, Any, Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from papertrail.claim_review import (
    STANCE_LABELS,
    Review,
    assess,
    passage_digest,
    review_counts,
)
from papertrail.search_limits import search_limit_errors

TaskId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,32}$")]
PLAN_SEARCH = {"find_in_paper", "search_passages"}
PLAN_READ = PLAN_SEARCH | {"read_paper", "read_passage", "read_neighbors"}


class PlanTask(BaseModel):
    """任务标识、研究目标和前置步骤。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    id: TaskId
    kind: Literal["analysis", "read", "countersearch"] = "analysis"
    claim: str | None = Field(default=None, min_length=1, max_length=400)
    title: str = Field(min_length=1, max_length=160)
    after: list[TaskId] = Field(default_factory=list, max_length=24)


class PlanAction(BaseModel):
    """模型可提议的有界计划操作。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    action: Literal["inspect", "add", "complete", "assess"]
    review: Review | None = None
    tasks: list[PlanTask] = Field(default_factory=list, max_length=24)
    task_id: TaskId | None = None
    summary: str = Field(default="", max_length=300)


def with_plan_binding(tool: StructuredTool) -> StructuredTool:
    """只扩展本地读取的模型参数，不修改服务端协议。"""
    if tool.name not in PLAN_READ or not isinstance(tool.args_schema, dict):
        return tool
    schema = tool.args_schema
    properties = dict(schema.get("properties", {}))
    properties["plan_task"] = {
        "type": "string",
        "pattern": "^[A-Za-z0-9_-]{1,32}$",
        "description": "可选，本轮就绪阅读或反证检索任务编号。",
    }
    return tool.model_copy(update={"args_schema": {**schema, "properties": properties}})


def request_key(name: str, arguments: dict[str, Any]) -> str:
    """忽略任务标签，避免更换编号绕过相同读取限制。"""
    args = {k: v for k, v in arguments.items() if k != "plan_task"}
    raw = json.dumps([name, args], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def check_binding(
    state: dict[str, Any], name: str, key: str, arguments: dict[str, Any]
) -> None:
    """在派发前检查任务类型与依赖，失败不发起读取。"""
    plan = state.get("plan", {})
    task = plan.get(key)
    if (
        name not in PLAN_READ
        or not task
        or task.get("kind") not in {"read", "countersearch"}
    ):
        raise ValueError("plan_task 需要有效的阅读或反证检索任务。")
    if task.get("summary") or any(
        not plan[dep].get("summary") for dep in task["after"]
    ):
        raise ValueError("只能读取就绪任务。")
    if task["kind"] == "countersearch" and name not in PLAN_SEARCH:
        raise ValueError("反证检索请使用 search_passages 或 find_in_paper。")
    signature = request_key(name, arguments)
    if any(r.get("request_key") == signature for r in task.get("receipts", [])):
        raise ValueError("本任务已有相同回执，请查看计划或改变检索条件。")


def record_receipt(
    state: dict[str, Any],
    call: dict[str, Any],
    acquired: dict[str, dict[str, Any]],
    effective: dict[str, Any],
    payload: dict[str, Any],
) -> None:
    """按工具调用记录范围内片段，保留空检索事实，不复制正文。"""
    key = call["args"].get("plan_task")
    if not key or call["name"] not in PLAN_READ:
        return
    task = state["plan"][key]
    receipt = {
        "call_id": call["id"],
        "tool": call["name"],
        "chunk_ids": list(acquired),
        "request_key": request_key(call["name"], call["args"]),
    }
    if task.get("claim"):
        receipt["digests"] = {k: passage_digest(v) for k, v in acquired.items()}
    if call["name"] in PLAN_SEARCH:
        single = call["name"] == "find_in_paper"
        papers = [effective["paper_id"]] if single else effective.get("paper_ids")
        receipt.update(
            query=effective["query"],
            mode=payload.get("mode", "未知"),
            requested_mode="keyword" if single else effective.get("mode", "auto"),
            top_k=effective.get("limit" if single else "top_k", 5),
            paper_ids=papers,
            notice=payload.get("notice", ""),
        )
    task.setdefault("receipts", []).append(receipt)


def plan_view(state: dict[str, Any]) -> list[dict[str, Any]]:
    """从前置结果计算当前可执行项，避免保存过期状态。"""
    plan = state.get("plan", {})
    rows = []
    for key, task in plan.items():
        waiting = [dep for dep in task["after"] if not plan[dep].get("summary")]
        status = "done" if task.get("summary") else "waiting" if waiting else "ready"
        row = {"id": key, **task, "status": status, "waiting": waiting}
        if task.get("claim"):
            row["counts"] = review_counts(task)
            row["receipts"] = [
                {k: v for k, v in r.items() if k != "digests"}
                for r in task.get("receipts", [])
            ]
        rows.append(row)
    return rows


def apply_plan(
    state: dict[str, Any],
    change: PlanAction,
    lookup: Callable[[str], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """校验整个变更后一次提交，失败时保留原计划。"""
    plan = dict(state.get("plan", {}))
    if change.review is not None and change.action != "assess":
        raise ValueError("只有 assess 接受 review。")
    if change.action == "assess":
        key = change.task_id
        if (
            not key
            or key not in plan
            or not change.review
            or change.summary
            or change.tasks
        ):
            raise ValueError("assess 需要有效的 task_id 和 review。")
        plan[key] = assess(plan[key], change.review, state, lookup)
    elif change.action == "add":
        if not change.tasks or change.task_id or change.summary:
            raise ValueError("add 仅接受非空 tasks。")
        if len(plan) + len(change.tasks) > 24:
            raise ValueError("每轮最多 24 个任务。")
        for task in change.tasks:
            if task.claim and task.kind != "countersearch":
                raise ValueError("claim 只用于 countersearch 任务。")
            if task.id in plan or len(set(task.after)) != len(task.after):
                raise ValueError("任务编号或依赖重复。")
            plan[task.id] = task.model_dump(exclude={"id"}, exclude_none=True)
        graph = {key: item["after"] for key, item in plan.items()}
        if any(dep not in plan for deps in graph.values() for dep in deps):
            raise ValueError("依赖指向未知任务。")
        try:
            TopologicalSorter(graph).prepare()
        except CycleError as exc:
            raise ValueError("研究计划存在循环依赖。") from exc
    elif change.action == "complete":
        key = change.task_id
        if change.tasks or not key or key not in plan or not change.summary:
            raise ValueError("complete 需要有效的 task_id 和非空 summary。")
        if plan[key].get("summary") or any(
            not plan[dep].get("summary") for dep in plan[key]["after"]
        ):
            raise ValueError("只能完成就绪任务。")
        receipts = plan[key].get("receipts", [])
        if plan[key].get("kind") == "read" and not any(
            item["chunk_ids"] for item in receipts
        ):
            raise ValueError("阅读任务需用 plan_task 关联至少一处原文。")
        if plan[key].get("kind") == "countersearch" and not receipts:
            raise ValueError("反证检索需用 plan_task 关联实际检索。")
        summary = change.summary
        if plan[key].get("claim"):
            has_matches = any(r["chunk_ids"] for r in receipts)
            if has_matches and not plan[key].get("reviews"):
                raise ValueError("存在命中候选，请先用 assess 核对至少一处。")
            if not has_matches:
                summary = "本次未命中，证据不足。"
        problems = search_limit_errors({"message": summary}, {key: plan[key]})
        if problems:
            raise ValueError(problems[0]["message"])
        plan[key] = {**plan[key], "summary": summary}
    elif change.model_fields_set != {"action"}:
        raise ValueError("inspect 无需额外参数。")
    if change.action != "inspect":
        state["plan"] = plan
    return {"tasks": plan_view(state)}


def render_plan(state: dict[str, Any]) -> str:
    """展示模型记录的进度，不把任务结论当作已验证证据。"""
    labels = {"ready": "就绪", "waiting": "等待", "done": "完成"}
    lines = []
    for row in plan_view(state):
        detail = row.get("summary") or "、".join(row["waiting"])
        lines.append(
            f"{labels[row['status']]} [{row['id']}] {row['title']}"
            + (f" · {detail}" if detail else "")
        )
        if row.get("claim"):
            counts = row["counts"]
            lines.append(f"  主张 · {row['claim']}")
            totals = "，".join(f"{v} {counts[k]}" for k, v in STANCE_LABELS.items())
            lines.append(f"  模型判断 · {totals}，候选待核对 {counts['pending']}")
            for item in row.get("reviews", {}).values():
                lines.append(
                    f"  {STANCE_LABELS[item['stance']]} [{item['chunk_id']}] "
                    f"“{item['quote']}” · {item['reason']}"
                )
        for receipt in row.get("receipts", []):
            chunks = receipt["chunk_ids"]
            result = "、".join(chunks[:3]) if chunks else "未命中，不能据此断言不存在"
            label = receipt["tool"]
            if "mode" in receipt:
                papers = receipt["paper_ids"]
                scope = "当前库范围"
                if papers is not None:
                    scope = f"{len(papers)} 篇（{'、'.join(papers[:3])}）"
                label = (
                    f"{receipt['query']} · {scope} · {receipt['mode']} "
                    f"Top-{receipt['top_k']}"
                )
            lines.append(f"  {label} · {len(chunks)} 处 · {result}")
            if receipt.get("notice"):
                lines.append(f"  提示：{receipt['notice']}")
    return "\n".join(lines) or "本轮尚无研究计划。"
