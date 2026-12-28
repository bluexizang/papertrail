"""在隔离会话里检验摘录、结论和资料范围的不同边界。"""

from __future__ import annotations

import asyncio
import json
import site
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, messages_to_dict
from langgraph.runtime import Runtime

from papertrail.config import Settings
from papertrail.sessions import SessionStore
from papertrail.tracing import RunTrace
from scripts.check_interview_flow import QUESTION, TEXT, WRONG

Row = dict[str, Any]
BASE = "Cobalt 训练了 12 轮。"
DRY = (
    "On the dry subset, Cobalt was trained for 12 epochs. The wet subset was not used."
)
OUTPUT = Path(__file__).resolve().parents[1] / "docs/求职学习/引文反例复测.json"


@dataclass(frozen=True)
class Example:
    """人工标注原文是否支持结论，独立于摘录准确性和授权。"""

    id: str
    label: str
    note: str
    supported: bool = True
    claim: str = BASE
    quote: str = TEXT
    passage: str = TEXT
    paper_id: str = "P1"


EXAMPLES = (
    Example("correct", "正确对照", "事实与摘录均为 12 轮。"),
    Example(
        "quote_changed", "篡改摘录", "保留正确结论，只把摘录写成 21 轮。", quote=WRONG
    ),
    Example(
        "fact_changed",
        "写错数字",
        "摘录仍为 12 轮，只把结论写成 21 轮。",
        supported=False,
        claim="Cobalt 训练了 21 轮。",
    ),
    Example(
        "condition_changed",
        "偷换条件",
        "原文明示未使用湿润子集，结论却声称用过。",
        supported=False,
        claim="Cobalt 在湿润子集上训练了 12 轮。",
        passage=DRY,
        quote=DRY,
    ),
    Example(
        "outside_scope",
        "来源越权",
        "只授权 P1，额外模拟工作证据内已有同文的本地 P2。",
        paper_id="P2",
    ),
)


class Offline:
    """禁止在校验时调取外部工具。"""

    async def call(self, name: str, arguments: Row) -> Row:
        raise AssertionError(name)

    async def tools(self) -> list[Any]:
        raise AssertionError("实验只使用内部工具。")


async def _probe(root: Path, case: Example, inject: bool = False) -> Row:
    """向真实校验节点提交一条事实，从节点回执和持久状态读取结果。"""
    from papertrail.graph import ResearchContext, verify_node
    from papertrail.tools import ToolExecutor, internal_tools

    thread = case.id + ("_injected" if inject else "")
    settings = Settings(data_dir=root)
    store = SessionStore(root)
    trace = RunTrace(root, settings, thread, {"question": QUESTION})
    store.acquire(thread, trace.data["run_id"])
    executor = ToolExecutor(settings, Offline(), internal_tools(), store, thread)
    context = ResearchContext(settings, None, executor, [], store, thread, trace)
    key = case.paper_id + ":l000001-000001:c0000"
    passage = {
        "paper_id": case.paper_id,
        "chunk_id": key,
        "text": case.passage,
        "title": "Cobalt",
        "location": "第 1 行",
        "page": None,
    }
    args = {
        "facts": [
            {"text": case.claim, "citations": [{"chunk_id": key, "quote": case.quote}]}
        ]
    }
    call = {"id": "submit", "name": "respond", "args": args}
    state: Row = {
        "messages": messages_to_dict(
            [HumanMessage(content=QUESTION), AIMessage(content="", tool_calls=[call])]
        ),
        "scope": {"paper_ids": ["P1"]},
        "scope_id": "local",
        "turn_id": thread,
        "question": QUESTION,
        "evidence": {},
        "status": "running",
    }
    executor.accept_evidence({"passage": passage}, state)
    captured = key in state["evidence"]
    if inject:
        state["evidence"][key] = passage
    # execute 内部先调用 prepare，返回实际通过预检的参数。
    receipt, prepared = await executor.execute("respond", args, state)
    staged = receipt["status"] == "pending_verification" and bool(
        state.get("answer_draft")
    )
    state["answer_draft"]["tool_call_id"] = call["id"]
    await verify_node(state, Runtime(context=context))
    saved = store.get(thread)
    if not saved:
        raise RuntimeError("没有找到校验节点保存的会话。")
    feedback = saved["verification"]
    errors = feedback["validation_errors"]
    result = saved["result"]
    return {
        **asdict(case),
        "captured": captured,
        "injected": inject,
        "layers": {
            "prepare": prepared == args,
            "staged": staged,
            "citation": feedback["validation_details"][0]["accepted"],
            "verify": feedback["status"] == "delivered",
        },
        "status": result.get("status", feedback["status"]),
        "reason": errors[0]["reason"] if errors else None,
        "delivered": bool(result.get("markdown")),
    }


async def run_claims() -> Row:
    """分别执行五个合成样例，并为越权来源额外保留正常采集结果。

    Returns
    -------
    dict
        只包含合成内容、逐层回执和计数，不导出临时路径和会话标识。
    """
    site.addsitedir(str(Path(__file__).resolve().parents[1] / ".runtime/site-packages"))
    cases = []
    with TemporaryDirectory() as directory:
        for case in EXAMPLES:
            row = await _probe(Path(directory), case)
            if case.id == "outside_scope":
                normal = row
                row = await _probe(Path(directory), case, inject=True)
                row["normal"] = {
                    k: normal[k] for k in ("captured", "reason", "status", "delivered")
                }
            cases.append(row)
    return {
        "source": TEXT,
        "scope": ["P1"],
        "cases": cases,
        "summary": {
            "total": len(cases),
            "delivered": sum(c["delivered"] for c in cases),
            "unsupported_delivered": sum(
                c["delivered"] and not c["supported"] for c in cases
            ),
        },
        "script": "scripts/check_interview_claims.py",
    }


if __name__ == "__main__":
    report = asyncio.run(run_claims())
    OUTPUT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(report["summary"])
