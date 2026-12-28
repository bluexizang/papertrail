"""现场运行合成样本，直接讲解本次观测，不读写历史验收报告。"""

from __future__ import annotations

import asyncio
import os
import sys
from typing import Any
from unittest.mock import patch

Row = dict[str, Any]


def _flow_summary(flow: Row, wrong: str) -> str:
    """核对两次校验结果及最终摘录，区分错引与语义错误。"""
    result = flow["result"]
    if (
        result["verification"] != ["needs_revision", "delivered"]
        or result["feedback"] != "quote_mismatch"
        or result["quote"] != flow["source"]
        or result["quote"] == wrong
    ):
        raise ValueError("引用校验异常")
    db = flow["database"]
    return (
        f"问题「{flow['question']}」\n"
        f"MCP 子进程（{flow['transport']}）调用 {' → '.join(flow['mcp_calls'])}。\n"
        f"错引「{wrong}」被退回（{result['feedback']}），修订后交付「{result['quote']}」。\n"
        f"脚本模型 {db['final']['model_rounds']} 轮，图检查点 {db['checkpoints']} 个。"
        "这里验证原文匹配，无法证明结论正确。"
    )


def _check_turn_scope(row: Row, *, allow_paper: bool) -> int:
    """同时检查工具执行前后两次模型输入，区分禁用历史与仅用本条。"""
    first, second = row["请求"]
    recall = row["工具回执"]["recall_conversation"]
    paper = row["工具回执"]["read_paper"]
    only = "本轮独立提问只允许使用本条消息，未执行资料或工具请求。"
    history = "本轮独立提问未启用历史和工作笔记。"
    expected = ["MEM_PAPER"] if allow_paper else []
    if (
        row["各步累计请求"] != [2]
        or not all(r["包含探针问题"] and not r["包含原问题"] for r in (first, second))
        or first["论文编号所在角色"] != (["human"] if allow_paper else [])
        or second["论文编号所在角色"]
        != (["ai", "human", "tool"] if allow_paper else ["ai"])
        or first["标记"]
        or second["标记"] != expected
        or recall["错误"] != (history if allow_paper else only)
        or recall["标记"]
        or paper["错误"] != (None if allow_paper else only)
        or paper["标记"] != expected
        or row["文献读取次数"] != int(allow_paper)
    ):
        raise ValueError("当轮范围与模型输入或工具回执不符")
    return row["文献读取次数"]


def _memory_summary(rows: list[Row]) -> str:
    """逐次核对预览、确认和模型实收的版本，再检查撤回与当轮限制。"""
    stages = {row["阶段"]: row for row in rows}
    if len(stages) != len(rows):
        raise ValueError("存在重复的授权阶段")
    for row in rows:
        if row["会话"] == "reader" and (
            "MEM_OTHER" in row["本地输出标记"]
            or any("MEM_OTHER" in r["标记"] for r in row["请求"])
        ):
            raise ValueError("出现其他项目的手记")
    versions: list[str] = []
    for stage, marker in (("确认旧版", "MEM_V1"), ("重开确认", "MEM_V2")):
        row = stages[stage]
        (sent,) = row["请求"]
        if (
            not row["自动提醒"]
            or row["本地输出标记"] != [marker]
            or row["各步累计请求"] != [0, 1]
            or not sent["包含原问题"]
            or sent["标记"] != [marker]
        ):
            raise ValueError("确认发送版本异常")
        versions.append(sent["标记"][0])
    conflicts = [stages[name] for name in ("更正冲突", "撤回冲突")]
    for row, marker in zip(conflicts, versions, strict=True):
        if (
            not row["自动提醒"]
            or row["本地输出标记"] != [marker]
            or not row["预览失效"]
            or row["请求"]
            or row["各步累计请求"] != [0, 0, 0]
        ):
            raise ValueError("失效预览仍可发送")
    retired = stages["撤回重开"]
    (request,) = retired["请求"]
    stale = set(versions).intersection(request["标记"])
    if (
        retired["自动提醒"]
        or retired["各步累计请求"] != [1]
        or not request["包含原问题"]
        or stale
    ):
        raise ValueError("撤回后请求异常")
    permitted = _check_turn_scope(stages["禁用历史"], allow_paper=True)
    blocked = _check_turn_scope(stages["只用本条"], allow_paper=False)
    before, after = stages["重开确认"]["各步累计请求"]
    return (
        f"两次确认分别收到 {' → '.join(versions)}。"
        f"重开后预览到确认的累计请求 {before} → {after}。\n"
        f"更正、撤回导致 {len(conflicts)} 次预览失效，"
        f"发送 {sum(len(r['请求']) for r in conflicts)} 次。\n"
        f"撤回重开后原问题已发送，旧版标记 {len(stale)} 个。\n"
        f"同样要求读论文和旧对话，/no-memory 实读论文 {permitted} 次，"
        f"/only 实读 {blocked} 次。两者均拒绝历史回查。"
    )


def _race_summary(data: Row) -> str:
    """核对同轮竞争时的占用和接管前后的提交权限。"""
    race, lease = data["same_owner_race"], data["takeover_race"]
    amount, limit = race["per_request"], race["limit"]
    if not (
        amount <= limit < 2 * amount
        and race["accepted"] == 1
        and race["session_used"] == race["seen_by_rejected"] == amount
        and race["rejected_by"] == "turn_tokens"
        and not race["over_limit"]
        and lease["old_owner"] == "rejected"
        and lease["new_owner"] == "accepted"
        and lease["stale_held_tokens"] == 0
        and lease["session_used"] == amount
    ):
        raise ValueError("并发账本或租约异常")
    return (
        f"两线程各申请预留 {amount} Token，成功 {race['accepted']} 次，"
        f"账本占用 {race['session_used']}/{limit}。\n"
        f"接管后旧执行者的申请被拒，残留预留 {lease['stale_held_tokens']}，"
        f"新执行者成功预留 {lease['session_used']} Token。\n"
        "本机 SQLite 使用模拟时钟，无法保证外部请求只执行一次。"
    )


async def _run() -> None:
    """拦截父进程的套接字连接，子进程只执行合成文献的本机关键词查询和回读。"""
    with patch("socket.socket.connect", side_effect=AssertionError("禁止联网")):
        from scripts import check_interview_concurrency as concurrency
        from scripts import check_interview_flow as flow
        from scripts import check_interview_memory as memory

        print("\n[1/3] 错引退回与修订", flush=True)
        print(_flow_summary(await flow.run_flow(), flow.WRONG))
        print("\n[2/3] 项目手记的授权与失效", flush=True)
        print(f"合成约束变更「{memory.OLD}」→「{memory.NEW}」。", flush=True)
        print(_memory_summary(await memory.evaluate()))
        print("\n[3/3] 预算竞争与租约接管", flush=True)
        print(_race_summary(concurrency.evaluate()))


def main() -> int:
    """隔离个人配置和追踪，任一阶段失败均返回非零退出码。

    Returns
    -------
    int
        全部通过返回 0，运行或观测异常返回 1。
    """
    allowed = {"SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "COMSPEC", "PATHEXT"}
    env = {k: v for k, v in os.environ.items() if k.upper() in allowed}
    env.update(
        PYTHON_DOTENV_DISABLED="1",
        LANGSMITH_TRACING="false",
        LANGCHAIN_TRACING_V2="false",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    try:
        with patch.dict(os.environ, env, clear=True):
            from langsmith import tracing_context

            with tracing_context(enabled=False):
                print("离线演示使用合成材料、临时数据库和脚本模型。", flush=True)
                asyncio.run(_run())
    except Exception as error:
        print(f"演示中断（{type(error).__name__}），请检查上述阶段。", file=sys.stderr)
        return 1
    return 0
