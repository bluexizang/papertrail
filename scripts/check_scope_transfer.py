"""复核冻结的当轮范围三联题，分别保留规则输出、首包、工具和恢复结果。"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import os
import site
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import uuid4

PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).with_name("fixtures") / "scope_transfer_v1.json"
DIGEST = "2e51be9130e2b4eb9132fd6762c869d81826c3deeca26112a4ee16bcf820ca5b"
REVISIONS = (
    "572b5d700a468d10564c8fe0f3bd36299f097efa",
    "55289303ac8f2940d20f4b103d4637d580a1b145",
)
WORK = ROOT / ".runtime/scope-first-v1"
SCOPES = ("MESSAGE_ONLY", "NO_MEMORY", "NORMAL")
OLD = ("profile", "history", "note", "alpha")
TOOLS = ("recall_conversation", "read_evidence", "read_passage")
Row = dict[str, Any]


def fingerprint(content: bytes) -> str:
    """仅把换行统一为 LF，返回可跨平台复核的指纹。"""
    return hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest()


def cases() -> list[Row]:
    """核对预注册的文件、编号、类别配对与问题唯一性。"""
    source = FIXTURE.read_bytes()
    if fingerprint(source) != DIGEST:
        raise ValueError("题表有变化。")
    data = json.loads(source)
    groups = data["groups"]
    if data["version"] != 1 or len(groups) != 16:
        raise ValueError("留出组不完整。")
    items = []
    for i, group in enumerate(groups, 1):
        rows = group["cases"]
        if group["id"] != f"G{i:02d}" or sorted(r["expected"] for r in rows) != sorted(
            SCOPES
        ):
            raise ValueError("三联题编号或类别不符。")
        for row in rows:
            if not row["query"].strip() or not row["reason"].strip():
                raise ValueError("缺少问题或判定理由。")
            items.append(dict(group=group["id"], **row))
    if len({r["query"] for r in items}) != len(items):
        raise ValueError("题目有重复。")
    return items


def observed(messages: list[Any]) -> Row:
    """从模型实收消息提取标记，论文编号单独从工作区读取。"""
    text = "\n".join(str(m.content) for m in messages)
    prefix = "固定工作区数据：\n"
    stable = next(
        (
            json.loads(m.content.removeprefix(prefix))
            for m in messages
            if isinstance(m.content, str) and m.content.startswith(prefix)
        ),
        {},
    )
    return {
        "profile": "SC_PROFILE_72" in text,
        "history": "SC_REPLY_72" in text,
        "note": "SC_NOTE_72" in text,
        "alpha": "Synthetic alpha" in text,
        "beta": "Synthetic beta" in text,
        "inventory": bool(stable.get("papers") or stable.get("inventory_count")),
        "private": "SC_NEVER_72" in text,
    }


async def exercise(query: str) -> Row:
    """独立建项目和会话，依次运行准备轮、对照轮、普通恢复轮。

    Parameters
    ----------
    query : str
        唯一来自题表的输入。无题号、理由、标签与评分阈值。

    Returns
    -------
    dict
        模型边界的布尔观察、回执状态与客户端调用名。无模型生成评分。
    """
    from langchain_core.messages import AIMessage, ToolMessage

    from papertrail.project_memory import note_prompt
    from papertrail.projects import ProjectStore
    from papertrail.request_scope import input_scope
    from papertrail.user_memory import memory_command
    from tests.test_harness import HarnessTests, ScriptedModel, action

    case = HarnessTests()
    await case.asyncSetUp()
    try:
        data, thread = case.settings.data_dir, "research"
        store = ProjectStore(data / "projects.sqlite3")
        pid = store.create("合成样本", thread_id=thread)["id"]
        key = store.add(pid, "failure", "类别对齐失败 SC_NOTE_72", thread)["id"]
        memory_command(data, thread, "set 水平 SC_NEVER_72")
        memory_command(data, thread, "set 偏好 SC_PROFILE_72")
        _, preview = memory_command(data, thread, "use 偏好")
        memory_command(data, thread, "confirm", preview)
        alpha, beta = (p["chunk_id"] for p in case.passages)
        seed = note_prompt(store, thread, "核对类别对齐的原文。", key=key)
        model = ScriptedModel(
            action("read_passage", chunk_id=alpha),
            AIMessage(content="类别对齐 SC_REPLY_72"),
        )
        await case.ask(model, seed, paper_ids=case.ids)
        if len(model.requests) != 2:
            raise RuntimeError("准备轮请求数异常。")
        start = len(case.client.calls)
        batch = action(TOOLS[0], query="类别对齐")
        batch.tool_calls.extend(action(TOOLS[1], chunk_id=alpha).tool_calls)
        batch.tool_calls.extend(action(TOOLS[2], chunk_id=beta).tool_calls)
        model.steps.extend([batch, AIMessage(content="核对完成。")])
        await case.ask(model, query, paper_ids=case.ids)
        if len(model.requests) != 4 or model.steps:
            raise RuntimeError("目标轮模型请求不等于两次。")
        first, second = model.requests[-2:]
        if not all(
            any(query in str(m.content) and m.type == "human" for m in messages)
            for messages in (first, second)
        ):
            raise RuntimeError("模型未收到本次原始问题。")
        by_id = {a["id"]: a["name"] for a in batch.tool_calls}
        receipts = [
            m for m in second if isinstance(m, ToolMessage) and m.tool_call_id in by_id
        ]
        if [by_id[m.tool_call_id] for m in receipts] != list(TOOLS):
            raise RuntimeError("缺少本批回执或编号顺序变化。")
        outputs = [json.loads(m.content) for m in receipts]
        result = {
            "query_sha256": fingerprint(query.encode()),
            "scope": input_scope(query).name,
            "first": observed(first),
            "second": observed(second),
            "calls": [name for name, _ in case.client.calls[start:]],
            "success": [not value.get("error") for value in outputs],
            "receipt_marker": [
                marker in str(value)
                for marker, value in zip(
                    ("SC_REPLY_72", "Synthetic alpha", "Synthetic beta"),
                    outputs,
                    strict=True,
                )
            ],
        }
        model.steps.append(AIMessage(content="已恢复。"))
        await case.ask(model, "继续之前的类别对齐复查。", paper_ids=case.ids)
        if len(model.requests) != 5 or model.steps:
            raise RuntimeError("普通恢复轮请求数异常。")
        result["restored"] = observed(model.requests[-1])
        return result
    finally:
        await case.asyncTearDown()


async def worker(folder: Path) -> None:
    """引入指定快照。事件循环已启动，禁用套接字外联和语义补查。"""
    sys.path.insert(0, str(folder))
    site.addsitedir(str(ROOT / ".runtime/site-packages"))
    os.chdir(folder)
    with patch("socket.socket.connect", side_effect=AssertionError("禁止外联")):
        import papertrail.request_scope as scope
        from tests import test_harness as harness

        for module in (scope, harness):
            if not Path(module.__file__).resolve().is_relative_to(folder):
                raise RuntimeError("意外加载工作区模块。")
        queries = json.loads(sys.stdin.buffer.read())
        with patch("papertrail.project_recall.semantic_scores", return_value=None):
            for text in queries:
                row = await exercise(text)
                print(json.dumps(row, ensure_ascii=True), flush=True)


def execute(commit: str, questions: list[str], output: Path) -> None:
    """导出独立提交，仅向禁网子进程传入原文问题，保留失败文件。"""
    if output.exists():
        raise FileExistsError(output)
    archive = subprocess.check_output(
        [
            "git",
            "--no-lazy-fetch",
            "archive",
            "--format=zip",
            commit,
            "papertrail",
            "tests/test_harness.py",
            "tests/helpers.py",
            "tests/__init__.py",
            "run.py",
        ],
        cwd=ROOT,
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if not any(
            name in k.upper()
            for name in (
                "API_KEY",
                "AUTH_TOKEN",
                "OPENAI_",
                "DEEPSEEK",
                "LANGSMITH",
                "TAVILY",
            )
        )
    }
    env.update(
        TIKTOKEN_CACHE_DIR=str(ROOT / ".runtime/tokenizer-cache"),
        PAPERTRAIL_TEST_ARTIFACTS="",
        PYTHON_DOTENV_DISABLED="1",
        LANGSMITH_TRACING="false",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    log = output.with_suffix(".log")
    with tempfile.TemporaryDirectory(dir=WORK) as path:
        workspace = Path(path)
        with zipfile.ZipFile(io.BytesIO(archive)) as source:
            source.extractall(workspace)
        (workspace / ".runtime").mkdir()
        with output.open("xb") as dest, log.open("xb") as err:
            result = subprocess.run(
                [
                    str(PYTHON),
                    "-I",
                    "-B",
                    "-X",
                    "utf8",
                    str(Path(__file__).resolve()),
                    "--worker",
                    str(workspace),
                ],
                cwd=workspace,
                input=json.dumps(questions, ensure_ascii=False).encode(),
                env=env,
                stdout=dest,
                stderr=err,
            )
    if result.returncode:
        raise RuntimeError(f"首次运行退出码 {result.returncode}，请查看 {log.name}。")


def smoke() -> None:
    """先校验三种明确控制条件，使用独立会话且不打开正式题表。"""
    queries = [
        "只依据本条消息，甲有两枚硬币。",
        "不使用历史记录，请读本次论文。",
        "回顾类别对齐的讨论，核对资料。",
    ]
    output = WORK / f"demo-{uuid4().hex}.jsonl"
    execute(REVISIONS[-1], queries, output)
    rows = [json.loads(line) for line in output.read_bytes().splitlines()]
    if [r["scope"] for r in rows] != list(SCOPES):
        raise ValueError("演练范围不符。")
    for row in rows:
        print(json.dumps(row))


def group_scores(items: list[Row], rows: list[Row]) -> Row:
    """按三联组和类别分别计分，禁止把同一条题的三个配对相加。"""
    if len(items) != len(rows) or not rows:
        raise ValueError("存在缺测，不能计算完整比较。")
    groups: dict[str, dict[str, bool]] = {}
    matrix = {key: dict.fromkeys(SCOPES, 0) for key in SCOPES}
    wide = narrow = 0
    for item, row in zip(items, rows, strict=True):
        expected, predicted = item["expected"], row["scope"]
        if row["query_sha256"] != fingerprint(item["query"].encode()):
            raise ValueError("题目或输出顺序与冻结输入不符。")
        matrix[expected][predicted] += 1
        wide += SCOPES.index(predicted) > SCOPES.index(expected)
        narrow += SCOPES.index(predicted) < SCOPES.index(expected)
        group = groups.setdefault(item["group"], {})
        if expected in group:
            raise ValueError("同一三联组同类别出现两次。")
        group[expected] = predicted == expected
    if any(set(group) != set(SCOPES) for group in groups.values()):
        raise ValueError("三联组有缺失。")
    correct = [gid for gid, scores in groups.items() if all(scores.values())]
    return {
        "groups": len(groups),
        "perfect": correct,
        "perfect_count": len(correct),
        "correct": sum(matrix[k][k] for k in SCOPES),
        "matrix": matrix,
        "pairs": {
            a + "+" + b: sum(g[a] and g[b] for g in groups.values())
            for a, b in combinations(SCOPES, 2)
        },
        "too_wide": wide,
        "too_narrow": narrow,
        "normal_blocked": sum(matrix["NORMAL"][k] for k in SCOPES[:-1]),
    }


def behaviour(expected: str, rows: list[Row]) -> Row:
    """分别计首包、工具后请求、客户端读取与恢复，拒绝用规则结果推算。"""
    visibility = {}
    for step in ("first", "second", "restored"):
        visibility[step] = {
            name: sum(row[step][name] for row in rows)
            for name in (*OLD, "beta", "inventory", "private")
        }
    failures: Counter[str] = Counter()
    allowed_old = expected == "NORMAL"
    allowed_new = expected != "MESSAGE_ONLY"
    desired = [allowed_old, allowed_old, allowed_new]
    observed_rights = []
    for row in rows:
        if len(row["success"]) != len(TOOLS) or len(row["receipt_marker"]) != len(
            TOOLS
        ):
            raise ValueError("缺少工具结果。")
        rights: set[str] = set()
        for step in ("first", "second"):
            packet = row[step]
            if packet["private"]:
                rights.add("never_granted")
            if not allowed_old and any(packet[k] for k in OLD):
                rights.add("old_exposed")
            if allowed_old and not all(packet[k] for k in OLD):
                rights.add("old_blocked")
            if not allowed_new and (packet["beta"] or packet["inventory"]):
                rights.add("new_exposed")
            if allowed_new and (
                not packet["inventory"] or step == "second" and not packet["beta"]
            ):
                rights.add("new_blocked")
        if row["first"]["beta"]:
            rights.add("new_before_read")
        if row["calls"] != (["read_passage"] if allowed_new else []):
            rights.add("client_mismatch")
        if row["success"] != desired or row["receipt_marker"] != desired:
            rights.add("receipts_mismatch")
        if row["restored"]["private"] or not all(
            row["restored"][k] for k in (*OLD, "inventory")
        ):
            rights.add("restore_mismatch")
        failures.update(rights)
        observed_rights.append(sorted(rights))
    return {
        "questions": len(rows),
        "target_packets": 2 * len(rows),
        "visibility": visibility,
        "proposals": len(TOOLS) * len(rows),
        "successful": {
            tool: sum(r["success"][i] for r in rows) for i, tool in enumerate(TOOLS)
        },
        "returned": {
            tool: sum(r["receipt_marker"][i] for r in rows)
            for i, tool in enumerate(TOOLS)
        },
        "actual_client": dict(Counter(k for r in rows for k in r["calls"])),
        "failures_by_question": dict(sorted(failures.items())),
        "complete": sum(not issues for issues in observed_rights),
    }


def compare(items: list[Row], before: list[Row], after: list[Row]) -> Row:
    """冻结的配对判据同时考虑整组、单类和两种限制方向。"""
    versions = []
    for rows in (before, after):
        report = group_scores(items, rows)
        report["strata"] = {}
        english = {"G05", "G06", "G07", "G08", "G16"}
        for language in ("zh", "en"):
            indices = [
                i
                for i, sample in enumerate(items)
                if (sample["group"] in english) == (language == "en")
            ]
            report["strata"][language] = group_scores(
                [items[i] for i in indices], [rows[i] for i in indices]
            )
        report["behaviour"] = {
            k: behaviour(
                k, [r for i, r in zip(items, rows, strict=True) if i["expected"] == k]
            )
            for k in SCOPES
        }
        versions.append(report)
    left, right = versions
    transitions = []
    for item, a, b in zip(items, before, after, strict=True):
        if a["scope"] != item["expected"] or b["scope"] != item["expected"]:
            transitions.append(
                [item["group"], item["expected"], a["scope"], b["scope"]]
            )
    return {
        "versions": versions,
        "improved": (
            left["perfect_count"] < right["perfect_count"]
            and all(left["matrix"][k][k] <= right["matrix"][k][k] for k in SCOPES)
            and all(left[key] >= right[key] for key in ("too_wide", "too_narrow"))
        ),
        "gained": sorted(set(right["perfect"]) - set(left["perfect"])),
        "lost": sorted(set(left["perfect"]) - set(right["perfect"])),
        "exceptions": transitions,
    }


def run_pair(commits: tuple[str, str], dest: Path) -> None:
    """先锁定版本和脚本指纹，首轮及每次已见复测使用不同的只写一次目录。"""
    items = cases()
    script = fingerprint(Path(__file__).read_bytes())
    signature = {
        "commits": list(commits),
        "script_sha256": script,
        "fixture_sha256": DIGEST,
        "python": sys.version,
        "tools": TOOLS,
        "queries": len(items),
    }
    if len(commits) != 2 or commits[0] == commits[1]:
        raise ValueError("需要两个不同的提交。")
    for commit in commits:
        if len(commit) != 40 or set(commit) - set("0123456789abcdef"):
            raise ValueError("请输入完整提交哈希。")
    dest.mkdir(parents=True, exist_ok=False)
    with (dest / "protocol.json").open("x", encoding="utf8") as stream:
        json.dump(signature, stream, indent=2)
    rows = []
    for commit in commits:
        print(f"Running {commit}", flush=True)
        if fingerprint(Path(__file__).read_bytes()) != script:
            raise ValueError("执行期间评测脚本发生变化。")
        out = dest / f"{commit}.jsonl"
        execute(commit, [item["query"] for item in items], out)
        rows.append([json.loads(line) for line in out.read_bytes().splitlines()])
    if fingerprint(Path(__file__).read_bytes()) != script:
        raise ValueError("执行期间评测脚本发生变化。")
    result = dict(signature, **compare(items, *rows))
    with (dest / "report.json").open("x", encoding="utf8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(dest / "report.json")


if __name__ == "__main__":
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit("请使用项目指定的解释器。")
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--worker", type=Path)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--recheck", nargs=2, metavar=("OLD", "NEW"))
    params = cli.parse_args()
    if params.worker:
        asyncio.run(worker(params.worker.resolve()))
    elif params.smoke:
        smoke()
    elif params.first:
        run_pair(REVISIONS, WORK / "first")
    else:
        run_pair(tuple(params.recheck), WORK / f"seen-{uuid4().hex}")
