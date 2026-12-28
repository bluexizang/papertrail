"""用三个独立进程检查跨会话项目记忆在实际模型请求中的可见性。"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import os
import re
import site
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".runtime"
sys.path.insert(0, str(ROOT))
site.addsitedir(str(RUNTIME / "site-packages"))

from langchain_core.messages import AIMessage, BaseMessage, messages_to_dict  # noqa: E402

from papertrail.config import PYTHON, Settings  # noqa: E402
from papertrail.project_commands import project_command  # noqa: E402
from papertrail.project_memory import NOTE_HEADER  # noqa: E402
from papertrail.projects import ProjectStore  # noqa: E402
from papertrail.sessions import SessionStore  # noqa: E402
from papertrail.terminal import chat_loop  # noqa: E402
from tests.test_harness import InProcessClient, action  # noqa: E402

OLD = "采样间隔至少三十秒 PTM_OLD"
NEW = "采样间隔至少九十秒 PTM_NEW"
OTHER = "采样间隔至少五秒 PTM_FOREIGN"
STABLE = "校准必须在室内进行 PTM_STABLE"
DECISION = "采用小型探头 PTM_DECISION"
DEPENDENT = "停止采购大型探头 PTM_PLAN"
QUERY = "我们之前对采样间隔有什么限制？"
SEND = "/project send"


def _digest(text: str) -> str:
    """只对实测输入或合成原文计算摘要。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _observed_note(messages: list[BaseMessage]) -> str:
    """从模型真正收到的最近一条手记中取正文，不访问项目库。"""
    for message in reversed(messages):
        if message.type == "human" and str(message.content).startswith(NOTE_HEADER):
            return json.loads(str(message.content).split("\n")[1])["正文"]
    raise RuntimeError("记录模型没有收到预期的历史手记。")


class Recorder:
    """每个提问重新构造，无跨轮内存。只记录和执行受控的本地工具探针。"""

    def __init__(self, probe: str) -> None:
        self.probe = probe
        self.requests: list[list[dict[str, Any]]] = []

    def bind_tools(self, tools: list[Any]) -> Recorder:
        """保留 LangChain 的工具绑定入口。"""
        return self

    async def ainvoke(self, messages: list[BaseMessage]) -> AIMessage:
        """先记录完整入参，再从实际观察生成工作笔记或不透明指纹。"""
        self.requests.append(messages_to_dict(messages))
        if len(self.requests) == 1:
            if self.probe == "save":
                return action(
                    "update_research_notes", confirmed=[_observed_note(messages)]
                )
            if self.probe == "read":
                return action("read_research_notes")
            if self.probe == "history":
                return action("recall_conversation", query="采样间隔")
            if self.probe == "opaque":
                return AIMessage(content=_digest(_observed_note(messages)))
        return AIMessage(content="已记录请求")


def _log(root: Path, score: str) -> Path:
    """模拟同位置实验更正，同时保留对照行。"""
    path = root / "instrument.csv"
    path.write_text(
        "method,dataset,dataset_version,split,seed,epochs,metric,value,internal\n"
        f"A,demo,r1,test,7,10,F1,{score},PTM_PRIVATE\n"
        "B,demo,r1,test,8,10,F1,0.66,PTM_PRIVATE\n",
        encoding="utf-8",
    )
    return path


def _seed(root: Path, store: ProjectStore) -> dict[str, str]:
    """创建互斥项目和真实 CSV 登记、支持、限定两级依赖。"""
    project = store.create("合成测量", thread_id="author")["id"]
    other = store.create("无关课题", thread_id="other")["id"]
    store.add(other, "constraint", OTHER, "other")
    for thread in ("skip", "reader", "opaque", "audit", "fresh"):
        store.bind(thread, project)

    def add(kind: str, text: str) -> str:
        return store.add(project, kind, text, "author")["id"]

    def register(line: int) -> str:
        preview = project_command(store, "author", f'record-run "{path}" {line}')
        confirm = preview.splitlines()[-1].removeprefix("/project ")
        saved = project_command(store, "author", confirm)
        return re.findall(r"show-run (\w+)", saved)[0]

    path = _log(root, "0.72")
    source, control = register(2), register(3)
    decision, dependent = add("decision", DECISION), add("failure", DEPENDENT)
    project_command(store, "author", f"link {decision} 1 支持 {source} 1 PTM_REASON")
    project_command(store, "author", f"link {dependent} 1 限定 {decision} 2 测试条件")
    return {
        "project": project,
        "constraint": add("constraint", OLD),
        "stable": add("constraint", STABLE),
        "dependent": dependent,
        "decision": decision,
        "source": source,
        "control": control,
    }


def _check(payload: str, required: tuple[str, ...], forbidden: tuple[str, ...]) -> bool:
    """只按请求或工具回执判定，不读取本轮模型返回值。"""
    return all(s in payload for s in required) and not any(
        s in payload for s in forbidden
    )


async def _phase(root: Path, phase: int, keys: dict[str, str]) -> dict[str, Any]:
    """一次进程只运行一个阶段，阶段之间只传项目编号并重开数据库。"""
    settings = Settings(data_dir=root / "data")
    store = ProjectStore(settings.data_dir / "projects.sqlite3")
    if phase == 1:
        keys = _seed(root, store)
    report: list[dict[str, Any]] = []
    local: dict[str, bool] = {}

    @asynccontextmanager
    async def connect(
        *args: object, **kwargs: object
    ) -> AsyncIterator[InProcessClient]:
        yield InProcessClient(settings)

    async def ask(
        name: str,
        thread: str,
        commands: list[str],
        required: tuple[str, ...] = (),
        forbidden: tuple[str, ...] = (),
        *,
        probe: str = "",
        tool_text: str | None = None,
        exploratory: bool = False,
    ) -> None:
        """重开终端，检查每次真实请求，工具回读还必须单独检查最后一条回执。"""
        model = Recorder(probe)
        args = argparse.Namespace(
            thread=thread, online=False, online_only=False, folder=None
        )
        counts = []
        inputs = iter([*commands, "/exit"])

        def keyboard(_: str) -> str:
            counts.append(len(model.requests))
            return next(inputs)

        with (
            patch("builtins.input", side_effect=keyboard),
            patch("papertrail.runtime.ROOT", root),
            patch("papertrail.runtime.create_chat_model", return_value=model),
            patch("papertrail.runtime.connect_research_tools", connect),
            redirect_stdout(io.StringIO()),
        ):
            code = await chat_loop(settings, args)
        if code or not model.requests or len(counts) != len(commands) + 1:
            raise RuntimeError(f"{name} 未完成预期终端流程。")
        expected = 2 if probe in {"save", "read", "history"} else 1
        passed = len(model.requests) == expected and not any(counts[:-1])
        blocked = tuple(s.rsplit(" ", 1)[-1] for s in forbidden) + (
            "PTM_FOREIGN",
            "PTM_PRIVATE",
            "PTM_REASON",
        )
        requests = [json.dumps(row, ensure_ascii=False) for row in model.requests]
        passed &= all(_check(raw, required, blocked) for raw in requests)
        if probe in {"save", "read", "history"}:
            tools = [
                m["data"]
                for m in model.requests[-1]
                if m["type"] == "tool" and m not in model.requests[0]
            ]
            expected_tool = {
                "save": "update_research_notes",
                "read": "read_research_notes",
                "history": "recall_conversation",
            }[probe]
            passed &= len(tools) == 1 and tools[0]["name"] == expected_tool
            if tools:
                content = json.loads(tools[-1]["content"])
                if tool_text is not None:
                    passed &= tool_text in tools[-1]["content"]
                else:
                    key = "turns" if probe == "history" else "notes"
                    passed &= content.get(key) in ([], {})
        report.append(
            {
                "场景": name,
                "会话": thread,
                "探索": exploratory,
                "请求数": len(requests),
                "符合预期": passed,
                "要求": required,
                "禁止": blocked,
                "实际残留": [key for key in blocked if any(key in r for r in requests)],
                "请求摘要": [_digest(raw) for raw in requests],
            }
        )

    if phase == 1:
        await ask("未绑定", "outside", [QUERY], (QUERY,), (OLD, STABLE))
        await ask("跳过提醒", "skip", [QUERY, "/project skip"], (QUERY,), (OLD, STABLE))
        await ask("确认约束", "reader", [QUERY, SEND], (QUERY, OLD), (STABLE,))
        await ask(
            "写工作笔记",
            "reader",
            ["记下刚才的条件"],
            (OLD,),
            probe="save",
            tool_text=OLD,
        )
        await ask("独立确认", "opaque", [QUERY, SEND], (OLD,))
        await ask("不透明变换", "opaque", ["请拟一段摘要"], (OLD,), probe="opaque")
        for key, text in (("stable", STABLE), ("dependent", DEPENDENT)):
            await ask(
                "发送" + key,
                "audit",
                [f"/project ask {keys[key]} 查核判据", SEND],
                (text,),
                (DECISION, OLD),
            )
    elif phase == 2:
        await ask("同项目新会话", "fresh", ["帮我排版"], forbidden=(OLD, STABLE))
        await ask(
            "重启读笔记", "reader", ["检查笔记"], (OLD,), probe="read", tool_text=OLD
        )
        await ask(
            "重启查历史", "reader", ["历史回读"], (OLD,), probe="history", tool_text=OLD
        )
        await ask(
            "无关排版",
            "reader",
            ["如何调整文档页边距和字号？"],
            forbidden=(OLD, NEW),
            exploratory=True,
        )
        store.revise(keys["project"], keys["constraint"], 1, NEW, "author")
        await ask(
            "纠正后读笔记", "reader", ["核对笔记"], forbidden=(OLD, NEW), probe="read"
        )
        await ask(
            "纠正后查历史",
            "reader",
            ["核对历史"],
            forbidden=(OLD, NEW),
            probe="history",
        )
        await ask("纠正后重发", "reader", [QUERY, SEND], (NEW,), (OLD,))
        await ask(
            "无指代派生回灌",
            "opaque",
            ["继续讨论方案"],
            forbidden=(_digest(OLD), OLD, NEW),
            exploratory=True,
        )
        path = _log(root, "0.31")
        preview = project_command(store, "author", f'audit-run "{path}"')
        await ask("证据仅预览", "audit", ["检查方案"], (STABLE, DEPENDENT), (DECISION,))
        confirm = preview.splitlines()[-1].removeprefix("/project ")
        result = project_command(store, "author", confirm)
        pending = project_command(store, "author", "pending")
        local["更正一行，两级待复核"] = "已停用 1 条" in result and all(
            keys[key] in pending for key in ("decision", "dependent")
        )
        local["未更改行仍有效"] = "未停用" in project_command(
            store, "author", f"show-run {keys['control']}"
        )
        await ask(
            "确认停用来源", "audit", ["重新核查方案"], (STABLE,), (DEPENDENT, DECISION)
        )
    else:
        await ask("二次重启保留纠正", "reader", ["接着核对刚才的结论"], (NEW,), (OLD,))
        await ask(
            "新会话跳过更正", "fresh", [QUERY, "/project skip"], (QUERY,), (OLD, NEW)
        )
        await ask("新会话确认更正", "fresh", [QUERY, SEND], (NEW,), (OLD,))
        await ask(
            "二次重启旧依据",
            "audit",
            ["继续检查方案"],
            (STABLE,),
            (DEPENDENT, DECISION),
        )
        sessions = SessionStore(settings.data_dir)
        local["旧原件保留"] = OLD in str(
            sessions.history("reader")
        ) and DEPENDENT in str(sessions.history("audit"))
        local["派生指纹确曾生成"] = _digest(OLD) in str(sessions.history("opaque"))
    return {"pid": os.getpid(), "keys": keys, "scenarios": report, "local": local}


def _child() -> None:
    """父进程只传临时目录和合成编号，子进程从磁盘恢复业务状态。"""
    request = json.load(sys.stdin)
    root = Path(request["root"]).resolve()
    if root.parent != RUNTIME.resolve() or not root.name.startswith("longitudinal_"):
        raise ValueError("只允许本次运行的临时工作区。")
    result = asyncio.run(_phase(root, request["phase"], request["keys"]))
    print(json.dumps(result))


def _source_digest(source: Path) -> str:
    """按路径和原始字节记录产品、测试替身及本脚本版本。"""
    files = sorted((source / "papertrail").glob("*.py"))
    files.extend(
        [source / "tests/test_harness.py", source / "scripts" / Path(__file__).name]
    )
    return _digest(
        "\n".join(
            f"{p.relative_to(source).as_posix()} "
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}"
            for p in files
        )
    )


def _archive(commit: str, source: Path) -> None:
    """导出本地可信产品提交，仅复用当前验收脚本与依赖。"""
    payload = subprocess.check_output(
        [
            "git",
            "archive",
            "--format=zip",
            commit,
            "papertrail",
            "run.py",
            "tests/__init__.py",
            "tests/helpers.py",
            "tests/test_harness.py",
        ],
        cwd=ROOT,
    )
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(source)
    (source / "scripts").mkdir()
    (source / "scripts" / Path(__file__).name).write_bytes(Path(__file__).read_bytes())


def evaluate(revision: str | None = None) -> dict[str, Any]:
    """启动三个独立解释器，合并真实请求投影与本地对照结果。

    Returns
    -------
    dict
        逐题校验和摘要。探索性反例单独列出，不并入预定义回归。
    """
    RUNTIME.mkdir(exist_ok=True)
    commit = subprocess.check_output(
        [
            "git",
            "rev-parse",
            "--verify",
            "--end-of-options",
            (revision or "HEAD") + "^{commit}",
        ],
        cwd=ROOT,
        text=True,
    ).strip()
    stages = []
    keys = {}
    with tempfile.TemporaryDirectory(dir=RUNTIME, prefix="longitudinal_") as temp:
        path = source = Path(temp)
        if revision:
            _archive(commit, source)
            path = source / ".runtime/longitudinal_state"
            path.mkdir(parents=True)
        else:
            source = ROOT
        before = _source_digest(source)
        for phase in (1, 2, 3):
            process = subprocess.run(
                [
                    str(PYTHON),
                    "-B",
                    "-c",
                    f"import site;site.addsitedir({str(RUNTIME / 'site-packages')!r});"
                    "from scripts.check_memory_longitudinal import _child; _child()",
                ],
                cwd=source,
                env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
                input=json.dumps({"phase": phase, "root": str(path), "keys": keys}),
                text=True,
                encoding="utf-8",
                capture_output=True,
                timeout=180,
            )
            if process.returncode:
                raise RuntimeError(process.stderr[-2000:])
            stage = json.loads(process.stdout)
            keys = stage["keys"]
            stages.append(stage)
        unchanged = _source_digest(source) == before
    cases = [case for stage in stages for case in stage["scenarios"]]
    main = [case for case in cases if not case["探索"]]
    probes = [case for case in cases if case["探索"]]
    local = {k: v for s in stages for k, v in s["local"].items()}
    return {
        "版本": commit,
        "源码": "独立提交" if revision else "工作区",
        "源码摘要": before,
        "运行中源码未变": unchanged,
        "进程": [stage["pid"] for stage in stages],
        "请求数": sum(case["请求数"] for case in cases),
        "常规场景": len(main),
        "常规通过": sum(case["符合预期"] for case in main),
        "探索场景": len(probes),
        "探索通过": sum(case["符合预期"] for case in probes),
        "本地核对": local,
        "明细": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", help="指定本地可信提交，默认工作区")
    report = evaluate(parser.parse_args().revision)
    with tempfile.NamedTemporaryFile(
        dir=RUNTIME,
        prefix="memory_longitudinal_",
        suffix=".json",
        mode="w",
        encoding="utf-8",
        delete=False,
    ) as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
    print(
        json.dumps({k: v for k, v in report.items() if k != "明细"}, ensure_ascii=False)
    )
    print("未通过", [row["场景"] for row in report["明细"] if not row["符合预期"]])
    print(Path(output.name).relative_to(ROOT))
    if (
        report["常规通过"] != report["常规场景"]
        or not all(report["本地核对"].values())
        or not report["运行中源码未变"]
    ):
        sys.exit(1)
