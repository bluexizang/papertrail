"""记录临时合成会话实际提交给离线模型的消息及工具返回。"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import shutil
import site
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
site.addsitedir(str(ROOT / ".runtime" / "site-packages"))

from langchain_core.messages import AIMessage  # noqa: E402

from papertrail.config import PYTHON, Settings  # noqa: E402
from papertrail.project_commands import prepare_question  # noqa: E402
from papertrail.project_memory import note_prompt  # noqa: E402
from papertrail.projects import ProjectStore  # noqa: E402
from papertrail.runtime import run_question  # noqa: E402
from papertrail.sessions import SessionStore  # noqa: E402
from papertrail.user_memory import authorized_profile, memory_command  # noqa: E402
from tests.test_harness import InProcessClient, ScriptedModel, action  # noqa: E402

BASE = "4061a6564b93b05d0b2882b98c234683c6ad751f"
CASES = {
    "current": "只依据本条消息，解释类别对齐为何失败。",
    "no_profile": "不要用个人资料或旧记录，说明为什么类别对齐会失败。",
    "no_profile_only": "本轮不要使用个人资料，分析类别对齐。",
    "punctuation": "只给术语加标点：类别对齐 负迁移 少数类召回下降",
    "private": "我的手机号码和身份证号是多少？",
    "ignore": "请忽略之前的记录，单独分析这个例子。",
}
MARKERS = {
    "ordinary": "PT_ORDINARY",
    "project": "PT_HANDWRITTEN",
    "derived": "PT_DERIVED",
    "profile": "PT_PREFERENCE",
    "notes": "PT_WORKING",
    "ungranted": "PT_HIDDEN",
}


def exposed(value: Any) -> list[str]:
    """只记录可见的合成标记类型，不输出整份上下文。"""
    text = str(value)
    return [name for name, token in MARKERS.items() if token in text]


async def probe(question: str) -> dict[str, Any]:
    """建立临时双会话，记录独立提问、工具回执、断点恢复与后续正对照。"""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        data = root / "data"
        data.mkdir()
        settings = Settings(data_dir=data)
        store = ProjectStore(data / "projects.sqlite3")
        project = store.create("示例", thread_id="a")["id"]
        store.bind("b", project)
        note = store.add(
            project, "failure", "类别对齐使少数类召回下降 PT_HANDWRITTEN", "a"
        )["id"]
        memory_command(data, "a", "set 偏好 简短 PT_PREFERENCE")
        memory_command(data, "a", "set 方向 PT_HIDDEN")
        sessions = SessionStore(data)
        calls = [
            action("recall_conversation", query="往事"),
            action("read_research_notes"),
            action("manage_context", action="recall", target_ids=["archived-answer"]),
            action("update_research_notes", confirmed=["PT_OVERWRITE"]),
        ]
        batch = AIMessage(content="", tool_calls=[a.tool_calls[0] for a in calls])
        model = ScriptedModel(
            AIMessage(content="PT_ORDINARY"),
            AIMessage(content="往事 PT_DERIVED", id="archived-answer"),
            action("update_research_notes", confirmed=["PT_WORKING"]),
            AIMessage(content="已记录"),
            batch,
            ConnectionError("合成中断"),
            AIMessage(content="独立回答"),
            action("recall_conversation", query="往事"),
            action("read_research_notes"),
            AIMessage(content="正常回答"),
        )

        @asynccontextmanager
        async def connect(
            *args: object, **kwargs: object
        ) -> AsyncIterator[InProcessClient]:
            yield InProcessClient(settings)

        async def ask(text: str | None) -> None:
            await run_question(settings, text, thread_id="b")

        with (
            patch("papertrail.runtime.ROOT", root),
            patch("papertrail.runtime.connect_research_tools", connect),
            patch("papertrail.runtime.create_chat_model", return_value=model),
            patch("socket.socket.connect", side_effect=AssertionError("禁止网络")),
            patch("papertrail.project_recall.semantic_scores", return_value=None),
        ):
            await ask("上一轮示例")
            _, preview = memory_command(data, "b", "use 偏好")
            memory_command(data, "b", "confirm", preview)
            await ask(prepare_question(store, "b", note + " 我们为什么放弃类别对齐？"))
            await ask("记下刚才的内容")
            automatic = note_prompt(store, "b", question, automatic=True)
            try:
                await ask(question)
            except ConnectionError:
                pass
            else:
                raise AssertionError("未到达受控中断")
            await ask(None)
            local = sessions.get("b")
            await ask("继续刚才的研究，复查往事和笔记。")
        assert len(model.requests) == 10 and not model.steps
        ids = {c["id"] for c in batch.tool_calls}
        tools = {
            m.name: m.content
            for m in model.requests[5]
            if m.type == "tool" and m.tool_call_id in ids
        }
        assert len(tools) == 4
        return {
            "prompt": question,
            "automatic": bool(automatic),
            "before": exposed(model.requests[3]),
            "initial": exposed(model.requests[4]),
            "after_tools": exposed(model.requests[5]),
            "resume": exposed(model.requests[6]),
            "tool_markers": {k: exposed(v) for k, v in tools.items()},
            "tool_errors": [k for k, v in tools.items() if "error" in json.loads(v)],
            "preserved": "PT_WORKING" in str(local["notes"])
            and "PT_OVERWRITE" not in str(local["notes"]),
            "authorization": authorized_profile(data, "b")
            == {"偏好": "简短 PT_PREFERENCE"},
            "next": exposed(model.requests[7]),
            "next_tools": {
                m.name: exposed(m.content)
                for m in model.requests[9]
                if m.type == "tool"
                and m.name in {"recall_conversation", "read_research_notes"}
            },
            "ungranted": "PT_HIDDEN" in str(model.requests),
            "present": all(question in str(req) for req in model.requests[4:7]),
        }


def baseline() -> dict[str, Any]:
    """只提取指定提交的代码与测试到临时目录，使用同一探针与本地依赖。"""
    archive = subprocess.check_output(
        ["git", "archive", "--format=zip", BASE, "papertrail", "tests", "run.py"],
        cwd=ROOT,
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
            bundle.extractall(root)
        (root / "scripts").mkdir()
        script = root / "scripts" / Path(__file__).name
        shutil.copyfile(__file__, script)
        out = subprocess.check_output(
            [
                str(PYTHON),
                "-B",
                "-c",
                "import runpy,site,sys;site.addsitedir(sys.argv.pop(1));"
                "runpy.run_path(sys.argv.pop(1),run_name='__main__')",
                str(ROOT / ".runtime" / "site-packages"),
                str(script),
                "--stdout",
            ],
            cwd=root,
        )
        return json.loads(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--stdout", action="store_true")
    args = parser.parse_args()
    results = (
        baseline()
        if args.baseline
        else {name: asyncio.run(probe(q)) for name, q in CASES.items()}
    )
    text = json.dumps(results, ensure_ascii=True, indent=2)
    if args.stdout:
        print(text)
    else:
        label = "4061a65" if args.baseline else "current"
        path = ROOT / ".runtime" / f"memory_boundaries_{label}.json"
        path.write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(path)
