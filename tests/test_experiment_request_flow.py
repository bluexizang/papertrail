"""从本地日志登记到模型请求，检查实验手记的选择、失效与回读。"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from langchain_core.messages import AIMessage, BaseMessage

from papertrail.project_memory import NOTE_HEADER
from papertrail.sessions import SessionStore
from papertrail.terminal import chat_loop
from tests import test_project_memory as memory
from tests.test_harness import ScriptedModel, action

_FIRST = "PT_RUN_ALPHA"
_SECOND = "PT_RUN_BETA"
_SECRET = "PT_IGNORED_COLUMN"
_QUERY = "请解释这次测量结果"
_SEND = "/project send"


class ExperimentRequestFlowTests(unittest.IsolatedAsyncioTestCase):
    """会话 old 负责日志与修订，new 在独立终端中选择手记。"""

    def setUp(self) -> None:
        """创建隔离项目库，禁用模型联网和语义排序。"""
        self.case = memory.ProjectMemoryTests()
        with patch.object(self.case, "addCleanup", self.addCleanup):
            self.case.setUp()
        self.log = self.case.root / "PT_LOCAL_ONLY runs.csv"
        self.write("0.7319")
        for guard in (
            patch("socket.socket.connect", side_effect=AssertionError("禁止外联")),
            patch("papertrail.project_recall.semantic_scores", return_value=None),
            patch.dict(os.environ, COLUMNS="240", NO_COLOR="1"),
        ):
            guard.start()
            self.addCleanup(guard.stop)

    def write(self, score: str) -> None:
        """改写合成 CSV，第二行数据用于对照。"""
        self.log.write_text(
            "method,dataset,dataset_version,split,seed,epochs,metric,value,PT_HIDDEN\n"
            f"{_FIRST},sample,PT_DATA_A,test,7,10,F1,{score},{_SECRET}\n"
            f"{_SECOND},sample,PT_DATA_B,test,8,20,F1,0.6248,{_SECRET}\n",
            encoding="utf-8",
        )

    async def project(self, command: str) -> str:
        """重开登记终端，只读取发出命令后的回执，排除启动概览。"""
        args = argparse.Namespace(
            thread="old", online=False, online_only=False, folder=None
        )
        output = io.StringIO()
        entries = iter([command, "/exit"])
        starts: list[int] = []

        def read(_: str) -> str:
            """记录真正的命令起点。"""
            starts.append(output.tell())
            return next(entries)

        with patch("builtins.input", side_effect=read), redirect_stdout(output):
            self.assertEqual(await chat_loop(self.case.settings, args), 0)
        result = output.getvalue()[starts[0] :]
        self.assertNotIn(_SECRET, result)
        return result

    async def confirm(self, operation: str, extra: str = "") -> str:
        """只执行上一窗口输出的确认命令，不在测试中合成确认码。"""
        text = await self.project(f'/project {operation} "{self.log}"{extra}')
        (confirm,) = re.findall(rf"^(/project {operation}-save .+)$", text, re.M)
        return await self.project(confirm)

    async def register(self) -> tuple[str, str]:
        """登记同一日志的两条实验并返回实际编号。"""
        keys = []
        for line in (2, 3):
            receipt = await self.confirm("record-run", f" {line}")
            (key,) = re.findall(r"已登记实验手记 (\w+) v1", receipt)
            keys.append(key)
        self.assertNotEqual(keys[0], keys[1])
        return keys[0], keys[1]

    async def link(self, key: str, label: str) -> str:
        """用一项独立决策关联一条实验。"""
        result = await self.project(f"/project add decision {label}")
        (decision,) = re.findall(r"\[决策\] (\w+) v1", result)
        receipt = await self.project(f"/project link {decision} 1 支持 {key} 1 测量")
        self.assertIn("已记录人工关系", receipt)
        return decision

    async def send(self, key: str) -> None:
        """独立重开使用终端，在同次交互预览并确认指定条目。"""
        await self.case._chat([f"/project ask {key} {_QUERY}", _SEND])

    def check_private(self, model: ScriptedModel) -> None:
        """所有模型包都不能包含日志路径、未登记列或其他项目手记。"""
        for marker in (
            str(self.log),
            "PT_LOCAL_ONLY",
            "PT_HIDDEN",
            _SECRET,
            "PT_OTHER_81",
        ):
            self.assertNotIn(marker, str(model.requests))

    def check_selected(
        self, messages: list[BaseMessage], key: str, version: int
    ) -> None:
        """排除工作区消息后，逐字比较实际挂载内容与唯一选中的手记。"""
        (prompt,) = [
            msg.content
            for msg in messages
            if msg.type == "human"
            and isinstance(msg.content, str)
            and msg.content.startswith(NOTE_HEADER)
        ]
        header, line, question = prompt.splitlines()
        self.assertEqual(header, NOTE_HEADER)
        self.assertEqual(question, "本次问题：" + _QUERY)
        (row,) = [i for i in self.case.store.items(self.case.pid) if i["id"] == key]
        self.assertEqual(
            json.loads(line),
            {"条目": key, "类型": "实验", "版本": version, "正文": row["text"]},
        )

    async def test_reopen_and_revise(self) -> None:
        """更正后重新确认只发送修订正文，不把已冻结的原始测量拼回去。"""
        model = ScriptedModel(AIMessage(content="PT_ECHO"), AIMessage(content="已核对"))
        async with self.case._offline(model):
            first, second = await self.register()
            preview = await self.case._chat([f"/project ask {first} {_QUERY}"])
            self.assertIn("尚未发送", preview)
            self.assertFalse(model.requests)
            await self.send(first)
            self.assertEqual(len(model.requests), 1)
            self.check_selected(model.requests[0], first, 1)
            initial = str(model.requests[0])
            for marker in (first, _FIRST, "PT_DATA_A", "F1 0.7319", _QUERY):
                self.assertIn(marker, initial)
            await self.project(f"/project revise {first} 1 PT_CORRECTED 需重测")
            self.assertIn("F1 0.7319", await self.project(f"/project show-run {first}"))
            await self.send(first)
        self.assertEqual(len(model.requests), 2)
        self.check_private(model)
        for marker in (second, _SECOND, "PT_DATA_B", "0.6248"):
            self.assertNotIn(marker, str(model.requests))
        latest = str(model.requests[1])
        for marker in (_FIRST, "PT_DATA_A", "0.7319", "PT_ECHO"):
            self.assertNotIn(marker, latest)
        self.assertIn("PT_CORRECTED 需重测", latest)
        self.check_selected(model.requests[1], first, 2)

    async def test_audit_recall_and_independent_control(self) -> None:
        """审计只停用变动行，其下游旧判断及复述不得从工作笔记或历史重发。"""
        model = ScriptedModel(
            AIMessage(content="PT_ECHO"),
            action("update_research_notes", confirmed=["PT_DERIVED_NOTE"]),
            AIMessage(content="PT_SUMMARY"),
            action("read_research_notes"),
            action("recall_conversation", query="测量结果"),
            AIMessage(content="无旧记录"),
            AIMessage(content="对照实验"),
            AIMessage(content="对照决策"),
        )
        async with self.case._offline(model):
            first, second = await self.register()
            dependent = await self.link(first, "PT_USE_ALPHA")
            control = await self.link(second, "PT_USE_BETA")
            self.assertFalse(model.requests)
            await self.send(first)
            await self.send(dependent)
            self.assertEqual(len(model.requests), 3)
            self.check_selected(model.requests[0], first, 1)
            self.assertNotIn("PT_USE_ALPHA", str(model.requests[0]))
            for marker in (_FIRST, "PT_ECHO", "PT_USE_ALPHA", "PT_DERIVED_NOTE"):
                self.assertIn(marker, str(model.requests[2]))
            sessions = SessionStore(self.case.settings.data_dir)
            scope = sessions.get("new")["scope_id"]
            self.assertIn("PT_ECHO", str(sessions.recall("new", scope, "测量结果")))
            self.write("0.5897")
            self.assertIn("已停用 1 条", await self.confirm("audit-run"))
            pending = await self.project("/project pending")
            self.assertEqual(re.findall(r"\[待复核\] (\w+)", pending), [dependent])
            await self.send(first)
            await self.send(dependent)
            self.assertEqual(len(model.requests), 3)
            await self.case._chat(["检查当前笔记并回顾原记录"])
            self.assertEqual(len(model.requests), 6)
            tools = {
                msg.name: json.loads(msg.content)
                for msg in model.requests[5]
                if msg.type == "tool"
            }
            self.assertEqual(tools["read_research_notes"], {"notes": {}})
            self.assertEqual(tools["recall_conversation"], {"turns": []})
            await self.send(second)
            await self.send(control)
        self.assertEqual(len(model.requests), 8)
        self.check_private(model)
        self.check_selected(model.requests[6], second, 1)
        for marker in (second, _SECOND, "PT_DATA_B", "0.6248", "PT_USE_BETA"):
            self.assertNotIn(marker, str(model.requests[:6]))
        for marker in (_SECOND, "PT_DATA_B", "F1 0.6248"):
            self.assertIn(marker, str(model.requests[6]))
        self.assertNotIn("PT_USE_BETA", str(model.requests[6]))
        self.assertIn("PT_USE_BETA", str(model.requests[7]))
        for marker in (
            _FIRST,
            "PT_DATA_A",
            "0.7319",
            "0.5897",
            "PT_USE_ALPHA",
            "PT_ECHO",
            "PT_DERIVED_NOTE",
            "PT_SUMMARY",
        ):
            self.assertNotIn(marker, str(model.requests[3:]))
        archive = SessionStore(self.case.settings.data_dir).history("new")
        self.assertIn("PT_ECHO", str(archive))
        self.assertIn("PT_SUMMARY", str(archive))
