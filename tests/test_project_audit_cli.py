"""从真实终端命令验证本机项目的实验与原文来源复核。"""

from __future__ import annotations

import argparse
import asyncio
import io
import os
import re
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from papertrail.config import Settings
from papertrail.library import PaperLibrary
from papertrail.terminal import chat_loop


class ProjectAuditCliTests(unittest.TestCase):
    """所有操作走 chat_loop，测试只替换键盘输入并拦截外发入口。"""

    def setUp(self) -> None:
        """每项独立创建本机项目，测试输出只取命令后的部分。"""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.log = self.root / "PRIVATE runs.csv"
        self.settings = Settings(data_dir=self.root / "data")
        self.write("0.72")
        self.project = self.extract(
            r"已创建并绑定项目 核查（(\w+)）", self.cli("create 核查")
        )

    def write(self, score: str) -> None:
        """只改变首条实验结果，第二条作为阴性对照。"""
        self.log.write_text(
            "method,dataset,dataset_version,split,seed,epochs,metric,value,internal\n"
            f"A,demo,r1,test,7,10,F1,{score},PRIVATE_FIELD\n"
            "B,demo,r1,test,8,10,F1,0.66,PRIVATE_FIELD\n",
            encoding="utf-8",
        )

    def cli(self, *commands: str, thread: str = "a", online: bool = False) -> str:
        """每次重新建立事件循环、终端、项目与会话连接。"""
        args = argparse.Namespace(
            thread=thread, online=False, online_only=online, folder=None
        )
        output = io.StringIO()
        inputs = iter([*commands, "/exit"])
        start = []

        def keyboard(_: str) -> str:
            """保留命令回执，排除重开时的概览，防止误判历史内容。"""
            start.append(output.tell())
            line = next(inputs)
            return line if line.startswith("/") else "/project " + line

        with (
            patch.dict(os.environ, COLUMNS="240", NO_COLOR="1"),
            patch("builtins.input", side_effect=keyboard),
            patch("papertrail.runtime.run_question") as model,
            redirect_stdout(output),
        ):
            self.assertEqual(asyncio.run(chat_loop(self.settings, args)), 0)
        model.assert_not_called()
        self.assertEqual(len(start), len(commands) + 1)
        result = output.getvalue()[start[0] :]
        self.assertNotIn("PRIVATE_FIELD", result)
        return result

    def extract(self, pattern: str, output: str) -> str:
        """仅使用终端实际给出的编号和确认命令。"""
        matches = re.findall(pattern, output, re.M)
        self.assertEqual(len(matches), 1, output)
        return matches[0]

    def register(self, line: int) -> str:
        """在两次独立终端中预览和确认同一行。"""
        preview = self.cli(f'record-run "{self.log}" {line}')
        command = self.extract(r"^(/project record-run-save .+)$", preview)
        return self.extract(r"已登记实验手记 (\w+) v1", self.cli(command))

    def chain(self, source: str) -> tuple[str, str]:
        """按实际项目 ID 创建一项决策和一项依赖该决策的失败记录。"""
        a = self.extract(r"\[决策\] (\w+) v1", self.cli("add decision 固定训练方案"))
        b = self.extract(r"\[失败\] (\w+) v1", self.cli("add failure 未达到阈值"))
        result = self.cli(
            f"link {a} 1 支持 {source} 1 测量", f"link {b} 1 限定 {a} 2 条件"
        )
        self.assertEqual(result.count("已记录人工关系"), 2, result)
        self.assertIn("暂无待复核判断", self.cli("pending"))
        return a, b

    def test_run_reopen_and_fork(self) -> None:
        """核对更正项、未变项及独立分支，保留冻结值和两层判断。"""
        first, second = self.register(2), self.register(3)
        decision, failure = self.chain(first)
        self.assertIn("#6", self.cli("timeline"))
        fork = self.cli(f"fork {self.project} 6 平行复查", "status", thread="branch")
        self.assertIn("已绑定分支", fork)
        copies = re.findall(r"\[实验\] (\w+) v1", fork)
        self.assertEqual(len(copies), 2, fork)
        self.assertTrue(set(copies).isdisjoint({first, second}))
        self.write("0.69")
        preview = self.cli(f'audit-run "{self.log}"')
        self.assertIn("拟停用 1 条", preview)
        for key in (first, second, decision, failure):
            self.assertIn(key, preview)
        confirm = self.extract(r"^(/project audit-run-save .+)$", preview)
        self.assertIn("暂无待复核判断", self.cli("pending"))
        self.assertIn("确认码变化", self.cli(confirm, thread="branch"))
        self.assertIn("已停用 1 条", self.cli(confirm))
        pending = self.cli("pending")
        self.assertEqual(
            set(re.findall(r"\[待复核\] (\w+)", pending)), {decision, failure}
        )
        frozen = self.cli(f"show-run {first}")
        self.assertIn("已停用", frozen)
        self.assertIn("F1 0.72", frozen)
        self.assertNotIn("0.69", frozen)
        control = self.cli(f"show-run {second}")
        self.assertIn("未停用", control)
        self.assertIn("F1 0.66", control)
        self.assertIn("未达到阈值", self.cli(f"history {failure}"))
        self.assertIn("来源已停用", self.cli(f"basis {decision}"))
        branch = self.cli(*(f"show-run {key}" for key in copies), thread="branch")
        self.assertEqual(branch.count("未停用"), 2, branch)
        self.assertIn("F1 0.72", branch)
        self.assertIn("F1 0.66", branch)
        self.assertIn(
            "拟停用 1 条", self.cli(f'audit-run "{self.log}"', thread="branch")
        )

    def test_no_confirmation_no_write_or_send(self) -> None:
        """预览不写入，未经授权无法读另一项目日志，失效确认不发送。"""
        preview = self.cli(f'record-run "{self.log}" 2', "send")
        self.assertIn("预览无效", preview)
        self.assertNotIn("[实验]", self.cli("status"))
        key = self.register(2)
        with patch("papertrail.project_experiment_audit._read") as reader:
            denied = self.cli(
                "create 无关",
                f'audit-run "{self.log}"',
                f"show-run {key}",
                thread="other",
            )
            reader.assert_not_called()
        self.assertIn("没有登记该日志", denied)
        self.assertIn("没有此实验快照", denied)
        self.write("0.41")
        confirm = self.extract(
            r"^(/project audit-run-save .+)$", self.cli(f'audit-run "{self.log}"')
        )
        self.write("0.42")
        self.assertIn("重新核查", self.cli(confirm))
        self.log.write_bytes(b"corrupt")
        self.assertIn("无效", self.cli(confirm))
        self.assertIn("未停用", self.cli(f"show-run {key}"))
        prompt = self.cli(f"ask {key} 结果如何", "status", "send")
        self.assertIn("尚未发送", prompt)
        self.assertIn("预览无效", prompt)
        self.assertNotIn("PRIVATE runs", prompt)

    def test_txt_source_requires_authorization_and_confirmation(self) -> None:
        """真实 TXT 入库后只改临时索引，检验授权、复核和旧依据保留。"""
        paper = self.root / "demo.txt"
        paper.write_text(
            "Our model trains for 10 epochs on the demo dataset. " * 4, encoding="utf-8"
        )
        with closing(PaperLibrary(self.settings)) as library:
            pid = library.ingest(paper, keyword_only=True)["paper_id"]
        preview = self.cli(f"find {pid} 训练轮数 epochs")
        accept = self.extract(r"^(/project accept .+)$", preview)
        key = self.extract(r"已收录原文摘录 (\w+)", self.cli(accept))
        decision, failure = self.chain(key)
        self.assertIn("索引正文一致", self.cli("audit-source all"))
        with (
            closing(sqlite3.connect(self.settings.data_dir / "library.sqlite3")) as db,
            db,
        ):
            changed = db.execute(
                "UPDATE passages SET text=replace(text, '10 epochs', '20 epochs') "
                "WHERE paper_id=?",
                (pid,),
            )
            self.assertEqual(changed.rowcount, 1)
        preview = self.cli("audit-source all")
        self.assertIn("正文变化", preview)
        confirm = self.extract(r"^(/project audit-source-save .+)$", preview)
        self.assertIn("仅限在线", self.cli(confirm, online=True))
        self.assertIn("暂无待复核判断", self.cli("pending"))
        self.assertIn("已停用 1 项来源", self.cli(confirm))
        pending = self.cli("pending")
        for item in (decision, failure):
            self.assertIn(item, pending)
        self.assertIn("10 epochs", self.cli(f"source {key}"))
        self.assertIn("10 epochs", paper.read_text(encoding="utf-8"))
        self.assertIn("已停用", self.cli(f"revise {key} 1 试图重新启用"))
