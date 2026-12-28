"""隔离验收互动答辩的动态追问、材料版本、会话及并发恢复。"""

from __future__ import annotations

import argparse
import asyncio
import io
import re
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from papertrail.config import Settings
from papertrail.project_commands import project_command
from papertrail.projects import ProjectStore
from papertrail.terminal import chat_loop


class DefenseTests(unittest.TestCase):
    """通过项目命令驱动本机答辩，使用临时库和合成实验。"""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = ProjectStore(self.root / "projects.sqlite3")
        self.project = self.store.create("本机练习", thread_id="a")["id"]
        self.store.bind("b", self.project)
        self.key = self.add("question", "验证集变化能否归因于模型？")

    def add(self, kind: str, text: str) -> str:
        return self.store.add(self.project, kind, text, "a")["id"]

    def cmd(self, command: str, thread: str = "a") -> str:
        return project_command(self.store, thread, command.removeprefix("/project "))

    def start(self, *material: str, thread: str = "a") -> str:
        return self.cmd("defense " + " ".join((self.key, *material)), thread)

    def reply(self, question: str, answer: str, thread: str = "a") -> str:
        return self.cmd(
            question.splitlines()[-1].removesuffix("完整作答") + answer, thread
        )

    def register(self, candidate: str = "B,D,v1,val,100,0,F1,82") -> list[str]:
        path = self.root / "secret log.csv"
        path.write_text(
            "method,dataset,dataset_version,split,epochs,seed,metric,value\n"
            "A,D,v1,val,50,0,F1,80\n" + candidate + "\n",
            encoding="utf8",
        )
        keys = []
        for n in (2, 3):
            preview = self.cmd(f'record-run "{path}" {n}')
            ack = self.cmd(preview.splitlines()[-1])
            keys.append(re.findall(r"show-run ([a-f0-9]{12})", ack)[0])
        path.rename(self.root / "offline.csv")
        return keys

    def test_branch_and_reassess(self) -> None:
        """相同材料下，因果越界和保守作答触发不同追问。"""
        runs = self.register()
        a = self.start(*runs)
        b = self.start(*runs, thread="b")
        self.assertEqual(a.splitlines()[:-1], b.splitlines()[:-1])
        weak = self.reply(a, "[2]=80，[3]=82。所以新方法导致提升。")
        for mark in (
            "因果越界",
            "对照缺口",
            "训练轮数 [2] 50 / [3] 100",
            "固定相同训练轮数",
            *runs,
        ):
            self.assertIn(mark, weak)
        self.assertNotIn("secret", weak)
        answer = (
            "因为训练轮数不同，[2]=80.0 与 [3]=82 仅为观察，不能归因于方法。"
            "固定训练轮数，换多个种子做配对重跑。"
        )
        good = self.reply(b, answer, "b")
        self.assertIn("撤回条件", good)
        self.assertNotIn("因果越界", good)
        self.assertNotIn("对照缺口", good)
        revised = self.reply(weak, answer + "若差异消失则撤回原判断。")
        self.assertIn("本次未再触发：因果越界", revised)
        self.assertIn("清单已覆盖", revised)
        regressed = self.reply(revised, "我记不清了。")
        self.assertIn("待补：引用缺口", regressed)
        self.assertIn("已作答 3 次", regressed)

    def test_citation_values_and_mismatched_settings(self) -> None:
        runs = self.register("B,D,v2,test,50,1,OA,82")
        first = self.start(*runs)
        wrong = self.reply(first, "[2]=82，[3]=80，只能看到差异。")
        for message in (
            "数值不符",
            "数据版本",
            "划分",
            "种子",
            "指标",
            "锁定同一数据版本",
            "用同一指标重新评分",
        ):
            self.assertIn(message, wrong)
        self.assertNotIn("固定相同训练轮数", wrong)
        for text in (
            "[2]=80%，[3]=82",
            "[2]=80.5，[3]=82",
            "[2]=80e99999，[3]=82",
            "[2]=80+1，[3]=82",
        ):
            wrong = self.reply(wrong, text)
            self.assertIn("待补：数值不符", wrong)
        self.assertIn("待补：引用缺口", self.reply(wrong, "[2]=80 [3]=82 [9]"))

    def test_negative_and_overclaim_controls(self) -> None:
        """前一句否认归因不能掩盖后一句肯定，过度推广单列。"""
        reply = self.reply(self.start(), "[1] 不能证明模型导致提升。")
        self.assertNotIn("因果越界", reply)
        self.assertIn("未选齐两条", reply)
        incomplete = self.reply(
            reply, "[1] 不能归因，固定轮数后多种子复测，若无差异则撤回。"
        )
        self.assertIn("尚缺成对登记实验", incomplete)
        self.assertNotIn("清单已覆盖", incomplete)
        reply = self.reply(incomplete, "[1] 不能直接归因，但新模型一定是提升原因。")
        self.assertIn("待补：因果越界", reply)
        reply = self.reply(reply, "[1] 所有数据集都最优。")
        self.assertIn("待补：过度推广", reply)
        self.assertNotIn(
            "待补：过度推广", self.reply(reply, "[1] 不能说明所有数据集都最优。")
        )

    def test_scope_and_retry(self) -> None:
        first = self.start()
        other = self.store.create("其他", thread_id="c")["id"]
        secret = self.store.add(other, "progress", "跨项目机密", "c")["id"]
        self.start(thread="b")
        for name in ("b", "c", "d"):
            with self.assertRaises(ValueError):
                self.reply(first, "[1] 不能归因。", name)
        for raw in (
            "defense " + secret,
            "defense " + self.key + " " + self.key,
            "defense bad",
            "defense-answer bad",
        ):
            with self.assertRaises(ValueError) as caught:
                self.cmd(raw)
            self.assertNotIn("跨项目机密", str(caught.exception))
        self.assertEqual(first, self.cmd("defense"))
        replacement = self.start()
        with self.assertRaisesRegex(ValueError, "失效"):
            self.reply(first, "[1] 旧题")
        self.store = ProjectStore(self.store.path)
        self.assertEqual(replacement, self.cmd("defense"))
        answer = "答辩私有内容"
        result = self.reply(replacement, answer)
        self.assertNotIn(answer, result)
        self.store = ProjectStore(self.store.path)
        self.assertEqual(result, self.cmd("defense"))
        with self.store._transaction() as db:
            self.assertNotIn(answer, "\n".join(db.iterdump()))

    def test_revision_retirement_and_pending(self) -> None:
        source = self.add("experiment", "手记结果")
        first = self.start(source)
        self.store.revise(self.project, source, 1, "修订后", "b")
        with self.assertRaisesRegex(ValueError, "版本"):
            self.reply(first, "[1] 回答。")
        self.key = self.add("decision", "相关决策")
        self.cmd(f"link {self.key} 1 支持 {source} 2 依据")
        second = self.start()
        self.cmd(f"retire {source} 2 已撤回")
        for call in (
            lambda: self.reply(second, "[1] 回答。"),
            lambda: self.start(source),
        ):
            with self.assertRaisesRegex(ValueError, "停用|复核"):
                call()

    def test_paper_snapshot_is_never_opened(self) -> None:
        finding = self.add("finding", "受限作者摘录")
        with self.store._transaction(write=True) as db:
            db.execute(
                """INSERT INTO item_snapshots VALUES
               (?,?,'a','scope','turn','tool','finding',1,'invalid')""",
                (finding, self.project),
            )
        with self.assertRaisesRegex(ValueError, "不展开") as caught:
            self.start(finding)
        self.assertNotIn("受限作者摘录", str(caught.exception))
        self.assertFalse((self.root / "library.sqlite3").exists())

    def test_experiment_corrupt_or_revised(self) -> None:
        a, b = self.register()
        initial = self.start(a, b)
        with self.store._transaction(write=True) as db:
            db.execute(
                "UPDATE experiment_snapshots SET source_json='{}' WHERE item_id=?", (a,)
            )
        with self.assertRaisesRegex(ValueError, "损坏"):
            self.reply(initial, "[1] 回答。")
        self.store.revise(self.project, b, 1, "不再是原值", "a")
        with self.assertRaisesRegex(ValueError, "未修订"):
            self.start(b)

    def test_duplicate_submission(self) -> None:
        """并发重复提交只有一次生效，不污染项目手记。"""
        initial = self.start()

        def attempt(_: int) -> str:
            try:
                return self.reply(initial, "[1] 暂不归因。")
            except ValueError as exc:
                return str(exc)

        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(attempt, range(4)))
        self.assertEqual(sum("已作答 1 次" in text for text in results), 1)
        self.assertEqual(sum("题码已失效" in text for text in results), 3)
        self.assertEqual(len(self.store.items(self.project)), 1)

    def test_terminal(self) -> None:
        """模拟键盘走实际终端分流，确保没有模型调用。"""
        output = io.StringIO()
        args = argparse.Namespace(
            thread="a", online=False, online_only=False, folder=None
        )
        replies = iter(
            [f"/project defense {self.key}", "reply", "/project defense", "/exit"]
        )

        def keyboard(_: str) -> str:
            text = next(replies)
            if text != "reply":
                return text
            command = re.findall(
                r"(?m)^/project defense-answer [a-f0-9]+", output.getvalue()
            )[0]
            return command + " [1] 证明模型导致提升。"

        with (
            patch("builtins.input", side_effect=keyboard),
            patch("papertrail.runtime.run_question") as model,
            redirect_stdout(output),
        ):
            asyncio.run(chat_loop(Settings(data_dir=self.root), args))
        model.assert_not_called()
        self.assertEqual(output.getvalue().count("已作答 1 次"), 2)
        self.assertIn("因果越界", output.getvalue())
