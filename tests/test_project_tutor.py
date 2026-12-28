"""用本地临时项目和合成论文测试个人知识路线、恢复与重新授权。"""

from __future__ import annotations

import argparse
import asyncio
import io
import re
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from papertrail.config import Settings
from papertrail.library import PaperLibrary
from papertrail.project_commands import project_command
from papertrail.project_lookup import lookup
from papertrail.projects import ProjectStore
from papertrail.terminal import chat_loop


class TutorTests(unittest.TestCase):
    """两个会话学习同一条目和同一篇材料。"""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = ProjectStore(self.root / "projects.sqlite3")
        self.project = self.store.create("同一项目", thread_id="a")["id"]
        self.store.bind("b", self.project)
        self.key = self.store.add(self.project, "question", "如何解读指标？", "a")["id"]
        self.library = self.root / "library.sqlite3"
        with closing(sqlite3.connect(self.library)) as db, db:
            db.executescript("""
              CREATE TABLE papers(paper_id TEXT PRIMARY KEY,title TEXT);
              CREATE TABLE passages(chunk_id TEXT PRIMARY KEY,paper_id TEXT,
                page INTEGER,text TEXT);
              INSERT INTO papers VALUES('p','共同阅读'),('q','范围外');
              INSERT INTO passages VALUES('a','p',1,'F1，保密正文 123');
              INSERT INTO passages VALUES('b','p',2,'权重与损失');
              INSERT INTO passages VALUES('c','p',3,'对照实验和基线');
              INSERT INTO passages VALUES('d','p',4,'F1 和 baseline');
              INSERT INTO passages VALUES('e','p',5,'其他话题');
              INSERT INTO passages VALUES('f','q',6,'受限 F1');
            """)

    def cmd(self, raw: str, thread: str = "a") -> str:
        return lookup(self.store, thread, raw, ["p"])

    def open(self, n: int = 1, thread: str = "a") -> str:
        return self.cmd(f"tutor {self.key} p {n}", thread)

    def submit(self, text: str, value: str, thread: str = "a") -> str:
        command = text.splitlines()[-1].removeprefix("/project ").removesuffix("数值")
        return self.cmd(command + value, thread)

    def test_reader_progress_and_scaffolding(self) -> None:
        """同一自评下答错两次插入基础练习，重测新题才解除前置。"""
        for thread in ("a", "b"):
            project_command(self.store, thread, f"learn mark {self.key} 1 已掌握")
        a = self.open()
        b = self.open(thread="b")
        self.assertEqual(
            [line for line in a.splitlines() if not line.startswith("/project ")],
            [line for line in b.splitlines() if not line.startswith("/project ")],
        )
        self.assertNotIn("保密正文", a)
        a = self.submit(a, "75%")
        self.assertIn("剩余 2 步 · 查全率 → F1", a)
        b = self.submit(b, "0.6", "b")
        self.assertIn("自评与实答不一致", b)
        self.assertIn("所答值与同题的查全率一致", b)
        b = self.submit(b, "7/11", "b")
        self.assertIn("剩余 4 步 · 预测阳性数 → 查准率 → 查全率 → F1", b)
        self.assertIn("连错 2 次", b)
        b = self.submit(b, "8", "b")
        self.assertIn("TP=8", b)
        self.assertIn("基础练习已通过", b)
        b = self.submit(b, "4/5", "b")
        self.assertNotIn("反复困难", b)
        self.assertNotIn("自评与实答不一致", b)
        self.assertIn("剩余 2 步", b)
        self.assertIn("查准率 1 次已通过", self.cmd("tutor"))
        self.assertIn("自评已掌握 1/1", project_command(self.store, "b", "learn"))

    def test_exact_readback(self) -> None:
        """精读码须打开对应概念，交换会话或更改正文均拒绝。"""
        code = re.findall(r"(?m)^/project (study open .+)$", self.open())[0]
        self.assertIn("[0,2)", self.cmd(code))
        self.assertNotIn("保密正文", code)
        with self.assertRaisesRegex(ValueError, "变化"):
            self.cmd(code, "b")
        with closing(sqlite3.connect(self.library)) as db, db:
            db.execute("UPDATE passages SET text='修订 F1' WHERE chunk_id='a'")
        with self.assertRaisesRegex(ValueError, "变化"):
            self.cmd(code)

    def test_retest_dependency(self) -> None:
        text = self.open()
        for answer in ("0.75", "3/5", "0.667"):
            text = self.submit(text, answer)
        self.assertIn("剩余 0 步", text)
        retest = self.cmd("tutor-retest 2")
        self.assertIn("剩余 2 步 · 查全率 → F1", retest)
        self.assertIn("TP=7", retest)
        with self.assertRaises(ValueError):
            self.cmd("tutor-retest 3")
        last = self.submit(retest, "7/11")
        self.assertIn("TP=7", last)
        self.assertIn("剩余 0 步", self.submit(last, "7/10"))
        self.assertIn("查准率 → F1", self.cmd("tutor-retest"))

    def test_loss_and_switch_recovery(self) -> None:
        text = self.open(2)
        next_question = self.submit(text, "3/2")
        self.assertIn("局部导数", next_question)
        self.open(3)
        with self.assertRaisesRegex(ValueError, "已失效"):
            self.submit(next_question, "2")
        self.store = ProjectStore(self.store.path)
        recovered = self.open(2)
        self.assertIn("剩余 2 步 · 局部导数 → 总梯度", recovered)
        last = self.submit(recovered, "2")
        self.assertIn("剩余 0 步", self.submit(last, "-1"))

    def test_experiment_sign_and_missing_pairs(self) -> None:
        text = self.open(3)
        second = self.submit(text, "1")
        wrong = self.submit(second, "2")
        self.assertIn("符号相反", wrong)
        last = self.submit(wrong, "-3")
        self.assertIn("剩余 0 步", self.submit(last, "0.5"))

    def test_scope_and_validation(self) -> None:
        with self.assertRaisesRegex(ValueError, "多个主题"):
            self.open(4)
        with self.assertRaisesRegex(ValueError, "未命中"):
            self.open(5)
        with self.assertRaisesRegex(ValueError, "未命中"):
            self.cmd(f"tutor {self.key} p 1 损失权重")
        self.assertIn("对照实验", self.cmd(f"tutor {self.key} p 4 对照实验"))
        with patch("papertrail.project_lookup._read") as reader:
            for raw in ("tutor", "tutor-retest", f"tutor {self.key} q 1"):
                with self.assertRaisesRegex(ValueError, "范围"):
                    lookup(self.store, "a", raw, [])
            reader.assert_not_called()
        other = self.store.create("另一个项目", thread_id="c")["id"]
        other_key = self.store.add(other, "question", "其他私密问题", "c")["id"]
        with self.assertRaisesRegex(ValueError, "当前项目"):
            self.cmd(f"tutor {other_key} p 1")
        first = self.open()
        self.open(thread="b")
        with self.assertRaisesRegex(ValueError, "已失效"):
            self.submit(first, "3/4", "b")
        raw = first.splitlines()[-1].removeprefix("/project ").replace("数值", "3/4")
        with self.assertRaisesRegex(ValueError, "范围"):
            lookup(self.store, "a", raw, ["q"])
        self.assertEqual(first, self.cmd("tutor"))

    def test_versions_and_retirement(self) -> None:
        text = self.open()
        with closing(sqlite3.connect(self.library)) as db, db:
            db.execute("UPDATE passages SET text='新修订 F1' WHERE chunk_id='a'")
        with self.assertRaisesRegex(ValueError, "变化"):
            self.submit(text, "3/4")
        text = self.submit(self.open(), "3/4")
        self.store.revise(self.project, self.key, 1, "问题改变", "b")
        with self.assertRaisesRegex(ValueError, "变化"):
            self.submit(text, "3/5")
        fresh = self.open()
        self.assertIn("剩余 3 步", fresh)
        self.assertIn("v2", fresh)
        project_command(self.store, "b", f"retire {self.key} 2 已过期")
        with self.assertRaisesRegex(ValueError, "停用"):
            self.submit(fresh, "3/4")

    def test_invalid_answers_and_damaged_state(self) -> None:
        first = self.open()
        for value in ("1/0", "NaN", "-1e10", "1+1", "75%%", "9" * 5000):
            with self.assertRaises(ValueError):
                self.submit(first, value)
        self.assertEqual(first, self.cmd("tutor"))
        with self.store._transaction(write=True) as db:
            db.execute("UPDATE tutor_progress SET scores='[]'")
        with self.assertRaisesRegex(ValueError, "损坏"):
            self.submit(first, "3/4")
        with self.store._transaction() as db:
            self.assertEqual(
                db.execute("SELECT scores FROM tutor_progress").fetchone()[0], "[]"
            )

    def test_concurrent_replay(self) -> None:
        first = self.open()

        def submit(_: int) -> str:
            try:
                return self.submit(first, "0.123456789")
            except ValueError as exc:
                return str(exc)

        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(submit, range(4)))
        self.assertEqual(sum("未通过" in v for v in results), 1)
        self.assertEqual(sum("已失效" in v for v in results), 3)
        self.assertNotIn("反复困难", self.cmd("tutor"))
        with self.store._transaction() as db:
            dump = "\n".join(db.iterdump())
        self.assertNotIn("0.123456789", dump)
        self.assertNotIn("保密正文", dump)

    def test_terminal_real_txt(self) -> None:
        """通过真实本地入库及终端路由跨进程式重开题目。"""
        settings = Settings(data_dir=self.root / "terminal")
        source = self.root / "synthetic.txt"
        source.write_text("We report precision and recall.", encoding="utf8")
        with closing(PaperLibrary(settings)) as library:
            pid = library.ingest(source, keyword_only=True)["paper_id"]
        store = ProjectStore(settings.data_dir / "projects.sqlite3")
        project = store.create("课堂", thread_id="t")["id"]
        key = store.add(project, "question", "如何理解分类结果？", "t")["id"]

        def cli(command: str, online: bool = False) -> str:
            args = argparse.Namespace(
                thread="t", online=False, online_only=online, folder=None
            )
            output = io.StringIO()
            with (
                patch("builtins.input", side_effect=[command, "/exit"]),
                patch("papertrail.runtime.run_question") as model,
                redirect_stdout(output),
            ):
                asyncio.run(chat_loop(settings, args))
            model.assert_not_called()
            return output.getvalue()

        first = cli(f"/project tutor {key} {pid} 1")
        command = re.findall(r"(?m)^/project tutor-answer [a-f0-9]+", first)[0] + " 3/4"
        self.assertIn("仅限在线", cli(command, True))
        self.assertIn("剩余 2 步", cli(command))
        self.assertIn("剩余 2 步", cli("/project tutor"))
