"""验证精读选区的逐字定位、按目的切换、跨会话隔离和终端回读。"""

from __future__ import annotations

import argparse
import asyncio
import io
import re
import shlex
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from papertrail.config import Settings
from papertrail.library import PaperLibrary
from papertrail.project_reading import reading_command
from papertrail.projects import ProjectStore
from papertrail.terminal import chat_loop
from tests.helpers import write_fixture_pdf

_LOSS = "λ L_aux"
_TEXT = "损失项🧭 T = λ L_aux。另有 (x-y)^2 和 -ln p。"
_LINES = [
    "任务是识别十类样本。输入为多通道光谱。",
    "其中 λ 表示辅助项权重。",
    _TEXT,
    "训练数据集为 Z 划分 A。训练 35 轮，学习率 0.002。",
    "假设不同域共享同一类别集合。局限是仅在无噪声下验证。",
    "未来可替换辅助项。结果表明类间间隔更大。",
    "表 2 | 类别 | F1\nA | 0.81\nB | 0.81",
]


class ReadingTests(unittest.TestCase):
    """构造合成多页索引，混入其他论文防止跨篇拼接。"""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = ProjectStore(self.root / "projects.sqlite3")
        self.project = self.store.create("研读", thread_id="a")["id"]
        self.store.bind("b", self.project)
        self.library = self.root / "library.sqlite3"
        with closing(sqlite3.connect(self.library)) as db, db:
            db.executescript(
                """CREATE TABLE papers(paper_id TEXT PRIMARY KEY, title TEXT);
                CREATE TABLE passages(chunk_id TEXT PRIMARY KEY, paper_id TEXT,
                                      page INTEGER, text TEXT);
                INSERT INTO papers VALUES('p','测试'),('q','外篇');
                INSERT INTO passages VALUES('q1','q',3,'外篇假设，训练 999 轮。');"""
            )
            db.executemany(
                "INSERT INTO passages VALUES (?,?,?,?)",
                [(f"p{i}", "p", i, text) for i, text in enumerate(_LINES, 1)],
            )

    def read(self, command: str, thread: str = "a") -> str:
        """按终端分词，默认仅授权一篇。"""
        args = shlex.split(command.removeprefix("/project "))
        return reading_command(self.store, thread, args, ["p"])

    def back(self, output: str) -> str:
        """提取唯一的原目的、原选区重开命令。"""
        found = re.findall(r"(?m)^/project study open \S+$", output)
        self.assertEqual(len(found), 1, output)
        return found[0]

    def test_all_purposes_keep_original_selection(self) -> None:
        """每种目的必须拿到对应的原文证据，同时保留最初选择。"""
        begin = _TEXT.index(_LOSS)
        end = begin + len(_LOSS)
        initial = self.read(f"study p 3 方法 {begin}:{end}")
        back = self.back(initial)
        self.assertNotIn(_LOSS, back)
        self.store = ProjectStore(self.store.path)
        expected = {
            "速读": "任务是识别十类样本",
            "入门": "λ 表示辅助项权重",
            "方法": "损失项🧭",
            "复现": "学习率 0.002",
            "批判": "不同域共享同一类别集合",
            "创新": "未来可替换辅助项",
            "写作": "结果表明类间间隔更大",
        }
        for mode, phrase in expected.items():
            with self.subTest(mode=mode):
                output = self.read(f"{back} {mode}")
                self.assertIn(f"{mode}精读", output)
                self.assertIn(f"页 3 · #3 · p3 · [{begin},{end})\n│ {_LOSS}", output)
                self.assertIn(phrase, output)
                self.assertIn("待查问题", output)
                self.assertNotIn("外篇", output)
                self.assertEqual(back, self.back(output))
        critic = self.read(back + " 批判")
        self.assertIn("假设 · 页 5", critic)
        self.assertIn("局限是仅在无噪声下验证", critic)
        self.assertIn("令 λ = 0", critic)
        self.assertIn("未命中“消融或去除该项的对照”", critic)
        self.assertIn("未命中“种子”", self.read(back + " 复现"))
        self.assertEqual(initial, self.read(back))
        self.assertEqual(self.store.timeline(self.project), [])

    def test_derivation_examples_and_unsupported(self) -> None:
        """只对可辨认的精确公式给出有假设标记的教学演算。"""
        for term, derivative, numerical in (
            (_LOSS, "∂T/∂L_aux = λ", "0.2 × 3 = 0.6"),
            ("(x-y)^2", "2(x − y)", "(5 − 3)² = 4"),
            ("-ln p", "−1/p", "0.6931"),
        ):
            back = self.back(self.read(f'study p 3 方法 "{term}"'))
            derive = self.read(back + " 推导")
            self.assertIn(derivative, derive)
            self.assertIn("额外假设", derive)
            self.assertIn(numerical, self.read(back + " 入门 例子"))
        whole = self.back(self.read("study p 3 方法"))
        self.assertIn("无法可靠解析", self.read(whole + " 推导"))

    def test_repeated_table_cells_and_context(self) -> None:
        """相同表格数值不猜测目标类别，按字符定位第二个单元格。"""
        prompt = self.read("study p 7 写作 0.81")
        choices = re.findall(r"(?m)^/project study open \S+$", prompt)
        self.assertEqual(len(choices), 2)
        second = self.read(choices[1] + " 上下文")
        start = _LINES[-1].rindex("0.81")
        self.assertIn(f"[{start},{start + 4})\n│ 0.81", second)
        self.assertIn("│ B | 0.81", second)
        self.assertIn("上下文原文 · 页 6", second)
        self.assertNotIn("上下文原文 · 页 5", second)

    def test_changed_page_text_and_context_reject_old_code(self) -> None:
        """页码、选区以外的正文或引用的邻段变化都必须阻止旧定位。"""
        for sql in (
            "UPDATE passages SET text=text||'修改' WHERE chunk_id='p3'",
            "UPDATE passages SET page=9 WHERE chunk_id='p3'",
            "UPDATE passages SET text='新假设' WHERE chunk_id='p5'",
            "DELETE FROM passages WHERE chunk_id='p3'",
        ):
            back = self.back(self.read("study p 3 复现 0:2"))
            with closing(sqlite3.connect(self.library)) as db, db:
                db.execute(sql)
            with self.assertRaisesRegex(ValueError, "变化"):
                self.read(back)

    def test_denied_scope_no_read_and_cross_thread_code(self) -> None:
        """授权收窄时禁止访问索引，同项目其他线程也不能直接复用旧定位码。"""
        back = self.back(self.read("study p 3 入门 λ"))
        with patch("papertrail.project_lookup._read") as reader:
            for scope in ([], ["q"]):
                for cmd in (back, "/project study p 3 入门"):
                    with self.assertRaisesRegex(ValueError, "范围"):
                        reading_command(self.store, "a", shlex.split(cmd)[1:], scope)
            reader.assert_not_called()
        with self.assertRaisesRegex(ValueError, "变化"):
            self.read(back, "b")
        with self.assertRaisesRegex(ValueError, "绑定"):
            self.read(back, "unknown")
        with self.assertRaisesRegex(ValueError, "变化"):
            self.read(back.replace("p:3:", "p:2:"))

    def test_invalid_spans_and_no_hits(self) -> None:
        """拒绝越界、空白和大小写错误；没有线索不可推断文章未报告。"""
        for selector in ("1:1", "0:999999", "8:3", "lambda", "L_AUX"):
            with self.assertRaises(ValueError):
                self.read(f"study p 3 入门 {selector}")
        with closing(sqlite3.connect(self.library)) as db, db:
            db.execute("DELETE FROM passages WHERE chunk_id!='p3'")
        output = self.read("study p 1 批判 λ")
        self.assertIn("入库文本未命中", output)
        self.assertIn("不能证明作者遗漏", output)
        self.library.rename(self.root / "offline.sqlite3")
        with self.assertRaises(ValueError):
            self.read("study p 1 复现 λ")
        self.assertFalse(self.library.exists())

    def test_real_pdf_pages(self) -> None:
        """通过实际 PDF 文本解析验证选区、假设与限制的独立物理页码。"""
        settings = Settings(data_dir=self.root / "pdf")
        path = self.root / "generated.pdf"
        write_fixture_pdf(
            path,
            [
                "We assume no unseen classes in our target domain.",
                "The auxiliary loss is lambda * L_aux.",
                "Limitations include missing labels. We ablate the alignment step.",
            ],
        )
        with closing(PaperLibrary(settings)) as library:
            pid = library.ingest(path, keyword_only=True)["paper_id"]
        self.store = ProjectStore(settings.data_dir / "projects.sqlite3")
        self.store.create("PDF", thread_id="a")
        first = reading_command(
            self.store, "a", ["study", pid, "2", "方法", "lambda * L_aux"], [pid]
        )
        back = shlex.split(self.back(first))[1:]
        answer = reading_command(self.store, "a", [*back, "批判", "推导"], [pid])
        self.assertIn("直接原文 · 页 2", answer)
        self.assertIn("假设 · 页 1", answer)
        self.assertIn("限制或对照 · 页 3", answer)
        self.assertIn("∂T/∂λ = L_aux", answer)
        self.assertNotIn("未命中“消融", answer)

    def test_terminal_real_txt_reopen_and_online_denial(self) -> None:
        """实际导入 TXT 并从终端复制定位码，重启后切换阅读目标。"""
        settings = Settings(data_dir=self.root / "cli")
        path = self.root / "paper.txt"
        path.write_text("\n".join(_LINES), encoding="utf-8")
        with closing(PaperLibrary(settings)) as library:
            pid = library.ingest(path, keyword_only=True)["paper_id"]

        def cli(*commands: str, online: bool = False) -> str:
            """模拟键盘输入，不代替命令路由或数据访问。"""
            args = argparse.Namespace(
                thread="r", online=False, online_only=online, folder=None
            )
            output = io.StringIO()
            with (
                patch("builtins.input", side_effect=[*commands, "/exit"]),
                patch("papertrail.runtime.run_question") as model,
                redirect_stdout(output),
            ):
                asyncio.run(chat_loop(settings, args))
            model.assert_not_called()
            return output.getvalue()

        initial = cli("/project create 精读", f'/project study {pid} 1 方法 "{_LOSS}"')
        self.assertIn("文本行块 1–9", initial)
        back = self.back(initial)
        self.assertIn("∂T/∂L_aux", cli(back + " 推导"))
        self.assertIn("0.6", cli(back + " 例子"))
        self.assertIn("35 轮", cli(back + " 复现"))
        self.assertIn("类别集合", cli(back + " 批判"))
        self.assertIn("仅限在线", cli(back, online=True))
