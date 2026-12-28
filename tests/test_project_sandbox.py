"""二维原文小实验的解析、数值、实际终端和边界回归。"""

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

from papertrail.alignment_primitives import Plan, plot, run_plan
from papertrail.config import Settings
from papertrail.library import PaperLibrary
from papertrail.project_sandbox import infer_steps, sandbox_command
from papertrail.projects import ProjectStore
from papertrail.terminal import chat_loop

_TEXT = "星穹法对二维点先匹配质心，再按均方根半径等比缩放，最后拟合最优旋转。"


class SandboxTests(unittest.TestCase):
    """隔离临时文章库和项目。"""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = ProjectStore(self.root / "projects.sqlite3")
        project = self.store.create("测试", thread_id="a")
        self.store.bind("b", project["id"])
        self.library = self.root / "library.sqlite3"
        with closing(sqlite3.connect(self.library)) as db, db:
            db.executescript("""
                CREATE TABLE papers(paper_id TEXT PRIMARY KEY,title TEXT);
                CREATE TABLE passages(chunk_id TEXT PRIMARY KEY,paper_id TEXT,
                                      page INTEGER,text TEXT);
                INSERT INTO papers VALUES('p','实验');
            """)
            db.execute("INSERT INTO passages VALUES('x','p',3,?)", ("序。" + _TEXT,))

    def test_unknown_names_and_order(self) -> None:
        """名称不作条件，改变原句顺序即改变计划。"""
        self.assertEqual(infer_steps(_TEXT), ("mean", "rms", "rotate"))
        self.assertEqual(
            infer_steps(
                "For 2D points we fit a proper rotation, "
                "apply uniform scaling and align centroids."
            ),
            ("rotate", "rms", "mean"),
        )
        self.assertEqual(infer_steps("二维点的均值平移。"), ("mean",))
        for text in (
            "三维点的均值平移",
            "二维点群",
            "二维仿射加均值平移",
            "二维点不使用质心平移",
        ):
            with self.assertRaises(ValueError):
                infer_steps(text)

    def test_accuracy(self) -> None:
        """独立验证点、镜像和参数改变有可预测的误差。"""
        for steps in (("mean", "rotate", "rms"), ("rotate", "rms", "mean")):
            plan = Plan(steps, 67, 1.8, 0, 43, 128)
            main, mirror = run_plan(plan)
            self.assertLess(main.after, 1e-12)
            self.assertGreater(mirror.after, 1.0)
            self.assertEqual((main, mirror), run_plan(plan))
            self.assertEqual(len(plot(main).splitlines()), 13)
        self.assertLess(run_plan(Plan(("mean",)))[0].after, 1e-12)
        self.assertGreater(run_plan(Plan(("mean",), 90))[0].after, 1)

    def test_resource_validation(self) -> None:
        """拒绝非有限数、注入操作和超预算输入。"""
        for plan in (
            Plan(("open",)),
            Plan(()),
            Plan(("rms", "rms")),
            Plan(("mean",), size=4096),
            Plan(("mean",), size=9),
            Plan(("mean",), seed=-1),
            Plan(("mean",), scale=0),
            Plan(("mean",), noise=float("nan")),
            Plan(("mean",), angle=float("inf")),
        ):
            with (
                self.assertRaises(ValueError),
                patch("papertrail.alignment_primitives._trial") as trial,
            ):
                run_plan(plan)
            trial.assert_not_called()
        for value in ("-181", "1e9", "NaN", "0;quit", "__import__"):
            with self.assertRaises(ValueError):
                sandbox_command(self.store, "a", ["sandbox", "p", "1", value], ["p"])

    def test_denied_and_stale(self) -> None:
        """复跑检查原文、会话和权限，即使改动在选区之外。"""
        args = ["sandbox", "p", "1", f"2:{len(_TEXT) + 2}"]
        result = sandbox_command(self.store, "a", args, ["p"])
        back = shlex.split(re.search(r"(?m)^/project sandbox .+$", result)[0])[1:]
        self.assertEqual(result, sandbox_command(self.store, "a", back, None))
        with patch("papertrail.project_sandbox._read") as reader:
            for scope in ([], ["q"]):
                with self.assertRaisesRegex(ValueError, "范围"):
                    sandbox_command(self.store, "a", back, scope)
            reader.assert_not_called()
        with self.assertRaisesRegex(ValueError, "变化"):
            sandbox_command(self.store, "b", back, ["p"])
        with closing(sqlite3.connect(self.library)) as db, db:
            db.execute("UPDATE passages SET text=text||'改'")
        with patch("papertrail.project_sandbox.run_plan") as runner:
            with self.assertRaisesRegex(ValueError, "变化"):
                sandbox_command(self.store, "a", back, ["p"])
            runner.assert_not_called()

    def test_pure_boundary(self) -> None:
        """解析和数值阶段不打开文件、不创建套接字、不运行程序。"""
        with (
            patch("builtins.open") as file,
            patch("socket.socket") as sock,
            patch("subprocess.Popen") as process,
            patch("os.system") as system,
        ):
            plot(run_plan(Plan(infer_steps(_TEXT)))[0])
            for extra in (
                "open('sample.txt')",
                "https://example.invalid",
                "执行命令",
                "运行循环",
                "a" * 1024,
            ):
                with self.assertRaises(ValueError):
                    infer_steps(_TEXT + extra)
            for target in (file, sock, process, system):
                target.assert_not_called()

    def test_actual_terminal(self) -> None:
        """经实际 TXT 入库、聊天路由、重开、收窄权限与原文变更。"""
        settings = Settings(data_dir=self.root / "cli")
        path = self.root / "sample.txt"
        path.write_text(_TEXT, encoding="utf8")
        with closing(PaperLibrary(settings)) as lib:
            pid = lib.ingest(path, keyword_only=True)["paper_id"]

        def cli(*commands: str, online: bool = False) -> str:
            """仅替换键盘输入，并监视模型调用。"""
            args = argparse.Namespace(
                thread="r", online=False, online_only=online, folder=None
            )
            stream = io.StringIO()
            with (
                patch("builtins.input", side_effect=[*commands, "/exit"]),
                patch("papertrail.runtime.run_question") as model,
                redirect_stdout(stream),
            ):
                asyncio.run(chat_loop(settings, args))
            model.assert_not_called()
            return stream.getvalue()

        initial = cli("/project create 对齐", f"/project sandbox {pid} 1")
        self.assertIn("mean → rms → rotate", initial)
        back = re.search(r"(?m)^/project sandbox .+$", initial)[0]
        self.assertIn("镜像对照", cli(back))
        self.assertIn("仅限在线", cli(back, online=True))
        with closing(sqlite3.connect(settings.data_dir / "library.sqlite3")) as db, db:
            db.execute("UPDATE passages SET text=text||'补充' WHERE paper_id=?", (pid,))
        self.assertIn("已变化", cli(back))
