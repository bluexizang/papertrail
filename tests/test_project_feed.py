"""用临时项目与真实本机 HTTP 检查授权、停订、重启和预算。"""

from __future__ import annotations

import argparse
import asyncio
import io
import re
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from threading import Event
from unittest.mock import patch

from papertrail import project_feed as feed
from papertrail.config import PYTHON, Settings
from papertrail.project_commands import project_command
from papertrail.project_lookup import lookup
from papertrail.projects import ProjectStore
from scripts import project_feed as cli
from scripts.check_project_feed import PHRASE, THREAD, TOPIC, check, loopback, prepare


class FeedTests(unittest.TestCase):
    """用合成研究记录验证前台执行器，禁止连接公网。"""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.store = ProjectStore(self.data / "projects.sqlite3")
        server = loopback()
        self.src = server.__enter__()
        self.addCleanup(server.__exit__, None, None, None)
        self.project, self.q, self.claim, self.save = prepare(self.store, 1)
        self.preview = f'feed {self.q} {self.claim} cs.LG 60 1 "{PHRASE}"'

    def command(self, command: str) -> str:
        return project_command(self.store, THREAD, command)

    def tick(self) -> str:
        return next(feed.run_feed(self.store, THREAD, self.q, Event()))

    def test_terminal(self) -> None:
        """模拟键盘输入，复制确认命令，检查停订、状态与未发请求。"""
        from papertrail.terminal import chat_loop

        steps = iter(
            [
                f"/project watch {self.q} 方法 {TOPIC}",
                "/project " + self.preview,
                "confirm",
                "/project feed-status " + self.q,
                "/project feed-stop " + self.q,
                "/exit",
            ]
        )
        output = io.StringIO()

        def keyboard(_: str) -> str:
            step = next(steps)
            if step == "confirm":
                commands = re.findall(
                    r"^/project feed-save .+$", output.getvalue(), re.M
                )
                self.assertEqual(len(commands), 1, output.getvalue())
                return commands[0]
            return step

        args = argparse.Namespace(
            thread=THREAD, online=False, online_only=False, folder=None
        )
        with (
            patch("builtins.input", side_effect=keyboard),
            patch("papertrail.runtime.run_question") as run,
            redirect_stdout(output),
        ):
            self.assertEqual(
                asyncio.run(chat_loop(Settings(data_dir=self.data), args)), 0
            )
        run.assert_not_called()
        for expected in ("已授权，未联网", "--online", "已使用 0/1", "已停订"):
            self.assertIn(expected, output.getvalue())
        self.assertFalse(self.src.requests)

    def test_consent(self) -> None:
        self.store.bind("another", self.project)
        with self.assertRaises(ValueError):
            project_command(self.store, "another", self.save)
        for changed in ("cs.CV", "file:///etc", "https://example.invalid/"):
            with self.assertRaises(ValueError):
                self.command(self.save.replace("cs.LG", changed))
        for replacement in ("59 1", "60 0", "60 101", "60 2", "604801 1"):
            with self.assertRaises(ValueError):
                self.command(self.save.replace("60 1", replacement))
        with self.assertRaises(ValueError):
            self.command(self.save.replace(PHRASE, "different phrase"))
        self.src.now += 600
        with self.assertRaises(ValueError):
            self.command(self.save)
        with self.assertRaises(ValueError):
            self.tick()
        self.assertFalse(self.src.requests)

    def test_cli_and_concurrent_budget(self) -> None:
        self.command(self.save)
        with self.assertRaises(ValueError):
            self.command(self.save)
        args = ["--thread", THREAD, "--question", self.q]
        with (
            patch.object(cli, "ROOT", self.root),
            redirect_stderr(io.StringIO()),
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaises(SystemExit):
                cli.main(args)
            self.assertFalse(self.src.requests)
            with ThreadPoolExecutor(max_workers=2) as pool:
                self.assertEqual(
                    list(pool.map(cli.main, [args + ["--online"]] * 2)), [0, 0]
                )
        self.assertEqual(len(self.src.requests), 1)
        self.assertIn("1/1", self.command("feed-status " + self.q))

    def test_process_lock_and_shared_delay(self) -> None:
        """一个订阅等待响应时，独立进程中另一项目的授权不能取得连接。"""
        self.command(self.save)
        other = ProjectStore(self.root / "other.sqlite3")
        _, q, _, save = prepare(other, 1)
        project_command(other, THREAD, save)
        self.src.release.clear()
        child = """
import sys
import site
site.addsitedir(".runtime/site-packages")
from unittest.mock import patch
from papertrail import project_feed as feed
from papertrail.projects import ProjectStore
from pathlib import Path
store = ProjectStore(Path(sys.argv[1]))
with store._transaction() as db:
    generation = feed._active(db, sys.argv[2], sys.argv[3])["generation"]
with patch.object(feed, "_connection", side_effect=AssertionError("network")):
    with patch.object(feed, "_rate_directory", return_value=Path(sys.argv[4])):
        assert feed._check(store, sys.argv[2], sys.argv[3], generation) == (0.25, "")
"""
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(self.tick)
            try:
                self.assertTrue(self.src.entered.wait(4))
                subprocess.run(
                    [
                        str(PYTHON),
                        "-B",
                        "-c",
                        child,
                        str(other.path),
                        THREAD,
                        q,
                        str(feed._rate_directory()),
                    ],
                    cwd=Path(__file__).resolve().parents[1],
                    check=True,
                    timeout=5,
                )
            finally:
                self.src.release.set()
            self.assertIn("新增提醒 1", pending.result(timeout=5))
        with other._transaction() as db:
            generation = feed._active(db, THREAD, q)["generation"]
        self.src.now += 3
        self.assertGreater(feed._check(other, THREAD, q, generation)[0], 0)
        self.assertEqual(len(self.src.requests), 1)
        self.src.now += 0.2
        self.assertIn("新增提醒 1", next(feed.run_feed(other, THREAD, q, Event())))
        self.assertEqual(len(self.src.requests), 2)

    def test_stop_in_flight(self) -> None:
        self.command(self.save)
        self.src.release.clear()
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(self.tick)
            try:
                self.assertTrue(self.src.entered.wait(4))
                self.command("feed-stop " + self.q)
                self.command(
                    self.command(self.preview)
                    .splitlines()[-1]
                    .removeprefix("/project ")
                )
            finally:
                self.src.release.set()
            with self.assertRaises(ValueError):
                pending.result(timeout=5)
        self.assertEqual(len(self.src.requests), 1)
        with self.store._transaction() as db:
            self.assertEqual(
                db.execute("SELECT count(*) FROM feed_notices").fetchone()[0], 0
            )
        self.assertIn("0/1", self.command("feed-status " + self.q))

    def test_changed_watch(self) -> None:
        self.command(self.save)
        lookup(
            self.store,
            THREAD,
            f"watch {self.q} 方法 spectral masking with dropout",
            None,
        )
        with self.assertRaises(ValueError):
            self.tick()
        self.command(
            self.command(self.preview).splitlines()[-1].removeprefix("/project ")
        )
        self.assertIn("新增提醒 0", self.tick())
        lookup(self.store, THREAD, "unwatch " + self.q, None)
        with self.assertRaises(ValueError):
            self.tick()
        self.assertEqual(len(self.src.requests), 1)

    def test_updated_question(self) -> None:
        self.command(self.save)
        self.store.revise(self.project, self.q, 1, "new question", THREAD)
        with self.assertRaises(ValueError):
            self.tick()
        self.assertFalse(self.src.requests)

    def test_updated_claim(self) -> None:
        self.command(self.save)
        self.store.revise(self.project, self.claim, 1, "changed", THREAD)
        with self.assertRaises(ValueError):
            self.tick()
        self.assertFalse(self.src.requests)

    def test_reject_redirect_and_malformed(self) -> None:
        for status, body in [
            (302, b""),
            (200, b"<html/>"),
            (200, b"<!DOCTYPE foo><foo/>"),
            (200, b"x" * 2000001),
        ]:
            self.src.now += 60
            self.src.status = status
            self.src.body = body
            self.command(
                self.command(self.preview).splitlines()[-1].removeprefix("/project ")
            )
            self.assertIn("请求失败", self.tick())
            self.assertIn("用尽", self.tick())
        self.assertEqual(len(self.src.requests), 4)


class ReplayTests(unittest.TestCase):
    """两期演练可在测试中独立复现。"""

    def test_two_periods(self) -> None:
        self.assertFalse(check()["private_terms_sent"])
