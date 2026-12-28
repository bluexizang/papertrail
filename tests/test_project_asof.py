"""历史重分析的时间、原文、版本、隔离与真实终端回归。"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from papertrail.config import PYTHON, Settings
from papertrail.knowledge_bases import KnowledgeBaseRegistry
from papertrail.project_asof import asof_command
from papertrail.sessions import SessionStore
from papertrail.terminal import chat_loop
from scripts import check_project_asof as check
from scripts import project_asof as direct


class ReplayTests(unittest.TestCase):
    """使用产品写入路径，仅在隔离库内改写测试用 UTC 时间。"""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store, self.keys = check._seed(self.root)

    def history(self, day: str = check.DAY) -> str:
        """按指定北京时间创建独立回放。"""
        return asof_command(self.store, "t", ["asof", day], None)

    def test_measured_requests(self) -> None:
        """要求未来标记不出现在真实历史输入、白名单回执与输出中。"""
        root = self.root / "probe"
        root.mkdir()
        with patch(
            "socket.socket.connect", side_effect=AssertionError("禁止联网")
        ) as sock:
            result = check.diagnose(root)
        sock.assert_not_called()
        self.assertEqual(len(result["checks"]), 15)
        for case, passed in result["checks"].items():
            with self.subTest(case=case):
                self.assertTrue(passed, case)

    def test_cutoff_and_scope(self) -> None:
        """边界前一秒没有材料，非法时间与无授权请求直接拒绝。"""
        self.assertIn("无可核实条目", self.history(check.DAY + "T23:59:58"))
        self.assertEqual(self.history(check.DAY + "T23:59:59"), self.history())
        for arg in (
            "2026-02-29",
            "9999-12-31",
            "2026-11-30T24:00:00",
            "2026-11-30Z",
            "",
        ):
            with self.assertRaises(ValueError):
                self.history(arg)
        with self.assertRaisesRegex(ValueError, "绑定"):
            asof_command(self.store, "wrong", ["asof", check.DAY], None)
        with self.assertRaisesRegex(ValueError, "范围"):
            asof_command(self.store, "t", ["asof", check.DAY], [])
        with self.assertRaises(ValueError):
            asof_command(self.store, "t", ["asof", check.DAY, "--online"], None)

    def test_review_changes(self) -> None:
        """新的人工反驳不改变旧判断；生效后将两级依赖一起隔离。"""
        previous = self.history()
        check._confirm(self.store, f"review {self.keys['paper']} 1 反驳 PT_CHANGED")
        with self.store._transaction(write=True) as db:
            db.execute(
                "UPDATE finding_reviews SET created_at=? WHERE verdict='反驳'",
                (check.NEW,),
            )
        self.assertEqual(previous, self.history())
        result = self.history("2026-12-01")
        self.assertIn("当时人工复核 · 反驳", result)
        self.assertNotIn("PT_DOWNSTREAM", result)
        self.assertNotIn("PT_OLD_DECISION", result)

    def test_retirement_does_not_rewrite_history(self) -> None:
        """实验失效必须依据同版停用时间，不能使用当前状态视图倒填。"""
        previous = self.history()
        log = self.root / "runs.csv"
        log.write_text(
            log.read_text(encoding="utf8").replace("0.42", "0.31"), encoding="utf8"
        )
        check._confirm(self.store, f'audit-run "{log}"')
        with self.store._transaction(write=True) as db:
            db.execute("UPDATE retired_notes SET created_at=?", (check.NEW,))
        self.assertEqual(previous, self.history())
        now = self.history("2026-12-01")
        self.assertIn("无可用冻结实验", now)
        for value in ("PT_RUN", "PT_OLD_DECISION", "PT_DOWNSTREAM"):
            self.assertNotIn(value, now)
        with self.store._transaction(write=True) as db:
            db.execute("DELETE FROM retired_notes")
        with self.assertRaisesRegex(ValueError, "无法可靠"):
            self.history()

    def test_unknown_dates(self) -> None:
        """旧库没有 UTC 时间或版本时间倒置时不猜测。"""
        for stamp in ("unknown", "2026-01-01 00:00:00"):
            with self.store._transaction(write=True) as db:
                db.execute(
                    "UPDATE item_revisions SET created_at=? WHERE id=? AND version=2",
                    (stamp, self.keys["decision"]),
                )
            with self.assertRaisesRegex(ValueError, "无法可靠"):
                self.history()

    def test_corrupt_materials(self) -> None:
        """摘要损坏时隔离依据与判断，保留不相关约束。"""
        with self.store._transaction(write=True) as db:
            db.execute("UPDATE experiment_snapshots SET source_json='{}'")
            db.execute(
                "UPDATE item_snapshots SET source_json="
                "replace(source_json,'PT_OLD_SOURCE','PT_TAMPERED')"
            )
        result = self.history()
        self.assertIn("无法校验", result)
        self.assertIn("PT_OLD_RULE", result)
        for label in ("PT_TAMPERED", "PT_OLD_DECISION", "PT_DOWNSTREAM", "PT_RUN"):
            self.assertNotIn(label, result)

    def test_multi_paper(self) -> None:
        """复合来源有一篇未授权就整项排除，不能只滤掉其中一段。"""
        source = check._source("mix", "PT_MIX")
        source["evidence"] += check._source("secret", "PT_SECRET")["evidence"]
        self.store.save_snapshot(
            self.keys["project"], "t", "finding", "PT_MIX_TITLE", source
        )
        with self.store._transaction(write=True) as db:
            db.execute("UPDATE item_revisions SET created_at=?", (check.OLD,))
        self.assertIn("PT_SECRET", self.history())
        result = asof_command(self.store, "t", ["asof", check.DAY], ["alpha", "mix"])
        self.assertIn("PT_OLD_SOURCE", result)
        self.assertNotIn("PT_MIX", result)
        self.assertNotIn("PT_SECRET", result)

    def test_unregistered_notes(self) -> None:
        """未登记的实验和未绑定冻结片段的发现不能升格为证据。"""
        for kind in ("finding", "experiment"):
            self.store.add(self.keys["project"], kind, "PT_UNVERIFIED", "t")
        with self.store._transaction(write=True) as db:
            db.execute("UPDATE item_revisions SET created_at=?", (check.OLD,))
        result = self.history()
        self.assertNotIn("PT_UNVERIFIED", result)
        self.assertIn("未冻结的实验", result)

    def test_direct_process(self) -> None:
        """直接启动独立入口，捕获全部输出，比较核心库字节摘要。"""
        check._future(self.store, self.keys)
        sessions = SessionStore(self.root)
        sessions.acquire("t", "test")
        sessions.save(
            "t",
            "test",
            {
                "scope": {"source_mode": "local", "paper_ids": None},
                "extra": "PT_FUTURE_HISTORY",
            },
            release=True,
        )

        def contents() -> dict[str, str]:
            return {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in self.root.glob("*.sqlite3")
            }

        before = contents()
        process = subprocess.run(
            [
                str(PYTHON),
                "-B",
                str(Path(direct.__file__).resolve()),
                check.DAY,
                "--thread",
                "t",
                "--data-dir",
                str(self.root),
            ],
            env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
            capture_output=True,
            text=True,
            encoding="utf8",
            timeout=90,
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(process.stdout.strip(), self.history())
        self.assertEqual(before, contents())
        for marker in ("PT_FUTURE", "PT_PRIVATE", "当前研究项目", "后续差异"):
            self.assertNotIn(marker, process.stdout + process.stderr)

    def test_direct_scope(self) -> None:
        """已持久化知识库和显式选篇只可取交集；仅在线或缺库不能退回全库。"""
        sessions = SessionStore(self.root)
        kb = KnowledgeBaseRegistry(self.root)
        key = kb.create("仅乙")["id"]
        kb.add_papers(key, ["beta"])

        def call(expected: int, *extra: str) -> str:
            output = io.StringIO()
            with redirect_stdout(output), redirect_stderr(output):
                code = direct.main(
                    [check.DAY, "--thread", "t", "--data-dir", str(self.root), *extra]
                )
            self.assertEqual(code, expected, output.getvalue())
            return output.getvalue()

        def scope(**fields: object) -> None:
            sessions.acquire("t", "owner")
            sessions.save(
                "t",
                "owner",
                {"scope": {"source_mode": "local", "paper_ids": None, **fields}},
                release=True,
            )

        scope(knowledge_base_ids=[key])
        self.assertNotIn("PT_OLD_SOURCE", call(0))
        self.assertIn("范围为空", call(2, "--papers", "alpha"))
        scope(knowledge_base_id=key)
        self.assertNotIn("PT_OLD_SOURCE", call(0))
        scope(paper_ids=["beta"])
        self.assertNotIn("PT_OLD_SOURCE", call(0, "--papers", "beta,alpha"))
        scope(source_mode="online")
        self.assertIn("不允许", call(2))
        scope(folder_id="missing")
        self.assertIn("只读", call(2))
        self.assertFalse((self.root / "folders.sqlite3").exists())

    def test_direct_invalid_scope(self) -> None:
        """没有持久化会话或范围字段畸形时，拒绝隐式全库回退。"""
        sessions = SessionStore(self.root)
        with self.assertRaises(ValueError):
            direct._scope(self.root, "t", None)

        def save(auto: object, **fields: object) -> None:
            sessions.acquire("t", "owner")
            sessions.save(
                "t",
                "owner",
                {
                    "auto_papers": auto,
                    "scope": {"source_mode": "local", "paper_ids": None, **fields},
                },
                release=True,
            )

        for invalid in (
            {"knowledge_base_id": ""},
            {"knowledge_base_id": 0},
            {"knowledge_base_ids": [None]},
            {"knowledge_base_ids": []},
            {"knowledge_base_ids": [" "]},
            {"knowledge_base_ids": "beta"},
            {"knowledge_base_id": "a", "knowledge_base_ids": ["a", "b"]},
            {"folder_id": []},
            {"folder_id": ""},
            {"folder_id": False},
            {"paper_ids": [" alpha"]},
            {"paper_ids": [1]},
            {"paper_ids": "alpha"},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                save(True, **invalid)
                direct._scope(self.root, "t", None)
        for auto in (1, "true", None, False):
            save(auto)
            with self.assertRaises(ValueError):
                direct._scope(self.root, "t", None)
        save(True, paper_ids=["beta"])
        self.assertEqual(direct._scope(self.root, "t", None), ["beta"])
        self.assertEqual(direct._scope(self.root, "t", ["alpha"]), [])

    def test_terminal_scope(self) -> None:
        """从终端核对仅在线拒绝和知识库授权收窄，禁止进入问答模型。"""
        check._future(self.store, self.keys)
        kb = KnowledgeBaseRegistry(self.root)
        key = kb.create("仅乙")["id"]
        kb.add_papers(key, ["beta"])
        args = argparse.Namespace(
            thread="t", online=False, online_only=False, folder=None
        )
        cmd = "/project asof " + check.DAY
        inputs = [cmd + " --diff", f"/kb use {key}", cmd, "/scope online", cmd, "/exit"]
        out = io.StringIO()
        boundaries: list[int] = []
        commands = iter(inputs)

        def keyboard(_: str) -> str:
            boundaries.append(out.tell())
            return next(commands)

        with (
            patch("builtins.input", side_effect=keyboard),
            patch("papertrail.runtime.run_question") as run,
            redirect_stdout(out),
        ):
            code = asyncio.run(chat_loop(Settings(data_dir=self.root), args))
        self.assertEqual(code, 0)
        run.assert_not_called()
        # 启动横幅会显示今天的项目手记，不能把它当作历史报告的一部分。
        self.assertEqual(len(boundaries), len(inputs))
        banner = out.getvalue()[: boundaries[0]]
        screen = out.getvalue()[boundaries[0] :]
        self.assertEqual(screen.count("历史重分析 · 北京时间"), 2)
        self.assertNotIn("PT_FUTURE_PAPER", banner)
        self.assertEqual(screen.count("PT_OLD_SOURCE"), 1)
        self.assertEqual(screen.count("PT_OLD_RULE"), 2)
        self.assertIn("后续差异", screen)
        self.assertIn("仅限在线", screen)
        self.assertNotIn("PT_FUTURE", screen)
