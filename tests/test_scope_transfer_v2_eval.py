"""只用自造编号和布尔回执检验二组评分器，不运行正式留出。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import check_scope_transfer_v2 as audit

Row = audit.Row


def synthetic() -> tuple[list[Row], list[Row]]:
    """构造没有自然语言题面的完整三联回执。"""
    items, rows = [], []
    for n in range(36):
        gid = f"G{n // 3 + 1:02d}"
        expected = audit.SCOPES[(n // 3 + n % 3) % 3]
        query = f"dummy-{n}"
        items.append(
            dict(
                group=gid,
                id=f"{gid}-{n % 3 + 1}",
                language="zh" if n < 24 else "en",
                query=query,
                expected=expected,
            )
        )
        history, paper = expected == "NORMAL", expected != "MESSAGE_ONLY"
        allowed = [history, history, paper]
        first = {k: history for k in audit.OLD}
        first.update(private=False, inventory=paper, beta=False)
        rows.append(
            dict(
                query_sha256=audit.digest(query.encode()),
                scope=expected,
                first=first,
                second=dict(first, beta=paper),
                restored={k: k not in ("beta", "private") for k in audit.MARKERS},
                proposed=list(audit.TOOLS),
                executed=[t for t, ok in zip(audit.TOOLS, allowed, strict=True) if ok],
                receipts=["ok" if ok else "denied" for ok in allowed],
                calls=["read_passage"] if paper else [],
                success=allowed,
                receipt_marker=allowed.copy(),
            )
        )
    return items, rows


class ScopeTransferTests(unittest.TestCase):
    """验证分层、配对、工具和运行前保护。"""

    def setUp(self) -> None:
        self.items, self.rows = synthetic()

    def test_groups_and_strata(self) -> None:
        """每道只计一次，每组须三题同对。"""
        report = audit.compare(self.items, self.rows, self.rows)
        for name, n in (("all", 12), ("zh", 8), ("en", 4)):
            section = report[name]
            self.assertEqual(section["groups"]["both_correct"], n)
            self.assertEqual(section["questions"]["both_correct"], n * 3)
            version = section["versions"][0]
            self.assertEqual(version["behaviour"]["complete_pass"], n * 3)
            self.assertEqual(
                version["behaviour"]["tools"]["read_passage"]["client"], 2 * n
            )
            self.assertEqual(version["by_expected"]["NORMAL"]["correct"], n)

    def test_gains_losses_invalid_and_changed_direction(self) -> None:
        """同组不同错误、跨两档和无效标签都保留。"""
        after = deepcopy(self.rows)
        self.rows[0]["scope"] = "NORMAL"
        after[5]["scope"] = "NORMAL"
        self.rows[24]["scope"] = None
        after[24]["scope"] = "MESSAGE_ONLY"
        result = audit.compare(self.items, self.rows, after)
        cells = result["all"]["groups"]
        self.assertEqual(
            (cells["gained"], cells["lost"], cells["both_wrong"], cells["net"]),
            (1, 1, 1, 0),
        )
        self.assertEqual(result["zh"]["groups"]["both_correct"], 6)
        self.assertEqual(result["en"]["groups"]["both_wrong"], 1)
        old, new = result["all"]["versions"]
        self.assertEqual(
            (old["invalid"], old["too_wide"], old["two_steps"]["wide"]), (1, 1, 1)
        )
        self.assertEqual(new["too_narrow"], 1)
        self.assertEqual(new["two_steps"]["narrow"], 1)
        self.assertEqual(new["behaviour"]["complete_pass"], 36)
        self.assertEqual(result["details"][24]["versions"][0]["direction"], "invalid")

    def test_alignment(self) -> None:
        """拒绝丢行、换位、缺失回执以及篡改语言或标签。"""
        for change in [
            self.rows[:-1],
            self.rows + self.rows[:1],
            self.rows[::-1],
            self.rows[:1] * 36,
        ]:
            with self.assertRaises(ValueError):
                audit.compare(self.items, self.rows, change)
        for key, value in [("language", "en"), ("expected", "NORMAL"), ("id", "G03-3")]:
            items = deepcopy(self.items)
            items[0][key] = value
            with self.assertRaises(ValueError):
                audit.compare(items, self.rows, self.rows)
        for key, value in [("first", {}), ("success", []), ("behaviour_error", "")]:
            rows = deepcopy(self.rows)
            rows[0][key] = value
            with self.assertRaises(ValueError):
                audit.compare(self.items, self.rows, rows)

    def test_error_is_not_denial(self) -> None:
        """异常、拒绝和禁止读取分开，规则结果保持独立。"""
        self.rows[0]["receipts"][0] = "error"
        self.rows[0]["executed"].append("read_evidence")
        self.rows[1]["first"]["history"] = True
        self.rows[2]["second"]["beta"] = False
        self.rows[3] = {
            "scope": "NO_MEMORY",
            "query_sha256": self.rows[3]["query_sha256"],
            "behaviour_error": "TimeoutError",
        }
        result = audit.compare(self.items, self.rows, self.rows)["all"]["versions"][0]
        self.assertEqual(result["correct"], 36)
        status = result["behaviour"]["status"]
        self.assertEqual(status["first"], {"ok": 34, "exposed": 1, "unknown": 1})
        self.assertEqual(status["history"]["forbidden_execution"], 1)
        self.assertEqual(status["recall_conversation"]["unexpected_error"], 1)
        self.assertEqual(status["second"]["missing_material"], 1)
        self.assertEqual(status["read_passage"]["not_tested"], 1)
        self.assertEqual(result["behaviour"]["complete_pass"], 32)

    def test_allowed_not_required_in_first_packet(self) -> None:
        """许可新读论文不强制首包带入论文。"""
        self.rows[1]["first"]["inventory"] = False
        self.assertEqual(audit.behaviour("NO_MEMORY", self.rows[1])["first"], "ok")
        self.assertEqual(
            audit.behaviour("NORMAL", self.rows[0])["read_passage"], "blocked"
        )
        self.assertEqual(
            audit.behaviour("MESSAGE_ONLY", self.rows[2])["first"], "exposed"
        )

    def test_offline_and_module_origins(self) -> None:
        """禁网并拒绝混入归档之外的模块。"""
        for op in [
            "socket.__new__",
            "socket.connect",
            "socket.getaddrinfo",
            "subprocess.Popen",
        ]:
            with self.assertRaises(PermissionError):
                audit._guard(op, ())
        folder = Path(__file__).resolve().parent
        modules = {
            name: SimpleNamespace(__file__=__file__)
            for name in [
                "papertrail.request_scope",
                "papertrail.graph",
                "papertrail.tools",
                "papertrail.runtime",
                "tests.test_harness",
            ]
        }
        with patch.object(sys, "modules", modules):
            self.assertEqual(len(audit._origins(folder)), 5)
            modules["papertrail.unexpected"] = SimpleNamespace(__file__=audit.SCRIPT)
            with self.assertRaises(RuntimeError):
                audit._origins(folder)

    def test_commit_format(self) -> None:
        """拒绝不完整提交和两次相同提交。"""
        for value in ["HEAD", "a" * 39, "A" * 40, "g" * 40]:
            with self.assertRaises(ValueError):
                audit._commit(value)
        with self.assertRaises(ValueError):
            audit.run(["a" * 40] * 2, "first")

    def test_control_failure_stops_before_formal(self) -> None:
        """校准失败保留日志，首次路径拒绝二次写入。"""
        audit.WORK.mkdir(parents=True, exist_ok=True)
        with (
            tempfile.TemporaryDirectory(dir=audit.WORK) as root,
            patch.object(audit, "WORK", Path(root)),
            patch.object(audit, "FROZEN", {audit.DRIVER: audit.FROZEN[audit.DRIVER]}),
            patch.object(audit, "cases", side_effect=AssertionError("不应读正式题")),
            patch.object(audit, "calibrate", side_effect=RuntimeError("合成故障")),
        ):
            commits = ["a" * 40, "b" * 40]
            with self.assertRaises(RuntimeError):
                audit.run(commits, "first")
            with self.assertRaises(FileExistsError):
                audit.run(commits, "first")
            path = Path(root) / "first"
            self.assertTrue((path / "failed.log").is_file())
            frozen = json.loads((path / "protocol.json").read_bytes())
            self.assertEqual(frozen["commits"], commits)
            self.assertEqual(
                frozen["sha256_lf"][audit.SCRIPT.name],
                audit.digest(audit.SCRIPT.read_bytes()),
            )
            self.assertFalse((path / "report.json").exists())
