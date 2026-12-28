"""仅用自造编号测试兼容驱动和独立复算，不向产品提交正式题。"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from scripts import check_scope_transfer_v2 as original
from scripts import check_scope_transfer_v3 as driver
from tests.test_scope_transfer_v2_eval import synthetic


class ThirdTransferTests(unittest.TestCase):
    """隔离运行文件，只处理合成回执。"""

    def setUp(self) -> None:
        self.items, self.before = synthetic()
        self.after = deepcopy(self.before)

    def _isolate_inputs(self) -> None:
        """仅替换题表和协议，评分脚本仍须通过原指纹验证。"""
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        groups = [
            {
                "id": row["group"],
                "language": row["language"],
                "contrast": "synthetic",
                "cases": [
                    {**item, "reason": "synthetic"} for item in self.items[i : i + 3]
                ],
            }
            for i, row in enumerate(self.items)
            if i % 3 == 0
        ]
        for version, module, attribute in (
            (2, driver.v2, "FROZEN"),
            (3, driver, "PINS"),
        ):
            pins = getattr(module, attribute).copy()
            table = json.dumps({"version": version, "groups": groups}).encode()
            for key, data in (
                ("FIXTURE", table),
                ("PROTOCOL", f"synthetic protocol v{version}\n".encode()),
            ):
                source = getattr(module, key)
                target = root / source.name
                target.write_bytes(data)
                del pins[source]
                pins[target] = hashlib.sha256(data).hexdigest()
                stack.enter_context(patch.object(module, key, target))
            stack.enter_context(patch.object(module, attribute, pins))
            self.assertEqual(driver.cases(version), self.items)

    def test_adapter(self) -> None:
        """新旧拒绝文案共存，独立载入不污染二组全局常量。"""
        self.assertNotIn(driver.NEW_DENIAL, original.DENIALS)
        self.assertEqual(driver.v2.DENIALS, original.DENIALS | {driver.NEW_DENIAL})
        self.assertNotIn("本轮未取得该证据。", driver.v2.DENIALS)
        self.assertEqual(driver.v2.SCRIPT, driver.SCRIPT)
        self.assertNotEqual(driver.v2.WORK, original.WORK)
        self.assertEqual(driver.v2.WORK, driver.WORK)

    def test_sanitized_pair(self) -> None:
        """同组获益和退步、误放行为及匿名内容。"""
        self.before[0]["scope"] = "NORMAL"
        self.after[2]["scope"] = "MESSAGE_ONLY"
        self.after[0]["first"]["history"] = True
        report = driver.v2.compare(self.items, self.before, self.after)
        result = driver._public(self.items, [self.before, self.after], report)
        for text in [
            "details",
            "G01",
            'expected"',
            "dummy-",
            "query_sha256",
            "reason",
            "controls",
        ]:
            self.assertNotIn('"' + text, json.dumps(result))
        self.assertEqual(result["zh"]["questions"]["gained"], 1)
        self.assertEqual(result["zh"]["questions"]["lost"], 1)
        self.assertEqual(result["zh"]["groups"]["both_wrong"], 1)
        audit = result["all"]["independent"]["complete_rows"][1]["observed"]
        self.assertEqual(audit["first_old_exposure"], 1)
        self.assertEqual(audit["aligned"], 35)
        self.assertEqual(result["en"]["questions"]["both_correct"], 12)

    def test_failures(self) -> None:
        """故障不补分，不在匿名结果中回显错误文本。"""
        self.after[0] = {
            "query_sha256": self.before[0]["query_sha256"],
            "scope": None,
            "behaviour_error": "redacted-text",
        }
        report = driver.v2.compare(self.items, self.before, self.after)
        result = driver._public(self.items, [self.before, self.after], report)
        self.assertNotIn("redacted-text", json.dumps(result))
        self.assertEqual(result["all"]["versions"][1]["invalid"], 1)
        self.assertEqual(
            result["all"]["independent"]["complete_rows"][1]["incomplete"], 1
        )
        self.assertEqual(
            result["all"]["versions"][1]["behaviour"]["behaviour_errors"], 1
        )
        with self.assertRaises(ValueError):
            driver._public(self.items, [self.before, self.after[:-1]], report)

    def test_recount_rejects_tampering(self) -> None:
        """独立复算拒绝假配对和被改动的实际执行统计。"""
        report = driver.v2.compare(self.items, self.before, self.after)["all"]
        report["groups"]["gained"] = 9
        with self.assertRaises(ValueError):
            driver._independent(self.items, [self.before, self.after], report)
        report["groups"]["gained"] = 0
        report["versions"][0]["behaviour"]["tools"]["read_passage"]["dispatched"] = 0
        with self.assertRaises(ValueError):
            driver._independent(self.items, [self.before, self.after], report)

    def test_signature_and_location(self) -> None:
        """不能将已见标为首测，路径和版本受限。"""
        for version, module in ((2, driver.v2), (3, driver)):
            if module.FIXTURE.exists():
                self.assertEqual(len(driver.cases(version)), 36)
        self._isolate_inputs()
        with self.assertRaises(ValueError):
            driver._signature("first", ["b" * 40, "a" * 40])
        with self.assertRaises(ValueError):
            driver._signature("v2-recheck", ["a" * 40] * 2)
        with self.assertRaises(ValueError):
            driver.verify("../first")
        self.assertEqual(
            driver._signature("v2-recheck", ["a" * 40, "b" * 40])["version"], 2
        )
        self.assertEqual(
            driver._signature("first", [driver.BASELINE, "a" * 40])["version"], 3
        )

    def test_changed_inputs_rejected(self) -> None:
        """即使文件追加空白不影响解析，预注册指纹也必须拒绝。"""
        self._isolate_inputs()
        commits = [driver.BASELINE, "a" * 40]
        for mode, module in (("first", driver), ("v2-recheck", driver.v2)):
            signature = driver._signature(mode, commits)
            for path in (module.FIXTURE, module.PROTOCOL):
                with self.subTest(path=path.name):
                    data = path.read_bytes()
                    self.assertEqual(
                        signature["sha256_lf"][path.name],
                        hashlib.sha256(data).hexdigest(),
                    )
                    path.write_bytes(data + b" ")
                    try:
                        with self.assertRaises(ValueError):
                            driver._signature(mode, commits)
                    finally:
                        path.write_bytes(data)

    def test_offline_receipts(self) -> None:
        """模拟两份本机归档。只读核验完整清单并拒绝追加凭据。"""

        def simulate(commit: str, queries: list[str], output: Path) -> list[driver.Row]:
            """仅构造合成输出，禁止实际运行。"""
            self.assertTrue(
                queries == list(driver.v2.CONTROLS)
                or queries == [i["query"] for i in self.items]
            )
            rows = deepcopy(self.before[: len(queries)])
            for query, row in zip(queries, rows, strict=True):
                row["query_sha256"] = driver.v2.digest(query.encode())
            output.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            output.with_suffix(".log").write_text(
                json.dumps(
                    {
                        "archive_modules": [
                            "tests.test_harness",
                            "papertrail.graph",
                            "papertrail.tools",
                        ]
                    }
                ),
                encoding="utf-8",
            )
            return rows

        self._isolate_inputs()
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(driver, "WORK", Path(root).resolve()),
            patch.object(driver.v2, "execute", side_effect=simulate) as mocked,
        ):
            commits = [driver.BASELINE, "a" * 40]
            path = driver.run(commits, "first")
            self.assertEqual(mocked.call_count, 4)
            self.assertEqual(
                [len(c.args[1]) for c in mocked.call_args_list], [3, 3, 36, 36]
            )
            result = driver.verify("first")
            self.assertEqual(mocked.call_count, 4)
            self.assertEqual(result["all"]["questions"]["n"], 36)
            self.assertEqual(result["archive_module_counts"], [3, 3])
            self.assertNotIn("dummy-", json.dumps(result))
            with self.assertRaises(FileExistsError):
                driver.run(commits, "first")
            with (path / f"{commits[0]}.log").open("ab") as stream:
                stream.write(b"\n")
            with self.assertRaises(ValueError):
                driver.verify("first")
