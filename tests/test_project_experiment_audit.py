"""使用临时项目和合成日志验证实验登记、版本停用和重开核查。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from papertrail.experiment_log import read_log
from papertrail.project_claims import claim_command
from papertrail.project_experiment_audit import experiment_audit_command
from papertrail.projects import ProjectStore

_HEADER = "method,dataset,split,seed,epochs,metric,value,dataset_version,secret"
_A = "A,B,test,7,10,F1,0.002,v1,PRIVATE"
_B = "B,B,test,8,20,F1,0.45,v1,PRIVATE"
_C = "C,B,test,9,30,F1,0.63,v1,PRIVATE"


class ExperimentAuditTests(unittest.TestCase):
    """校验冻结信息、确认码、项目隔离及依赖传播。"""

    def setUp(self) -> None:
        """输入、项目和每次测试的修订均在临时目录内。"""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = ProjectStore(self.root / "projects.sqlite3")
        self.project = self.store.create("试验", thread_id="a")["id"]
        self.store.bind("b", self.project)
        self.log = self.root / "PRIVATE runs.csv"
        self.write(_A, _B)

    def write(self, *rows: str) -> None:
        """重写临时 CSV，模拟追加、重排或改写。"""
        self.log.write_bytes("\n".join((_HEADER, *rows)).encode("utf-8-sig"))

    def cmd(self, command: str, thread: str = "a") -> str:
        """运行终端命令或返回的完整确认行。"""
        action, _, rest = command.removeprefix("/project ").partition(" ")
        return experiment_audit_command(self.store, thread, action, rest)

    def register(self, line: int = 2, extra: str = "") -> str:
        """按预览保存，返回新条目编号。"""
        preview = self.cmd(f'record-run "{self.log}" {line}{extra}')
        self.assertNotIn("PRIVATE", "\n".join(preview.splitlines()[:-1]))
        result = self.cmd(preview.splitlines()[-1])
        return re.findall("show-run ([a-f0-9]{12})", result)[0]

    def audit(self) -> str:
        """核查当前临时日志。"""
        return self.cmd(f'audit-run "{self.log}"')

    def test_reopen_and_invalidate_only_changed_row(self) -> None:
        """编辑手记不覆盖冻结事实，失效影响下游而不误伤另一行。"""
        first, second = self.register(), self.register(3)
        self.store.revise(self.project, first, 1, "更正解释", "a")
        decision = self.store.add(self.project, "decision", "改算法", "a")["id"]
        claim_command(self.store, "a", "link", f"{decision} 1 支持 {first} 2 测量")
        self.write(_A.replace("v1", "v2"), _B, _C)
        self.store = ProjectStore(self.store.path)
        preview = self.audit()
        self.assertIn("拟停用 1 条", preview)
        self.assertIn("dataset_version", preview)
        self.assertIn(decision, preview)
        confirm = preview.splitlines()[-1]
        self.assertIn("未停用", self.cmd(f"show-run {first}"))
        with self.assertRaises(ValueError):
            self.cmd(confirm, "b")
        self.assertIn("已停用 1 条", self.cmd(confirm))
        self.assertIn(decision, claim_command(self.store, "a", "pending", ""))
        self.assertIn("未停用", self.cmd(f"show-run {second}"))
        history = self.cmd(f"show-run {first}", "b")
        self.assertIn("版本 v1", history)
        self.assertIn("当前手记 v2 已停用", history)
        with self.assertRaises(ValueError):
            self.store.revise(self.project, first, 2, "试图重新激活", "b")
        with self.assertRaises(ValueError):
            self.cmd(confirm)

    def test_missing_corrupt_or_removed_rows_never_retire(self) -> None:
        """缺失、格式异常及不完整行均不能当成测量被撤回。"""
        key = self.register(3)
        self.write(_A)
        self.assertIn("行缺失", self.audit())
        for content in (b"", b"\xff", b"invalid log", b"{}\n"):
            self.log.write_bytes(content)
            with self.assertRaises(ValueError):
                self.audit()
        self.log.rename(self.root / "moved.csv")
        with self.assertRaises(ValueError):
            self.audit()
        self.assertIn("未停用", self.cmd(f"show-run {key}"))

    def test_reorder_and_line_reuse(self) -> None:
        """格式变化、追加和重排不停用，原行重用时允许登记不同记录。"""
        first = self.register()
        self.write(_A.replace("0.002", "2e-3"), _B, _C)
        self.assertIn("已登记相同", self.cmd(f'record-run "{self.log}" 2'))
        self.assertIn("拟停用 0 条", self.audit())
        self.write(_C, _B, _A)
        self.assertIn("疑似移位", self.audit())
        second = self.register()
        self.assertNotEqual(first, second)
        self.write(_C, _B)
        self.cmd(self.audit().splitlines()[-1])
        self.assertIn("已停用", self.cmd(f"show-run {first}"))
        self.assertIn("未停用", self.cmd(f"show-run {second}"))

    def test_confirm_binds_log_revisions_and_downstream(self) -> None:
        """确认前替换文件、修订或新增依赖均须重看。"""
        confirm = self.cmd(f'record-run "{self.log}" 2').splitlines()[-1]
        self.write(_A, _C)
        with self.assertRaises(ValueError):
            self.cmd(confirm)
        first = self.register()
        self.write(_B, _C)
        confirm = self.audit().splitlines()[-1]
        self.store.revise(self.project, first, 1, "人工更正", "b")
        with self.assertRaises(ValueError):
            self.cmd(confirm)
        confirm = self.audit().splitlines()[-1]
        decision = self.store.add(self.project, "decision", "算法", "a")["id"]
        claim_command(self.store, "a", "link", f"{decision} 1 支持 {first} 2 测量")
        with self.assertRaises(ValueError):
            self.cmd(confirm)
        self.assertIn("未停用", self.cmd(f"show-run {first}"))

    def test_jsonl_metadata_and_privacy(self) -> None:
        """只冻结白名单，不写入原始路径、额外字段、其他记录或浮点误差。"""
        self.log = self.root / "PRIVATE runs.jsonl"
        record = dict(
            method="A",
            dataset="B",
            split="test",
            seed=-2,
            epochs=10,
            metric="F1",
            value=1,
            commit="a" * 40,
            config_hash="b" * 64,
            other="PRIVATE",
        )
        number = "1.2345678901234567890123456789"
        raw = json.dumps(record).replace('"value": 1', f'"value": {number}').encode()
        self.log.write_bytes(raw)
        key = self.register(1, " rev-2")
        summary = self.cmd(f"show-run {key}")
        for label in (
            "rev-2",
            "人工补录",
            number,
            "a" * 40,
            "b" * 64,
            hashlib.sha256(raw).hexdigest(),
        ):
            self.assertIn(label, summary)
        with self.store._transaction() as db:
            self.assertNotIn("PRIVATE", "\n".join(db.iterdump()))
        self.log.write_text(json.dumps({**record, "dataset_version": {}}))
        self.assertEqual(read_log(self.log)[0][0].dataset_version, "")
        with self.assertRaises(ValueError):
            self.audit()
        self.log.write_text(json.dumps({**record, "dataset_version": 2}))
        self.assertIn("版本 2", self.cmd(f'record-run "{self.log}" 1'))
        with self.assertRaises(ValueError):
            self.cmd(f'record-run "{self.log}" 1 override')

    def test_current_project_only_and_no_unregistered_audit_read(self) -> None:
        """未登记日志与其他项目均在打开文件前拒绝。"""
        first = self.register()
        self.store.create("另一项目", thread_id="c")
        with patch("papertrail.project_experiment_audit._read") as read:
            for command, thread in (
                (f'audit-run "{self.log}"', "c"),
                (f"show-run {first}", "c"),
                ('audit-run "unknown.csv"', "a"),
                (f'record-run "{self.log}" 2', "unbound"),
                (r'record-run "\\server\share\runs.csv" 2', "a"),
                ("record-run ../outside.csv 2", "a"),
            ):
                with self.assertRaises(ValueError):
                    self.cmd(command, thread)
            read.assert_not_called()

    def test_link_mode_before_open(self) -> None:
        """注入符号链接文件属性，必须在实际打开前拒绝。"""
        original = Path.lstat

        def linked(path: Path) -> os.stat_result:
            """仅模拟日志文件已替换为链接。"""
            info = original(path)
            if path == self.log:
                return os.stat_result((stat.S_IFLNK,) + info[1:])
            return info

        with patch.object(Path, "lstat", linked), patch.object(Path, "open") as opened:
            with self.assertRaisesRegex(ValueError, "禁止链接"):
                self.cmd(f'record-run "{self.log}" 2')
            opened.assert_not_called()

    def test_linked_parent(self) -> None:
        """实际构造目录联接或符号链接，阻止通过祖先路径越界。"""
        folder = self.root / "alias"
        target = self.root / "actual"
        target.mkdir()
        (target / self.log.name).write_bytes(self.log.read_bytes())
        if os.name == "nt":
            import _winapi

            _winapi.CreateJunction(str(target), str(folder))
        else:
            folder.symlink_to(target, target_is_directory=True)
        path = folder / self.log.name
        self.assertTrue(path.is_file())
        with self.assertRaisesRegex(ValueError, "禁止链接"):
            self.cmd(f'record-run "{path}" 2')

    def test_corrupt_snapshot_blocks_writes(self) -> None:
        """异常快照不可被当成测量变化。"""
        self.register()
        with self.store._transaction(write=True) as db:
            db.execute("UPDATE experiment_snapshots SET source_json='{}'")
        with self.assertRaisesRegex(ValueError, "损坏"):
            self.audit()
