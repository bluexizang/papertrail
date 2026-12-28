"""独立临时项目验收组会时段、配对图、权限和本机导出恢复。"""

from __future__ import annotations

import argparse
import asyncio
import io
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from papertrail.config import Settings
from papertrail.project_commands import project_command
from papertrail.projects import ProjectStore
from papertrail.terminal import chat_loop

_DAY = "2026-12-16"
_MONDAY = "2026-12-13 16:00:00"
_LAST = "2026-12-20 15:59:59"
_NEXT = "2026-12-20 16:00:00"


class WeeklyTests(unittest.TestCase):
    """通过真实项目命令创建条目，仅在临时库调整事件时间。"""

    def setUp(self) -> None:
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name)
        self.store = ProjectStore(self.path / "projects.sqlite3")
        self.pid = self.store.create("本周研究", thread_id="a")["id"]
        self.store.bind("b", self.pid)

    def cmd(self, command: str, thread: str = "a") -> str:
        return project_command(self.store, thread, command.removeprefix("/project "))

    def stamp(self, key: str, time: str = _MONDAY, version: int = 1) -> None:
        with self.store._transaction(write=True) as db:
            db.execute(
                "UPDATE item_revisions SET created_at=? WHERE id=? AND version=?",
                (time, key, version),
            )

    def add(self, kind: str, text: str, time: str = _MONDAY) -> str:
        key = self.store.add(self.pid, kind, text, "a")["id"]
        self.stamp(key, time)
        return key

    def retire(self, key: str, time: str = _LAST) -> None:
        self.cmd(f"retire {key} 1 分组标错")
        with self.store._transaction(write=True) as db:
            db.execute(
                "UPDATE retired_notes SET created_at=? WHERE item_id=?", (time, key)
            )

    def weekly(self) -> str:
        return self.cmd("weekly " + _DAY)

    def test_exact_boundaries_and_adviser_scope(self) -> None:
        """周日 16:00 UTC 是北京时间的周一零点，取区间左端，舍右端。"""
        self.add("failure", "前一周失败", "2026-12-13 15:59:59")
        key = self.add("decision", "导师决策[验证集] 固定预算")
        self.add("decision", "导师建议多试试")
        self.add("decision", "导师决策[ ] 未注明范围")
        self.add("question", "模型是否依赖样本量？")
        self.add("progress", "下一步：补种子 7")
        self.add("failure", "显存不足", _LAST)
        self.add("decision", "未来决策", _NEXT)
        self.store.revise(self.pid, key, 1, "下一周更改", "b")
        self.stamp(key, _NEXT, 2)
        report = self.weekly()
        for text in (
            "2026-12-14 至 2026-12-20",
            "12-14 00:00:00",
            "12-20 23:59:59",
            "显存不足",
            "模型是否依赖样本量",
            "补种子 7",
            "第 5 页",
            "导师建议多试试",
        ):
            self.assertIn(text, report)
        for text in ("前一周失败", "下一周更改", "未来决策"):
            self.assertNotIn(text, report)
        decisions = report.split("## 导师决策\n")[1].split("## 项目决策")[0]
        self.assertIn("导师决策[验证集] 固定预算", decisions)
        self.assertNotIn("建议", decisions)
        self.assertNotIn("未注明范围", decisions)
        self.assertEqual(report, self.cmd("weekly 2026-12-20"))

    def test_withdrawals_and_week_end_dependencies(self) -> None:
        """两层依赖在周末回算；次周停用不倒填，改到本周时标为待复核。"""
        origin = self.add("experiment", "未复核结果")
        first = self.add("decision", "一级判断")
        second = self.add("failure", "二级判断")
        self.cmd(f"link {first} 1 支持 {origin} 1 依据")
        self.cmd(f"link {second} 1 限定 {first} 2 条件")
        self.stamp(first, _MONDAY, 2)
        self.stamp(second, _MONDAY, 2)
        preview = self.weekly()
        self.retire(origin, _NEXT)
        self.assertEqual(self.weekly(), preview)
        with self.store._transaction(write=True) as db:
            db.execute("UPDATE retired_notes SET created_at=?", (_LAST,))
        report = self.weekly()
        for secret in ("未复核结果", "一级判断", "二级判断"):
            self.assertNotIn(secret, report)
        self.assertIn(f"{origin} v1 已停用", report)
        self.assertIn("分组标错", report)
        for target in (first, second):
            self.assertIn(f"{target} v2", report)
        self.assertIn("依据待复核", report)
        with self.assertRaisesRegex(ValueError, "重新预览"):
            self.cmd(preview.splitlines()[-1])

    def test_only_retirement_from_prior_week(self) -> None:
        key = self.add("decision", "旧决定", "2026-10-16 00:00:00")
        self.retire(key)
        self.assertIn("停用 1", self.weekly())
        self.assertNotIn("旧决定", self.weekly())

    def register(self, rows: list[str]) -> list[str]:
        """不绕过实验快照校验，使用回执中的确认码逐行登记。"""
        log = self.path / "PRIVATE readings.csv"
        log.write_text(
            "method,dataset,split,epochs,metric,dataset_version,seed,value\n"
            + "\n".join(rows),
            encoding="utf8",
        )
        keys = []
        for i in range(2, len(rows) + 2):
            preview = self.cmd(f'record-run "{log}" {i}')
            ack = self.cmd(preview.splitlines()[-1])
            key = re.findall(r"show-run ([0-9a-f]{12})", ack)[0]
            self.stamp(key)
            keys.append(key)
        log.rename(self.path / "offline.csv")
        return keys

    def test_recomputable_signed_plot_and_negative_controls(self) -> None:
        """有正有负、跨版本、跨周和重复干扰，重开时无须原始文件。"""
        keys = self.register(
            [
                "A,D,val,10,F1,v1,1,70",
                "B,D,val,10,F1,v1,1,74",
                "A,D,val,10,F1,v1,2,73",
                "B,D,val,10,F1,v1,2,71",
                "A,D,val,10,F1,v1,3,70",
                "B,D,val,10,F1,v2,3,95",
                "A,D,val,10,F1,v1,4,70",
                "B,D,val,10,F1,v1,4,80",
                "B,D,val,10,F1,v1,4,85",
                "B,D,val,10,F1,v1,3,99",
            ]
        )
        self.stamp(keys[-1], _NEXT)
        report = self.weekly()
        self.assertIn("配对 2 · 平均差 1", report)
        self.assertIn("D 版本 v2 · 划分 val · 种子 3 · 10 轮", report)
        self.assertIn("配置摘要 未知", report)
        self.assertIn("登记字段 SHA256", report)
        self.assertIn("│████████████ +4", report)
        self.assertIn("██████│", report)
        self.assertIn(f"{keys[0]}=70 → {keys[1]}=74", report)
        self.assertIn("种子 4 缺项或重复", report)
        self.assertIn("种子 3 缺项或重复", report)
        self.assertNotIn(keys[-1], report)
        self.assertNotIn("PRIVATE", report)
        self.retire(keys[0])
        self.assertIn("配对 1 · 平均差 -2", self.weekly())
        self.store.revise(self.pid, keys[2], 1, "人工更正", "a")
        self.stamp(keys[2], _LAST, 2)
        self.assertIn("没有满足条件的可比配对", self.weekly())
        with self.store._transaction(write=True) as db:
            db.execute(
                "UPDATE experiment_snapshots SET source_json='{}' WHERE item_id=?",
                (keys[3],),
            )
        with self.assertRaisesRegex(ValueError, "损坏"):
            self.weekly()

    def test_source_privacy_and_project_binding(self) -> None:
        """摘录不随周报导出，没有论文授权参数时也不访问文献库。"""
        key = self.add("finding", "保密原文")
        with self.store._transaction(write=True) as db:
            db.execute(
                """INSERT INTO item_snapshots VALUES
                       (?,?,'a','scope','turn','tool','finding',1,'{"secret":"123"}')""",
                (key, self.pid),
            )
        self.store.create("其他", thread_id="other")
        report = self.weekly()
        self.assertNotIn("保密原文", report)
        self.assertNotIn("secret", report)
        self.assertIn("仅列来源活动", report)
        self.assertFalse((self.path / "library.sqlite3").exists())
        for thread in ("unbound", "other", "b"):
            with self.assertRaises(ValueError):
                self.cmd(report.splitlines()[-1], thread)
        for day in ("2026-02-29", "9999-12-31", "2026-10-01", "other"):
            with self.assertRaises(ValueError):
                self.cmd("weekly " + day)
        self.assertFalse((self.path / "exports").exists())

    def test_confirmation_recovery_and_retry(self) -> None:
        """预览不写盘，失败后重试，保护人工编辑，旧确认码必须失效。"""
        self.add("failure", "![点击](https://invalid.invalid)")
        preview = self.weekly()
        self.assertIn("\n    ![点击]", preview)
        confirm = preview.splitlines()[-1]
        folder = self.path / "exports"
        self.assertFalse(folder.exists())
        folder.write_bytes(b"occupied")
        with self.assertRaisesRegex(ValueError, "保存失败"):
            self.cmd(confirm)
        folder.rename(self.path / "obstacle")
        self.store = ProjectStore(self.store.path)
        self.assertIn("已保存", self.cmd(confirm))
        self.assertIn("已存在", self.cmd(confirm))
        (path,) = folder.iterdir()
        content = path.read_text(encoding="utf-8")
        self.assertTrue(preview.startswith(content))
        self.assertNotIn("weekly-save", content)
        path.write_text("人工编辑", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "未覆盖"):
            self.cmd(confirm)
        self.assertEqual(path.read_text(encoding="utf8"), "人工编辑")
        self.add("progress", "更新")
        with self.assertRaisesRegex(ValueError, "重新预览"):
            self.cmd(confirm)

    def test_real_terminal_auto_week(self) -> None:
        """不传日期时取当前北京时间周，沿实际终端预览命令确认。"""
        self.cmd("add progress 工作完成")
        output = io.StringIO()
        args = argparse.Namespace(
            thread="a", online=False, online_only=False, folder=None
        )
        replies = iter(["/project weekly", "confirm", "/exit"])

        def keyboard(_: str) -> str:
            reply = next(replies)
            if reply != "confirm":
                return reply
            return re.findall(r"(?m)^/project weekly-save .+$", output.getvalue())[0]

        with (
            patch("builtins.input", side_effect=keyboard),
            patch("papertrail.runtime.run_question") as model,
            redirect_stdout(output),
        ):
            asyncio.run(chat_loop(Settings(data_dir=self.path), args))
        model.assert_not_called()
        (path,) = (self.path / "exports").iterdir()
        self.assertIn("工作完成", path.read_text(encoding="utf8"))
