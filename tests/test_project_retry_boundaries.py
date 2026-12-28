"""核对失败条件的来源、局部结论、终端预览与模型实际收到的版本。"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage

from papertrail.project_commands import project_command
from papertrail.project_memory import local_retry_hint, note_prompt
from papertrail.project_retry import compare_conditions, retry_hint
from tests import test_project_memory as memory
from tests.test_harness import ScriptedModel

PREVIOUS = "失败原因：显存不足；当时显存=8GB；重试门槛：显存至少12GB；时限不超过1小时"
CURRENT = "显存=12GB；时限=60分钟"
COMPLETE = "所列门槛均已达到"


def _hint(previous: str, query: str, constraint: str = "") -> str:
    """组装已展示的合成条目，不加载本机项目库。"""
    rows = [dict(kind="failure", id="aa", version=1, text=previous)]
    if constraint:
        rows.append(dict(kind="constraint", id="bb", version=2, text=constraint))
    return retry_hint(rows, query)


class RetryBoundaryTests(unittest.TestCase):
    """比较器只报告声明，不推测资源是否有利或失败能否消除。"""

    def test_placeholder_versions_cannot_pass(self) -> None:
        """两侧占位符相同也不构成版本证据，其他门槛通过仍需暂缓。"""
        for token in (
            "未指定",
            "无",
            "NA",
            "uNsPeCiFiEd",
            "未知",
            "不详",
            "unknown",
            "None",
            "N/A",
            "Null",
            "-",
            "?",
        ):
            with self.subTest(token=token):
                previous = f"重试门槛：显存至少12GB；数据版本={token}"
                query = f"显存=12GB；数据版本={token}"
                hint = _hint(previous, query)
                self.assertIn("部分条件未解析", hint)
                self.assertIn("暂缓判断", hint)
                self.assertNotIn(COMPLETE, hint)

    def test_incomplete_observation_cannot_establish_change(self) -> None:
        """历史或本次版本不详时，不能推断变化或相同。"""
        for old, new in (("未指定", "r3"), ("r3", "NA"), ("无", "无")):
            with self.subTest(old=old, new=new):
                previous = f"历史实测：数据版本={old}；重试门槛：显存≥12GB"
                query = f"数据版本={new}；显存=12GB"
                rows = compare_conditions(previous, query)
                statuses = {row["status"] for row in rows}
                self.assertFalse(statuses & {"有变化", "未变"})
                self.assertIn("暂缓判断", _hint(previous, query))

    def test_version_equality_conflicts_and_custom_labels(self) -> None:
        """已知版本区分大小写，重复声明按有效值去重，自定义条件独立。"""
        old = "重试门槛：数据版本=r3"
        new = "数据版本=r3"
        self.assertIn(COMPLETE, _hint(old, new, old))
        self.assertIn(COMPLETE, _hint(old, new + "；数据版本=r3"))
        self.assertIn("未达到所列门槛", _hint(old, "数据版本=R3"))
        self.assertIn("多项声明", _hint(old, new + "；数据版本=r4"))
        self.assertIn("核对适用的来源与版本", _hint(old, new, "重试门槛：数据版本=r4"))
        self.assertIn("暂缓判断", _hint(old, new + "；数据版本=NA"))
        self.assertIn("暂缓判断", _hint(old + "；数据版本=无", new))
        custom = "条件.区域=NA；条件.数据版本=NA；数据版本=NA-1"
        self.assertIn(COMPLETE, _hint("重试门槛：" + custom, custom))

    def test_observation_and_limits(self) -> None:
        """相同字段的历史值与要求彼此独立，顺序不影响判定。"""
        for previous in (
            PREVIOUS,
            "重试门槛：显存至少12GB；时限不超过1小时；当时显存=8GB",
            "历史实测：显存=8000MB；显存=8GB；显存≥12000MB；时限≤3600秒",
        ):
            with self.subTest(previous=previous):
                rows = compare_conditions(previous, CURRENT)
                self.assertEqual(
                    {row["field"]: row["status"] for row in rows},
                    {
                        "显存（历史实测）": "有变化",
                        "显存": "达到所列门槛",
                        "时限": "达到所列门槛",
                    },
                )
                self.assertIn(COMPLETE, _hint(previous, CURRENT))
        hint = _hint(PREVIOUS, CURRENT)
        for term in ("8GB → 12GB", "≥12GB → 12GB", "≤1小时 → 60分钟", "显存不足"):
            self.assertIn(term, hint)

    def test_partially_passed_is_not_ready(self) -> None:
        """一个门槛通过不能抵销另一个失败、缺失或无法核对的要求。"""
        for query, reason in (
            ("显存=9GB；时限=50分钟", "未达到所列门槛"),
            ("显存=16GB；时限=3601秒", "未达到所列门槛"),
            ("时限=50分钟", "缺少本次值"),
            ("显存=12GiB；时限=1h", "无法直接比较"),
            ("显存=12Gb；时限=1h", "缺少本次值"),
            ("显存=12GB；时限=1ms", "缺少本次值"),
            ("显存=12；时限=1h", "缺少本次值"),
            ("显存≥16GB；时限=1h", "无法直接比较"),
            ("显存=12GB；显存=4GB；时限=1h", "多项声明"),
            ("原来显存=12GB；时限=1h", "缺少本次值"),
            ("如果设备可用；显存=12GB；时限=1h", "缺少本次值"),
            ("重试门槛：显存=12GB；时限=1h", "缺少本次值"),
            ("显存不是12GB；时限=1h", "缺少本次值"),
            (CURRENT + "；显存未知", "部分条件未解析"),
        ):
            with self.subTest(query=query):
                hint = _hint(PREVIOUS, query)
                self.assertIn(reason, hint)
                self.assertIn("暂缓", hint)
                self.assertNotIn(COMPLETE, hint)
                self.assertNotIn("小规模复试", hint)

    def test_unparsed_and_conflicting_notes(self) -> None:
        """不默默丢弃不支持的限制。同名门槛不能跨来源挑一条。"""
        for previous in (
            PREVIOUS + "；磁盘≥100GB",
            PREVIOUS + "；另需审批",
            PREVIOUS + "；样本数=1,000",
            PREVIOUS + "；批大小=2.5",
            PREVIOUS + "；显存>10GB",
            PREVIOUS + "；模型版本=待定",
        ):
            with self.subTest(previous=previous):
                hint = _hint(previous, CURRENT)
                self.assertIn("部分条件未解析", hint)
                self.assertNotIn(COMPLETE, hint)
        for extra in ("显存至少10GB", "当时显存=6GB", "显存≥14GB"):
            with self.subTest(extra=extra):
                hint = _hint(PREVIOUS, CURRENT, extra)
                self.assertIn("bb v2", hint)
                self.assertIn("核对适用的来源与版本", hint)
                self.assertNotIn(COMPLETE, hint)
        self.assertIn(COMPLETE, _hint(PREVIOUS, CURRENT, "显存≥12000MB"))
        self.assertIn(COMPLETE, _hint("显存=8GB", CURRENT, "显存≥12GB；时限≤1h"))

    def test_changes_without_evidence(self) -> None:
        """无门槛时，资源下降、文本变化、条件不变均不推出适合重试。"""
        for old, new in (
            ("显存=8GB", "显存=4GB"),
            ("时限=1h", "时限=30分钟"),
            ("设备=A100", "设备=T4"),
            ("数据版本=v1", "数据版本=v2"),
            ("批大小=8", "批大小=4"),
            ("训练轮数=30", "训练轮数=30"),
        ):
            with self.subTest(old=old, new=new):
                hint = _hint(old, new)
                self.assertNotIn(COMPLETE, hint)
                self.assertNotIn("小规模复试", hint)
        self.assertIn("无法判断是否改善", _hint("显存=8GB", "显存=4GB"))
        self.assertIn("未变", _hint("显存=8GB", "显存=8000MB"))

    def test_exact_limit_and_display_cap(self) -> None:
        """明确标注的等式要求只接受等值，未全部展示时不作总判断。"""
        old = "当时批大小=2；重试门槛：批大小=4；数据版本=v3"
        self.assertIn(COMPLETE, _hint(old, "批大小=4；数据版本=v3"))
        self.assertIn("未达到所列门槛", _hint(old, "批大小=5；数据版本=v3"))
        self.assertIn("未达到所列门槛", _hint(old, "批大小=4；数据版本=v4"))
        fields = "；".join(f"条件.策略{i}=固定" for i in range(9))
        hint = _hint("重试门槛：" + fields, fields)
        self.assertIn("仍有未展示条件", hint)
        self.assertNotIn(COMPLETE, hint)

    def test_section_boundaries_and_additional_conditions(self) -> None:
        """旧值及门槛标题下的多个字段均不能充当本次实测。"""
        old = "重试门槛：时限≤1h"
        for prefix in ("旧条件：", "历史实测：", "当时", "上次"):
            with self.subTest(prefix=prefix):
                query = prefix + "显存=12GB；时限=50分钟"
                self.assertIn("缺少本次值", _hint(old, query))
                self.assertIn(COMPLETE, _hint(old, query + "；本次时限=55分钟"))
        self.assertNotIn(COMPLETE, _hint("重试门槛：显存12GB", "显存=12GB"))
        self.assertNotIn(COMPLETE, _hint("当时显存至少8GB", "显存=16GB"))
        self.assertNotIn("缺少旧值", _hint("显存=8GB", CURRENT, "时限≤1h"))
        self.assertIn("缺少旧值", _hint(PREVIOUS, CURRENT + "；批大小=4"))


class RetryPreviewTests(unittest.IsolatedAsyncioTestCase):
    """真实终端和执行图共享临时存储，只替换生成模型。"""

    async def test_unknown_version_preserves_confirmed_text(self) -> None:
        """未知版本只影响本机核对，确认后仍按原文发送手记和问题。"""
        case = memory.ProjectMemoryTests()
        with patch.object(case, "addCleanup", self.addCleanup):
            case.setUp()
        initial = "波段插值失败。重试门槛：显存至少12GB；数据版本=未指定"
        query = "想重试波段插值。显存=12GB；数据版本=未指定"
        key = case.store.add(case.pid, "failure", initial, "old")["id"]
        command = f"/project ask {key} {query}"
        expected = note_prompt(case.store, "new", query, key=key)
        model = ScriptedModel(AIMessage(content="收到"))
        with patch("socket.socket.connect", side_effect=AssertionError("禁止外联")):
            async with case._offline(model):
                preview = await case._chat([command])
                self.assertFalse(model.requests)
                await case._chat([command, "/project send"])
        self.assertEqual(len(model.requests), 1)
        request = model.requests[0]
        self.assertIn(
            expected, [m.content for m in request if isinstance(m, HumanMessage)]
        )
        for text in (initial, query):
            self.assertIn(text, expected)
        for token in ("重试核对", "暂缓判断", COMPLETE):
            self.assertNotIn(token, str(request))
        for output in (preview, local_retry_hint(expected)):
            self.assertIn("暂缓判断", output)
            self.assertNotIn(COMPLETE, output)

    async def test_correction_retirement_and_confirmed_payload(self) -> None:
        """检查提示、确认前后载荷、历史失效和恢复版本。"""
        case = memory.ProjectMemoryTests()
        with patch.object(case, "addCleanup", self.addCleanup):
            case.setUp()
        initial = "波段插值失败。" + PREVIOUS
        fixed = initial.replace("12GB", "18GB").replace("显存不足", "PT_RETRY_FIXED")
        key = case.store.add(case.pid, "failure", initial, "old")["id"]
        query = "想重试波段插值。" + CURRENT
        command = f"/project ask {key} {query}"
        model = ScriptedModel(AIMessage(content="PT_FIRST"), AIMessage(content="收到"))

        def preview() -> str:
            """从当前有效版本重新获取本地提示。"""
            return local_retry_hint(note_prompt(case.store, "new", query, key=key))

        with patch("socket.socket.connect", side_effect=AssertionError("禁止外联")):
            async with case._offline(model):
                self.assertIn(COMPLETE, preview())
                self.assertIn(COMPLETE, await case._chat([command]))
                self.assertFalse(model.requests)
                await case._chat([command, "/project send"])
                self.assertEqual(len(model.requests), 1)
                self.assertIn(initial, str(model.requests[0]))
                case.store.revise(case.pid, key, 1, fixed, "old")
                self.assertIn(f"{key} v2", preview())
                self.assertIn("未达到所列门槛", preview())
                await case._chat([command, "/project send"])
                self.assertEqual(len(model.requests), 2)
                self.assertIn(fixed, str(model.requests[1]))
                for token in (initial, "PT_FIRST", "显存不足"):
                    self.assertNotIn(token, str(model.requests[1]))
                for request in model.requests:
                    self.assertIn(query, str(request))
                    for token in ("重试核对", "历史实测", "达到所列门槛", COMPLETE):
                        self.assertNotIn(token, str(request))
                project_command(case.store, "old", f"retire {key} 2 已作废")
                with self.assertRaises(ValueError):
                    preview()
                self.assertNotIn("重试核对", await case._chat([command]))
                self.assertEqual(len(model.requests), 2)
                case.store.revise(case.pid, key, 2, initial, "old")
                self.assertIn(f"{key} v3", preview())
                self.assertIn(COMPLETE, preview())
