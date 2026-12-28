"""通过终端实际展示的编号核对本机选记、二次确认和发送边界。"""

from __future__ import annotations

import argparse
import io
import json
import re
import unittest
from collections.abc import Callable
from contextlib import redirect_stdout
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage

from papertrail.project_commands import project_command
from papertrail.sessions import SessionStore
from papertrail.terminal import chat_loop
from tests import test_project_memory as memory
from tests.test_harness import ScriptedModel

_QUERY = "我们之前为什么放弃类别对齐？  请说明原因。"
_CHOOSE = "/project choose " + _QUERY
_MORE = "/project more"
_RECALL = "/project recall " + _QUERY
_PICK = "/project pick "
_SEND = "/project send"
_MARKER = re.compile(r"PTSEL[0-9]")


class NoteSelectionTests(unittest.IsolatedAsyncioTestCase):
    """只写入隔离项目，按命令分离启动概览、候选、预览和最终请求。"""

    def setUp(self) -> None:
        """准备同词面、不同标记的八条手记及其他项目的干扰项。"""
        c = self.case = memory.ProjectMemoryTests()
        with patch.object(c, "addCleanup", self.addCleanup):
            c.setUp()
        for guard in (
            patch("socket.socket.connect", side_effect=AssertionError("禁止外联")),
            patch("papertrail.project_recall.semantic_scores", return_value=None),
        ):
            guard.start()
            self.addCleanup(guard.stop)
        project_command(c.store, "old", f"retire {c.key} 1 待复查")
        self.keys = {
            f"PTSEL{i}": c.store.add(
                c.pid, "failure", f"PTSEL{i} 类别对齐使少数类召回下降", "old"
            )["id"]
            for i in range(8)
        }

    async def chat(self, *steps: str | Callable[[str], str]) -> list[str]:
        """逐屏录制真实终端，在两行命令之间允许另一连接修改手记。"""
        args = argparse.Namespace(
            thread="new", online=False, online_only=False, folder=None
        )
        out = io.StringIO()
        screens: list[str] = []
        commands = iter((*steps, "/exit"))

        def read(_: str) -> str:
            """只替换输入设备，保留终端的预览状态和命令分派。"""
            screens.append("".join(out.getvalue().split()))
            out.seek(0)
            out.truncate()
            command = next(commands)
            return command(screens[-1]) if callable(command) else command

        with patch("builtins.input", read), redirect_stdout(out):
            self.assertEqual(await chat_loop(self.case.settings, args), 0)
        self.assertEqual(len(screens), len(steps) + 1)
        return screens[1:]

    def listed(self, screen: str, count: int) -> list[str]:
        """以用户看到的顺序为准，不重复实现排序算法。"""
        labels = _MARKER.findall(screen)
        self.assertEqual(len(labels), count, screen[:500])
        self.assertEqual(len(set(labels)), count)
        for marker in ("PT_FAIL_81", "PT_SOURCE_92", "PT_OTHER_81"):
            self.assertNotIn(marker, screen)
        return labels

    async def test_pick_then_confirm_real_graph(self) -> None:
        """六选三并改变顺序，首个模型请求严格对应已确认的完整手记。"""
        model = ScriptedModel(AIMessage(content="合成回答"))
        async with self.case._offline(model):
            screens = await self.chat(_CHOOSE, _MORE, _PICK + "6,1,3", _SEND, _SEND)
        listed = self.listed(screens[1], 6)
        self.assertEqual(self.listed(screens[0], 3), listed[:3])
        for number, label in enumerate(listed, 1):
            self.assertIn(f"{number}.[失败]{self.keys[label]}v1", screens[1])
        wanted = [listed[5], listed[0], listed[2]]
        self.assertEqual(self.listed(screens[2], 3), wanted)
        self.assertEqual(len(model.requests), 1)
        sent = str(model.requests[0])
        self.assertIn(_QUERY, sent)
        for label, key in self.keys.items():
            self.assertEqual(label in sent, label in wanted)
            self.assertEqual(key in sent, label in wanted)
        for other in ("PT_FAIL_81", "PT_SOURCE_92", "PT_OTHER_81"):
            self.assertNotIn(other, sent)
        prompt = SessionStore(self.case.settings.data_dir).get("new")["question"]
        lines = prompt.splitlines()
        self.assertEqual(lines[-1], "本次问题：" + _QUERY)
        rows = [json.loads(line) for line in lines[1:-1]]
        self.assertEqual([row["条目"] for row in rows], [self.keys[k] for k in wanted])
        self.assertTrue(all(row["版本"] == 1 for row in rows))

    async def test_narrow_both_existing_previews(self) -> None:
        """显式召回与自动提醒各自只附加所选一条，不能重新补入其余命中。"""
        for start in (_RECALL, _QUERY):
            with self.subTest(start=start):
                run = AsyncMock(return_value={"result": {"markdown": "收到"}})
                with patch("papertrail.runtime.run_question", run):
                    screens = await self.chat(start, _PICK + "2", _SEND)
                wanted = self.listed(screens[0], 3)[1]
                self.assertEqual(self.listed(screens[1], 1), [wanted])
                run.assert_awaited_once()
                prompt = run.await_args.args[1]
                self.assertEqual(_MARKER.findall(prompt), [wanted])
                self.assertTrue(prompt.endswith("本次问题：" + _QUERY))

    async def test_semantic_only_pick_not_replaced_by_keyword_hits(self) -> None:
        """语义独有候选能单独确认，排序器也只能看到已通过过滤的记录。"""
        c = self.case
        text = "PTSEL8 尾类样本被拉向头类中心"
        key = c.store.add(c.pid, "failure", text, "old")["id"]

        def score(_: str, notes: list[str]) -> list[float]:
            """只固定分值，仍执行真实的候选融合、去重和版本检查。"""
            for label in ("PT_FAIL_81", "PT_SOURCE_92", "PT_OTHER_81"):
                self.assertNotIn(label, str(notes))
            return [0.93 if note == text else 0.1 for note in notes]

        def pick(screen: str) -> str:
            """从实际列表选取这条记录，不依赖写入顺序。"""
            labels = self.listed(screen, 3)
            self.assertIn("PTSEL8", labels)
            return _PICK + str(labels.index("PTSEL8") + 1)

        run = AsyncMock(return_value={"result": {"markdown": "收到"}})
        with (
            patch("papertrail.project_recall.semantic_scores", side_effect=score),
            patch("papertrail.runtime.run_question", run),
        ):
            screens = await self.chat(_CHOOSE, pick, _SEND)
        self.assertEqual(self.listed(screens[1], 1), ["PTSEL8"])
        run.assert_awaited_once()
        actual = run.await_args.args[1]
        self.assertIn(key, actual)
        self.assertIn(text, actual)
        self.assertEqual(_MARKER.findall(actual), ["PTSEL8"])

    async def test_local_only_and_one_shot(self) -> None:
        """列表不能直接发送，选择后也需确认，跨命令和跨会话均失效。"""
        other = self.case.store.current("other")["id"]
        with patch("papertrail.runtime.run_question", new_callable=AsyncMock) as run:
            screens = await self.chat(_CHOOSE, _SEND)
            self.listed(screens[0], 3)
            await self.chat(_CHOOSE, _MORE, _SEND)
            screens = await self.chat(_CHOOSE, _PICK + "1,3")
            self.listed(screens[1], 2)
            await self.chat(_SEND)
            await self.chat(_CHOOSE, _PICK + "1", "/help", _SEND)
            await self.chat(
                _CHOOSE, _PICK + "1", "/new", "/project use " + other, _SEND
            )
            await self.chat(_CHOOSE, "/project list", _PICK + "1", _SEND)
            run.assert_not_awaited()
        self.assertIsNone(SessionStore(self.case.settings.data_dir).get("new"))

    async def test_invalid_pick_never_uses_previous_preview(self) -> None:
        """越界、重复、超数或格式错误后发送不能退回原始三条预览。"""
        with patch("papertrail.runtime.run_question", new_callable=AsyncMock) as run:
            for start, selection in (
                (_CHOOSE, "4"),
                (_CHOOSE, "1,6"),
                (_CHOOSE, "7"),
                (_CHOOSE, "0"),
                (_CHOOSE, "2,2"),
                (_CHOOSE, "1,2,3,4"),
                (_RECALL, "4"),
                (_QUERY, "1,1"),
                (_RECALL, "1,,2"),
                (_RECALL, "-1"),
            ):
                with self.subTest(selection=selection):
                    screens = await self.chat(start, _PICK + selection, _SEND)
                    self.listed(screens[0], 3)
                    run.assert_not_awaited()
            for selection in ("7", "1,2,3,4", "6 6"):
                with self.subTest(expanded=selection):
                    screens = await self.chat(_CHOOSE, _MORE, _PICK + selection, _SEND)
                    self.listed(screens[1], 6)
                    run.assert_not_awaited()

    async def test_more_does_not_rerank_after_new_entry(self) -> None:
        """展开前添加更靠前的记录，原编号与用户可见范围都应冻结。"""
        c = self.case

        def insert(_: str) -> str:
            """新写入的另一条命中只应在下次查询中出现。"""
            c.store.add(c.pid, "failure", "PTNEW 类别对齐使少数类召回下降", "old")
            return _MORE

        run = AsyncMock(return_value={"result": {"markdown": "收到"}})
        with patch("papertrail.runtime.run_question", run):
            screens = await self.chat(_CHOOSE, insert, _PICK + "4，2 5", _SEND)
        initial = self.listed(screens[0], 3)
        expanded = self.listed(screens[1], 6)
        self.assertEqual(expanded[:3], initial)
        self.assertNotIn("PTNEW", screens[1])
        wanted = [expanded[3], initial[1], expanded[4]]
        self.assertEqual(self.listed(screens[2], 3), wanted)
        run.assert_awaited_once()
        self.assertEqual(_MARKER.findall(run.await_args.args[1]), wanted)

    async def test_stale_between_list_pick_and_send(self) -> None:
        """选择前修订、确认前再次修订或停用，都不能把旧序号换成新正文。"""
        c = self.case

        def change(screen: str, count: int = 3) -> str:
            """把当前第一项改成不同版本，特意保留可命中的词和编号。"""
            marker = self.listed(screen, count)[0]
            key = self.keys[marker]
            version = next(
                row["version"] for row in c.store.items(c.pid) if row["id"] == key
            )
            c.store.revise(
                c.pid, key, version, f"{marker} 类别对齐 PT_REVISED_{version}", "old"
            )
            return _PICK + "1"

        def retire(screen: str) -> str:
            """停用待确认条目，不能自动以排名靠后的条目补位。"""
            key = self.keys[self.listed(screen, 1)[0]]
            project_command(c.store, "old", f"retire {key} 1 不再使用")
            return _SEND

        def revise(screen: str) -> str:
            """在确认前更改已选的版本。"""
            change(screen, 1)
            return _SEND

        with patch("papertrail.runtime.run_question", new_callable=AsyncMock) as run:
            await self.chat(_CHOOSE, _PICK + "2", retire)
            await self.chat(_CHOOSE, _PICK + "1", revise)
            await self.chat(_CHOOSE, change, _SEND)
            run.assert_not_awaited()

    async def test_oversize_pair_not_partially_attached(self) -> None:
        """两条各自可发但合计超过输入上限时，不能静默丢弃一条。"""
        c = self.case
        ids = [
            c.store.add(
                c.pid,
                "failure",
                f"PTLONG{idx} 波段配准" + "长" * 4200 + "末尾禁止",
                "old",
            )["id"]
            for idx in range(2)
        ]
        with patch("papertrail.runtime.run_question", new_callable=AsyncMock) as run:
            single = await self.chat("/project choose 波段配准", _PICK + "1")
            self.assertEqual(single[1].count("长"), 4200)
            self.assertIn("末尾禁止", single[1])
            screens = await self.chat("/project choose 波段配准", _PICK + "1,2", _SEND)
            for key in ids:
                self.assertIn(key, screens[0])
            self.assertNotIn("PTLONG", screens[0])
            self.assertIn("8000", screens[1])
            run.assert_not_awaited()

    async def test_explicit_turn_limit_blocks_selection(self) -> None:
        """用户明确隔离旧资料时，选号不得扩大该轮范围。"""
        with patch("papertrail.runtime.run_question", new_callable=AsyncMock) as run:
            for prefix in ("/fresh", "/only"):
                with self.subTest(prefix=prefix):
                    screens = await self.chat(
                        f"/project choose {prefix} {_QUERY}", _PICK + "1", _SEND
                    )
                    self.assertFalse(_MARKER.search("".join(screens)))
            run.assert_not_awaited()
