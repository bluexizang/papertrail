"""临时合成数据经真实 CLI 解析与终端导出，隔离本机配置与模型调用。"""

from __future__ import annotations

import hashlib
import io
import json
import re
import tempfile
import unittest
from collections.abc import Callable
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from papertrail.cli import main
from papertrail.config import Settings
from scripts.check_experiment_confusion import fixture

Step = str | Callable[[str], str]


class ConfusionCliTests(unittest.TestCase):
    """只替换键盘输入与配置来源，保留真实命令路由、读盘、核对和写入。"""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name) / "合成 样本"
        root.mkdir()
        self.data = root / "隔离 库"
        self.exports = self.data / "exports"
        self.left, self.right = root / "原始 版本.json", root / "新 候选.json"
        self.a, self.b = fixture()
        self.b.update(
            labels=["农", "林", "水"], matrix=[[1, 0, 0], [1, 2, 2], [0, 0, 5]]
        )
        self.write()
        self.request = f'confusion "{self.left}" "{self.right}"'
        self.preview = "/experiment export " + self.request

    def write(self) -> None:
        """写入两个合成快照。"""
        for path, record in ((self.left, self.a), (self.right, self.b)):
            path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf8")

    def session(self, *steps: Step, thread: str = "cli_test") -> list[str]:
        """读取终端每次提示前的实际响应，禁止调用通用问答路径。"""
        stream = io.StringIO()
        responses = []
        commands = iter((*steps, "/exit"))
        mark = 0

        def keyboard(_: str) -> str:
            nonlocal mark
            block = stream.getvalue()[mark:]
            mark = stream.tell()
            responses.append(block)
            current = next(commands)
            return current(block) if callable(current) else current

        argv = ["run.py", "--data-dir", str(self.data), "chat", "--thread", thread]
        with (
            patch("sys.argv", argv),
            patch.object(
                Settings, "from_env", return_value=Settings(data_dir=self.data)
            ),
            patch("builtins.input", side_effect=keyboard),
            patch("papertrail.runtime.run_question", side_effect=AssertionError) as ask,
            redirect_stdout(stream),
        ):
            self.assertEqual(main(), 0)
        ask.assert_not_called()
        self.assertEqual(len(responses), len(steps) + 1)
        return responses[1:]

    def confirm(self, text: str) -> str:
        """直接使用预览最后输出的命令，不自行重算确认码。"""
        matches = re.findall(r"^/experiment export-save [a-f0-9]{16} .+$", text, re.M)
        self.assertEqual(len(matches), 1, text)
        self.assertTrue(matches[0].endswith(self.request))
        self.assertFalse(self.exports.exists())
        return matches[0]

    def test_preview_confirm(self) -> None:
        """类名与两个轴重排后核对导出内容、重复写入和作者编辑。"""
        original = (self.left.read_bytes(), self.right.read_bytes())
        save = ""

        def accept(text: str) -> str:
            nonlocal save
            save = self.confirm(text)
            return save

        def edit(_: str) -> str:
            (file,) = self.exports.glob("*.md")
            body = file.read_bytes()
            self.assertEqual(
                file.name, "report-" + hashlib.sha256(body).hexdigest()[:16] + ".md"
            )
            report = body.decode("utf8")
            self.assertIn("OA 81.8182% → 72.7273%", report)
            self.assertIn("AA 60.0000% → 80.0000%", report)
            self.assertIn("对齐行与列", report)
            self.assertIn("真实 林 → 预测 水，0 → 2", report)
            self.assertIn("退化四连通区 3 像素", report)
            for raw in original:
                self.assertIn(hashlib.sha256(raw).hexdigest(), report)
            self.assertNotIn(str(self.left.parent), report)
            self.assertNotIn("export-save", report)
            file.write_text("人工修订", encoding="utf8")
            return save

        output = self.session(
            "/experiment",
            "/experiment " + self.request,
            self.preview,
            accept,
            lambda _: save,
            edit,
        )
        for i, term in enumerate(
            (
                "分类诊断",
                "对齐行与列",
                "本地预览，未保存",
                "已保存本地 Markdown",
                "未重复写入",
                "已保留原文件",
            )
        ):
            self.assertIn(term, output[i])
        self.assertEqual((self.left.read_bytes(), self.right.read_bytes()), original)
        self.assertEqual(
            [p.read_text(encoding="utf8") for p in self.exports.iterdir()], ["人工修订"]
        )

    def test_revalidate(self) -> None:
        """跨会话、同指标但文件字节变化、条件改变或图损坏禁止写入。"""
        save = self.confirm(self.session(self.preview)[0])
        self.assertIn("重新预览", self.session(save, thread="other")[0])
        self.right.write_bytes(self.right.read_bytes() + b" ")
        self.assertIn("重新预览", self.session(save)[0])
        self.b.update(seed=17, dataset_version="v2", split="val")
        self.write()
        for result in self.session("/experiment " + self.request, self.preview, save):
            self.assertIn("不可直接比较", result)
            self.assertIn("数据版本、划分、种子", result)
            self.assertNotIn("OA ", result)
            self.assertNotIn("export-save", result)
        self.b["matrix"][0][0] = 9
        self.write()
        self.assertIn("重算计数", self.session(save)[0])
        self.assertFalse(self.exports.exists())

    def test_bad_arguments(self) -> None:
        """无法解析或参数错位不能落盘，之后合法请求仍可用。"""
        bad = [
            "/experiment confusion",
            '/experiment export confusion "未闭合',
            f'/experiment export confusion "{self.left}"',
            self.preview + " extra",
            "/experiment export-save failed " + self.request,
        ]
        results = self.session(*bad, "/experiment " + self.request)
        for response in results[:-2]:
            self.assertIn("/experiment confusion", response)
            self.assertNotIn("export-save", response)
        self.assertIn("重新预览", results[-2])
        self.assertIn("共同声明", results[-1])
        self.assertFalse(self.exports.exists())

    def test_no_valid_samples(self) -> None:
        """空矩阵仍可查询原因，不提供确认码。"""
        for row in (self.a, self.b):
            del row["truth"], row["prediction"]
            row["matrix"] = [[0] * 3] * 3
        self.write()
        for result in self.session("/experiment " + self.request, self.preview):
            self.assertIn("无有效真值样本", result)
            self.assertNotIn("export-save", result)
        self.assertFalse(self.exports.exists())
