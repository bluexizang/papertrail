"""用临时仓库检查只读边界、路径归属与损失符号。"""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from papertrail.experiment_code_review import code_review
from papertrail.experiment_report import experiment_command, experiment_report
from scripts.check_experiment_code_review import CASES, ENTRY, LOSS, PAPER


class StaticExperimentTests(unittest.TestCase):
    """不执行被审源码，逐条回放合成反例。"""

    def setUp(self) -> None:
        """建立带空格的临时目录。"""
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "experiment repo"
        self.root.mkdir()
        self.args = [str(self.root), "paper.md", "train.py", "config.json", "train"]

    def inspect(
        self, source: str, config: str = '{"use_adapter":false}', paper: str = PAPER
    ) -> str:
        """写入本次合成输入，核对源文件内容保持不变。"""
        files = {
            self.root / name: value
            for name, value in zip(self.args[1:4], (paper, source, config))
        }
        for path, text in files.items():
            path.write_text(text, encoding="utf8")
        result = code_review(self.args)
        for path, text in files.items():
            self.assertEqual(path.read_text(encoding="utf8"), text)
        return result

    def test_examples(self) -> None:
        """核对脚本中的每组预期及内置体验。"""
        self.assertTrue(code_review([]).startswith("/experiment code"))
        report = code_review(["demo"])
        self.assertEqual(experiment_report("code demo"), report)
        self.assertIn("/experiment code demo", experiment_report(""))
        with self.assertRaisesRegex(ValueError, "实际报告"):
            experiment_command("export code", self.root, "test")
        self.assertIn(
            "公式符号冲突", experiment_command("export code demo", self.root, "test")
        )
        for term in (
            "paper.md:1",
            "config.json:2",
            "train.py:2",
            "train.py:8",
            "使用行 9",
            "行 7 调用",
            "公式符号冲突",
        ):
            self.assertIn(term, report)
        for key, (source, component, formula) in CASES.items():
            with self.subTest(key=key):
                report = self.inspect(source)
                self.assertIn(component, report)
                self.assertIn(formula, report)

    def test_default_and_explicit_value(self) -> None:
        """仅缺键才用默认值，显式空值保持未知。"""
        source = (
            ENTRY + "    if cfg.get('use_adapter', True):\n        adapter()\n" + LOSS
        )
        self.assertIn("关闭分支已排除", self.inspect(source))
        missing = self.inspect(source, "{}")
        self.assertIn("移除声明冲突", missing)
        self.assertIn("使用默认值 True", missing)
        self.assertIn("移除声明未知", self.inspect(source, '{"use_adapter":null}'))

    def test_forwarded_key(self) -> None:
        """自定义键与配置对象跨同文件函数调用传递。"""
        self.args.append("enabled")
        source = (
            "def run(options):\n    if options['enabled']:\n        adapter()\n"
            + ENTRY
            + "    run(cfg)\n"
            + LOSS
        )
        config = '{\n  "other":{"enabled":false},\n  "enabled":true\n}'
        report = self.inspect(source, config)
        for term in ("config.json:3", "行 5 调用", "行 2 条件 True", "train.py:3"):
            self.assertIn(term, report)

    def test_backward(self) -> None:
        """反传之后重新绑定变量不能改变先前已用的损失。"""
        source = ENTRY + "    loss = main - alpha * aux\n    loss.backward()\n" + LOSS
        report = self.inspect(source, paper=PAPER.replace("alpha *", r"\alpha \cdot"))
        self.assertIn("公式符号冲突", report)
        self.assertIn("train.py:2 → 使用行 3", report)

    def test_dynamic(self) -> None:
        """跳过装饰器、循环、遮蔽、递归和运行时调用。"""
        for source in (
            "@bind\n" + ENTRY + "    adapter()\n" + LOSS,
            ENTRY + "    for item in batch:\n        adapter()\n" + LOSS,
            "def train(cfg, adapter):\n    adapter()\n" + LOSS,
            ENTRY + "    train(cfg)\n" + LOSS,
            ENTRY + "    getattr(model, name)()\n" + LOSS,
        ):
            with self.subTest(source=source):
                report = self.inspect(source)
                self.assertIn("移除声明未知", report)
                self.assertIn("公式未知", report)

    def test_no_execution(self) -> None:
        """顶层文件写入与表达式调用均不得执行。"""
        sentinel = self.root / "must_not_exist"
        call = f"open({str(sentinel)!r},'w')"
        report = self.inspect(
            call + "\n" + ENTRY + LOSS, paper=PAPER.replace("alpha", call)
        )
        self.assertIn("公式未知", report)
        self.assertFalse(sentinel.exists())

    def test_bad_input(self) -> None:
        """拒绝含糊输入和超大源文件。"""
        with self.assertRaises(ValueError):
            self.inspect(ENTRY + LOSS, '{"use_adapter":false,"use_adapter":true}')
        with self.assertRaises(ValueError):
            self.inspect(ENTRY + LOSS, paper=PAPER * 2)
        with self.assertRaises(ValueError):
            self.inspect("#" * 524289)
        with self.assertRaises(ValueError):
            self.inspect("def train(")

    def test_scope(self) -> None:
        """拒绝绝对路径和上级目录的越界文件。"""
        outside = self.root.parent / "outside.md"
        outside.write_text(PAPER, encoding="utf8")
        self.inspect(ENTRY + LOSS)
        for name in ("../outside.md", str(outside)):
            with self.assertRaises(ValueError):
                code_review([str(self.root), name, *self.args[2:]])
