"""用临时 Git 对象和合成日志核验来源，禁止依赖个人仓库。"""

import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from papertrail.config import ROOT
from papertrail.experiment_report import experiment_report


class ProvenanceTests(unittest.TestCase):
    """只在临时目录创建提交，无工作树切换、网络或训练。"""

    def _git(self, *args: str, data: bytes = b"") -> str:
        """为临时对象提供独立身份，忽略外部 Git 配置。"""
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
        env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
        return (
            subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(self.repo),
                    "-c",
                    "user.name=Fixture",
                    "-c",
                    "user.email=fixture@example.invalid",
                    *args,
                ],
                input=data,
                env=env,
            )
            .decode()
            .strip()
        )

    def setUp(self) -> None:
        """构建独立提交、包含非公开字段的输入和带空格路径。"""
        folder = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.addCleanup(folder.cleanup)
        self.repo = Path(folder.name) / "本地 仓库"
        self.repo.mkdir()
        self._git("init", "--quiet")
        self.tree = self._git("mktree")
        self.commit = self._git("commit-tree", self.tree, "-m", "synthetic")
        self.config = self.repo / "模型 参数.json"
        self.config.write_bytes(b'{"marker":"sensitive-fixture"}\r\n')
        self.log = self.repo / "runs.jsonl"
        self.record = dict(
            method="base",
            dataset="sample",
            split="val",
            seed=1,
            epochs=5,
            metric="acc",
            value=80,
            commit=self.commit,
            config_hash="sha256:"
            + hashlib.sha256(self.config.read_bytes()).hexdigest(),
            config_path="ignored.json",
        )

    def check(self, line: int = 1, repo: Path | None = None) -> str:
        """从公开命令入口发起核查。"""
        self.log.write_text(json.dumps(self.record), encoding="utf8")
        return experiment_report(
            f'verify "{self.log}" {line} "{repo or self.repo}" "{self.config}"'
        )

    def test_exact_and_changed(self) -> None:
        """相同文件通过，行尾变化也须提示原始字节不同。"""
        before = self.config.read_bytes()
        result = self.check()
        self.assertIn("已找到完整提交", result)
        self.assertIn("配置摘要一致", result)
        self.assertNotIn("sensitive-fixture", result)
        self.assertNotIn("ignored.json", result)
        self.assertEqual(self.config.read_bytes(), before)
        self.config.write_bytes(before.rstrip())
        self.assertIn("配置摘要不一致", self.check())

    def test_csv_pin_refuses_changed_file(self) -> None:
        """按物理行号选择 CSV，日志变化后不再访问仓库和配置。"""
        path = self.repo / "metrics.csv"
        raw = (
            "method,dataset,split,seed,epochs,metric,value,commit,config_hash\n"
            f"trial,sample,test,1,4,acc,80,{self.commit},{self.record['config_hash']}\n"
        )
        path.write_bytes(raw.encode())
        digest = hashlib.sha256(raw.encode()).hexdigest()
        command = f'verify "{path}" 2 "{self.repo}" "{self.config}" {digest}'
        result = experiment_report(command)
        self.assertIn("日志与对照报告一致", result)
        self.assertIn("配置摘要一致", result)
        path.write_bytes(raw.replace("acc,80", "acc,81").encode())
        with (
            patch("papertrail.experiment_provenance.subprocess.run") as run,
            patch("papertrail.experiment_provenance.read_local_bytes") as read,
            self.assertRaisesRegex(ValueError, "日志摘要不一致"),
        ):
            experiment_report(command)
        run.assert_not_called()
        read.assert_not_called()

    def test_wrong_type_missing_or_parent(self) -> None:
        """树对象不能冒充提交，子目录不能回退到父仓库。"""
        self.record["commit"] = self.tree
        self.assertIn("对象类型", self.check())
        self.record["commit"] = "0" * 40
        self.assertIn("本地未找到", self.check())
        child = self.repo / "child"
        child.mkdir()
        self.assertIn("没有独立", self.check(repo=child))

    def test_untrusted_identifiers(self) -> None:
        """非完整摘要不能触发执行、读取配置或泄露原始标识。"""
        self.record.update(commit="HEAD", config_hash="hidden-label")
        with (
            patch("papertrail.experiment_provenance.subprocess.run") as run,
            patch("papertrail.experiment_provenance.read_local_bytes") as read,
        ):
            result = self.check()
        run.assert_not_called()
        read.assert_not_called()
        self.assertNotIn("hidden-label", result)
        self.assertIn("需要完整", result)

    def test_missing_fields_and_line(self) -> None:
        """缺失声明或错行不能给出已核对的结论。"""
        self.record.pop("config_hash")
        self.record.pop("commit")
        result = self.check()
        self.assertIn("缺少 commit", result)
        self.assertIn("缺少 config_hash", result)
        with self.assertRaises(ValueError):
            self.check(2)

    def test_git_failure_independent_from_config(self) -> None:
        """Git 不可用时仍核验配置，反之亦然。"""
        with patch("subprocess.run", side_effect=FileNotFoundError):
            result = self.check()
        self.assertIn("无法运行", result)
        self.assertIn("配置摘要一致", result)
        self.config = self.repo / "missing.json"
        result = self.check()
        self.assertIn("不可读", result)
        self.assertIn("已找到完整提交", result)
