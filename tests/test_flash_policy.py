"""验证真实模型工厂和评测入口只允许 Flash，不发起网络请求。"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from langchain_core.messages import HumanMessage

from evaluation.rag_selection import SelectionExperiment
from evaluation.scholarqa_batch import run_batch
from evaluation.scholarqa_run import run_scholarqa
from papertrail.cli import build_parser
from papertrail.config import FLASH_MODEL, ROOT, Settings
from papertrail.minimax import PaperTrailMiniMax, create_minimax_model
from papertrail.model import PaperTrailDeepSeek, create_chat_model, invoke_model
from scripts.evaluate_supplement import create_metered


class FlashPolicyTests(unittest.TestCase):
    """配置、模型工厂及历史账本拒绝非 Flash 模型。"""

    def test_actual_request_payload_uses_official_flash_alias(self) -> None:
        """真实 LangChain 模型请求参数为官方模型名。"""
        model = create_chat_model(Settings(deepseek_api_key="synthetic"))
        payload = model._get_request_payload([HumanMessage(content="test")])
        self.assertEqual(payload["model"], FLASH_MODEL)

    def test_environment_and_direct_settings_reject_pro(self) -> None:
        """环境变量或直接替换设置都不能绕过工厂边界。"""
        with patch.dict(os.environ, {"DEEPSEEK_MODEL": "deepseek-v4-pro"}):
            with self.assertRaisesRegex(ValueError, "只允许"):
                Settings.from_env()
        with self.assertRaisesRegex(ValueError, "只允许"):
            create_chat_model(Settings(deepseek_api_key="synthetic", deepseek_model="deepseek-v4-pro"))

    def test_supplement_judge_uses_flash_and_old_pro_ledger_is_not_mixed(self) -> None:
        """补充评测裁判使用 Flash；旧 Pro 账本不能追加新评分。"""
        with tempfile.TemporaryDirectory(dir=ROOT / "outputs") as directory:
            out = Path(directory)
            model = create_metered(Settings(deepseek_api_key="synthetic"), out, "judge")
            self.assertEqual(model.inner.bound.model_name, FLASH_MODEL)
            (out / "judge_ledger.json").write_text(json.dumps({"requests": [{
                "usage_status": "reported", "response_metadata": {"model_name": "deepseek-v4-pro"}
            }]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "新目录"):
                create_metered(Settings(deepseek_api_key="synthetic"), out, "judge")

    def test_selection_builds_both_models_as_flash(self) -> None:
        """RAG 生成和裁判的设置均为 Flash，配置记录与实际一致。"""
        with tempfile.TemporaryDirectory(dir=ROOT / "outputs") as directory:
            args = SimpleNamespace(output=directory, reuse_from=[], dataset=None, allow_api=True)
            settings = Settings(embedding_api_key="synthetic", embedding_base_url="https://example.test")
            manifest = {"corpus_sha256": {}, "labels_sha256": "synthetic"}
            with (patch("evaluation.rag_selection.Settings.from_env", return_value=settings),
                  patch("evaluation.rag_selection.load_dataset", return_value=([], manifest)),
                  patch.object(SelectionExperiment, "make_model") as make_model,
                  patch("evaluation.rag_selection.create_embedder"),
                  patch("evaluation.rag_selection.PaperLibrary")):
                SelectionExperiment(args)
            self.assertEqual([call.args[1].deepseek_model for call in make_model.call_args_list],
                             [FLASH_MODEL, FLASH_MODEL])
            config = json.loads((Path(directory) / "config.json").read_text("utf-8"))
            self.assertEqual(config["judge_model"], FLASH_MODEL)

    def test_minimax_factory_is_disabled(self) -> None:
        """历史模型适配器不能通过旧工厂发起新请求。"""
        with self.assertRaisesRegex(ValueError, "只允许"):
            create_minimax_model(Settings(), "synthetic")

    def test_cli_rejects_pro_judge(self) -> None:
        """旧命令在解析阶段被拒绝，不会触发付费流程。"""
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            build_parser().parse_args(["evaluate", "--judge-model", "deepseek-v4-pro"])


class FlashEvaluationTests(unittest.IsolatedAsyncioTestCase):
    """串行和批量入口在准备数据或发起请求前拒绝旧 Pro 参数。"""

    async def test_non_flash_judge_is_rejected_before_work(self) -> None:
        """错误裁判参数不触发子进程或模型 API。"""
        args = SimpleNamespace(allow_api=True, workers=1, judge_model="deepseek-v4-pro")
        with self.assertRaisesRegex(ValueError, "只允许"):
            await run_batch(args)
        with self.assertRaisesRegex(ValueError, "只允许"):
            await run_scholarqa(args)

    async def test_injected_non_flash_model_is_rejected_before_invoke(self) -> None:
        """即使绕过工厂注入旧模型，Runtime 也不会请求网络。"""
        settings = Settings(deepseek_api_key="synthetic")
        models = [PaperTrailDeepSeek(api_key="synthetic", model="deepseek-v4-pro"),
                  PaperTrailMiniMax(api_key="synthetic", model="MiniMax-M4")]
        for model in models:
            with self.subTest(model=type(model).__name__), self.assertRaisesRegex(ValueError, "只允许"):
                await invoke_model(model, [HumanMessage(content="test")], settings, Mock(), AsyncMock())
