"""经实际 LangChain、OpenAI SDK 与替身 HTTP 核对 DeepSeek 协议。"""

from __future__ import annotations

import argparse
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
    messages_from_dict,
    messages_to_dict,
)

from papertrail.cli import chat_loop
from papertrail.config import ROOT, Settings
from papertrail.model import PaperTrailDeepSeek, create_chat_model, invoke_model
from papertrail.tracing import RunTrace

TOOL = {
    "type": "function",
    "function": {
        "name": "read_paper",
        "description": "合成工具",
        "parameters": {"type": "object", "properties": {}},
    },
}


def stream_body(deltas: list[dict[str, Any]], finish: str) -> bytes:
    """生成 DeepSeek 末尾携带 usage 的受控 SSE 响应。"""
    records = []
    for delta in deltas:
        records.append(
            {
                "id": "synthetic-completion",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "deepseek-flash",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
        )
    records.append(
        {
            "id": "synthetic-completion",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "deepseek-flash",
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "prompt_cache_hit_tokens": 5,
                "prompt_cache_miss_tokens": 5,
                "completion_tokens_details": {"reasoning_tokens": 2},
            },
        }
    )
    return (
        "".join(
            "data: " + json.dumps(record, ensure_ascii=False) + "\n\n"
            for record in records
        )
        + "data: [DONE]\n\n"
    ).encode("utf-8")


class DeepSeekProtocolTests(unittest.IsolatedAsyncioTestCase):
    """服务返回为替身，其余使用真实模型适配与消息序列化。"""

    async def test_http_budget_reasoning_stream_replay_and_usage(self) -> None:
        requests = []

        def respond(request: httpx.Request) -> httpx.Response:
            requests.append(json.loads(request.content))
            if len(requests) == 1:
                deltas = [
                    {"role": "assistant", "reasoning_content": "先读取原文。"},
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "read-1",
                                "type": "function",
                                "function": {"name": "read_paper", "arguments": "{}"},
                            }
                        ]
                    },
                ]
                finish = "tool_calls"
            else:
                deltas = [
                    {"role": "assistant", "reasoning_content": "依据工具结果整理。"},
                    {"content": "这是完整回答。"},
                ]
                finish = "stop"
            return httpx.Response(
                200,
                content=stream_body(deltas, finish),
                headers={"content-type": "text/event-stream"},
            )

        settings = Settings(deepseek_api_key="synthetic-key")
        events = []

        async def emit(activity: str, **value: Any) -> None:
            events.append({"activity": activity, **value})

        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as directory:
            trace = RunTrace(Path(directory), settings, "protocol", {})
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(respond)
            ) as client:
                with patch(
                    "papertrail.model.PaperTrailDeepSeek",
                    side_effect=lambda **kwargs: PaperTrailDeepSeek(
                        http_async_client=client, **kwargs
                    ),
                ):
                    model = create_chat_model(settings).bind_tools([TOOL])
                messages = [HumanMessage(content="合成任务")]
                first = await invoke_model(model, messages, settings, trace, emit)
                restored = messages_from_dict(messages_to_dict([first]))[0]
                second = await invoke_model(
                    model,
                    [
                        *messages,
                        restored,
                        ToolMessage(content="合成原文", tool_call_id="read-1"),
                    ],
                    settings,
                    trace,
                    emit,
                )
            trace.finish("completed")
            for request in requests:
                self.assertEqual(request["max_tokens"], 32768)
                self.assertNotIn("max_completion_tokens", request)
                self.assertEqual(request["thinking"], {"type": "enabled"})
                self.assertIsNone(request.get("temperature"))
            assistant = requests[1]["messages"][1]
            self.assertEqual(assistant["reasoning_content"], "先读取原文。")
            self.assertEqual(
                first.usage_metadata["input_token_details"]["cache_read"], 5
            )
            self.assertEqual(second.content, "这是完整回答。")
            self.assertEqual(
                trace.data["attempt_usage"]["reported_tokens"]["total_tokens"], 30
            )
            cache = trace.data["attempt_usage"]["prompt_cache"]
            self.assertEqual(cache["responses_with_cache_usage"], 2)
            self.assertEqual(cache["cache_hit_tokens"], 10)
            self.assertEqual(cache["cache_miss_tokens"], 10)
            self.assertEqual(cache["cache_hit_rate"], 0.5)
            self.assertEqual(len(cache["requests"]), 2)
            self.assertEqual(
                [item["cache_hit_rate"] for item in cache["requests"]],
                [0.5, 0.5],
            )
            self.assertTrue(
                all(item["usage_status"] == "measured" for item in cache["requests"])
            )
            reasons = [
                item["text"]
                for item in events
                if item["activity"] == "model_reasoning_delta"
            ]
            self.assertEqual(reasons, ["先读取原文。", "依据工具结果整理。"])
            last_reason = max(
                i
                for i, event in enumerate(events)
                if event["activity"] == "model_reasoning_delta"
            )
            first_text = next(
                i
                for i, event in enumerate(events)
                if event["activity"] == "model_text_delta"
            )
            self.assertLess(last_reason, first_text)
            model_events = [
                item
                for item in trace.data["timeline"]
                if item["kind"] == "model.started"
            ]
            self.assertEqual(model_events[-1]["reasoning_replay_count"], 1)
            self.assertEqual(model_events[0]["request_parameters"]["max_tokens"], 32768)

    async def test_http_truncation_preserves_usage_and_reasoning(self) -> None:
        def respond(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=stream_body(
                    [
                        {"role": "assistant", "reasoning_content": "尚未完成的分析。"},
                    ],
                    "length",
                ),
                headers={"content-type": "text/event-stream"},
            )

        settings = Settings(deepseek_api_key="synthetic-key")
        events = []

        async def emit(activity: str, **value: Any) -> None:
            events.append(activity)

        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as directory:
            trace = RunTrace(Path(directory), settings, "truncated", {})
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(respond)
            ) as client:
                model = PaperTrailDeepSeek(
                    model="deepseek-flash",
                    api_key="synthetic-key",
                    max_tokens=16384,
                    http_async_client=client,
                    extra_body={"thinking": {"type": "enabled"}},
                    stream_usage=True,
                )
                response = await invoke_model(
                    model, [HumanMessage(content="合成任务")], settings, trace, emit
                )
            self.assertEqual(response.response_metadata["finish_reason"], "length")
            self.assertEqual(
                response.additional_kwargs["reasoning_content"], "尚未完成的分析。"
            )
            self.assertEqual(response.usage_metadata["total_tokens"], 15)
            self.assertIn("model_truncated", events)


class ThinkingConfigurationTests(unittest.TestCase):
    """检查默认开关及非思考历史的协议兼容。"""

    def test_disable_and_legacy_history_have_explicit_wire_fields(self) -> None:
        model = create_chat_model(
            Settings(deepseek_api_key="synthetic-key", deepseek_thinking=False)
        )
        payload = model._get_request_payload(
            [AIMessage(content="旧非思考回复"), HumanMessage(content="继续")],
            tools=[TOOL],
        )
        self.assertEqual(payload["max_tokens"], 32768)
        self.assertEqual(payload["extra_body"]["thinking"]["type"], "disabled")
        self.assertEqual(payload["temperature"], 0)
        self.assertEqual(payload["messages"][0]["reasoning_content"], "")


class PromptCacheTraceTests(unittest.TestCase):
    """缓存用量缺失时保留未知状态，不伪记为零命中。"""

    def test_missing_provider_cache_fields_remain_unknown(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as directory:
            trace = RunTrace(Path(directory), Settings(), "cache-unknown", {})
            trace.record(
                "model.finished",
                status="ok",
                usage_reported=True,
                response={
                    "usage_metadata": {
                        "input_tokens": 12,
                        "output_tokens": 3,
                        "total_tokens": 15,
                    }
                },
            )
            trace.finish("completed")

        cache = trace.data["attempt_usage"]["prompt_cache"]
        self.assertEqual(cache["responses_without_cache_usage"], 1)
        self.assertIsNone(cache["cache_hit_tokens"])
        self.assertIsNone(cache["cache_miss_tokens"])
        self.assertIsNone(cache["cache_hit_rate"])
        self.assertEqual(cache["requests"][0]["usage_status"], "unknown")
        self.assertIsNone(cache["requests"][0]["cache_hit_rate"])


class TerminalThinkingTests(unittest.IsolatedAsyncioTestCase):
    """切换命令只影响后续请求，不写入用户对话。"""

    async def test_thinking_switch_is_applied_without_extra_model_request(self) -> None:
        temporary = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.addCleanup(temporary.cleanup)
        settings = Settings(
            deepseek_api_key="synthetic-key", data_dir=Path(temporary.name) / "data"
        )
        arguments = argparse.Namespace(
            thread="toggle", online_only=False, online=False, folder=None
        )
        run = AsyncMock(return_value={"result": {"markdown": "合成回答"}})
        output = io.StringIO()
        with (
            patch(
                "builtins.input",
                side_effect=["/thinking off", "实际问题", "/thinking on", "/exit"],
            ),
            patch("papertrail.runtime.run_question", run),
            redirect_stdout(output),
        ):
            self.assertEqual(await chat_loop(settings, arguments), 0)
        run.assert_awaited_once()
        self.assertFalse(run.call_args.args[0].deepseek_thinking)
        self.assertEqual(run.call_args.args[1], "实际问题")
        self.assertIn("思考模式：开启", output.getvalue())
