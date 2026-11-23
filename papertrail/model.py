"""聊天模型适配及有界流式调用。"""

from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable

from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, message_chunk_to_message
from langchain_deepseek import ChatDeepSeek

from papertrail.config import Settings
from papertrail.tracing import RunTrace


class PaperTrailDeepSeek(ChatDeepSeek):
    """补齐官方集成包尚未回传的 DeepSeek 工具轮次推理字段。"""

    def _get_request_payload(
        self,
        input_: LanguageModelInput,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """沿用集成包的请求格式，仅补回已有的 reasoning_content。"""
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        if payload.get("tools"):
            messages = self._convert_input(input_).to_messages()
            for original, wire in zip(messages, payload["messages"], strict=True):
                if isinstance(original, AIMessage):
                    reasoning = original.additional_kwargs.get("reasoning_content")
                    # 旧的非思考消息没有该字段；空串明确表示没有可回传内容。
                    wire["reasoning_content"] = (
                        reasoning if isinstance(reasoning, str) else ""
                    )
        return payload


def create_chat_model(settings: Settings) -> BaseChatModel:
    """创建工具调用模型，不在模型层固定研究步骤。"""
    if not settings.deepseek_api_key:
        raise ValueError("请在项目 .env 配置 DEEPSEEK_API_KEY。")
    return PaperTrailDeepSeek(
        api_key=settings.deepseek_api_key,
        base_url=settings.deepseek_base_url,
        model=settings.deepseek_model,
        temperature=None if settings.deepseek_thinking else 0,
        max_tokens=settings.max_output_tokens,
        timeout=settings.request_timeout,
        max_retries=1,
        stream_usage=True,
        use_responses_api=False,
        extra_body={
            "thinking": {
                "type": "enabled" if settings.deepseek_thinking else "disabled"
            }
        },
    )


async def invoke_model(
    runnable: Any,
    messages: list[BaseMessage],
    settings: Settings,
    trace: RunTrace,
    emit: Callable[..., Awaitable[None]],
) -> AIMessage:
    """记录实际模型输入输出，发布公开文本流并执行超时。

    Returns
    -------
    AIMessage
        服务返回的消息及工具提议。
    """
    base = getattr(runnable, "bound", runnable)
    parameters: dict[str, Any] = {}
    if isinstance(base, ChatDeepSeek):
        payload = base._get_request_payload(messages, **getattr(runnable, "kwargs", {}))
        parameters = {
            "request_parameters": {
                key: value
                for key, value in payload.items()
                if key not in {"messages", "tools"}
            },
            "reasoning_replay_count": sum(
                "reasoning_content" in message for message in payload["messages"]
            ),
        }
    span = trace.begin("model", messages=messages, **parameters)
    await emit("model_started")

    async def stream() -> AIMessage:
        combined = None
        buffer = ""
        reasoning_buffer = ""
        try:
            async for chunk in runnable.astream(messages):
                combined = chunk if combined is None else combined + chunk
                if isinstance(chunk.content, str):
                    buffer += chunk.content
                reasoning = chunk.additional_kwargs.get("reasoning_content")
                if isinstance(reasoning, str):
                    reasoning_buffer += reasoning
                if len(reasoning_buffer) >= 128 or (reasoning_buffer and chunk.content):
                    trace.record(
                        "model.reasoning_delta", span_id=span, text=reasoning_buffer
                    )
                    await emit("model_reasoning_delta", text=reasoning_buffer)
                    reasoning_buffer = ""
                if len(buffer) >= 128:
                    trace.record("model.output_delta", span_id=span, text=buffer)
                    await emit("model_text_delta", text=buffer)
                    buffer = ""
        finally:
            if reasoning_buffer:
                trace.record(
                    "model.reasoning_delta", span_id=span, text=reasoning_buffer
                )
                await emit("model_reasoning_delta", text=reasoning_buffer)
            if buffer:
                trace.record("model.output_delta", span_id=span, text=buffer)
                await emit("model_text_delta", text=buffer)
        if combined is None:
            raise ValueError("模型没有返回消息。")
        return message_chunk_to_message(combined)

    try:
        response = await asyncio.wait_for(
            stream() if hasattr(runnable, "astream") else runnable.ainvoke(messages),
            timeout=settings.request_timeout + 5,
        )
        if not isinstance(response, AIMessage):
            raise TypeError("模型需要返回 AIMessage。")
    except BaseException as error:
        trace.end(
            "model",
            span,
            status="error",
            error_type=type(error).__name__,
            error=str(error),
        )
        raise
    trace.end(
        "model",
        span,
        status="ok",
        response=response,
        usage_reported=response.usage_metadata is not None,
    )
    if response.response_metadata.get("finish_reason") == "length":
        trace.record("model.truncated", span_id=span, reason="length")
        await emit("model_truncated", reason="length")
    await emit(
        "model_finished", summary=response.content, tool_calls=response.tool_calls
    )
    return response
