"""聊天模型适配及有界流式调用。"""

from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable

from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, message_chunk_to_message
from langchain_deepseek import ChatDeepSeek

from papertrail.config import Settings, require_flash_model
from papertrail.minimax import PaperTrailMiniMax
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
    require_flash_model(settings.deepseek_model)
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
    *,
    before_dispatch: Callable[[], None] | None = None,
    on_usage: Callable[[dict[str, Any]], None] | None = None,
) -> AIMessage:
    """记录实际模型输入输出，发布公开文本流并执行超时。

    Parameters
    ----------
    before_dispatch
        在超时保护内、调用模型前同步复核权限并记账。失败时停止派发。
    on_usage
        完整响应报告用量时同步记录，先于末尾进度通知和工具参数校验。

    Returns
    -------
    AIMessage
        服务返回的消息及工具提议。
    """
    base = getattr(runnable, "bound", runnable)
    require_flash_model(settings.deepseek_model)
    if isinstance(base, PaperTrailMiniMax):
        raise ValueError(
            "当前项目运行与评测只允许 deepseek-flash，MiniMax 调用已停用。"
        )
    if isinstance(base, ChatDeepSeek):
        require_flash_model(base.model_name)
    parameters: dict[str, Any] = {}
    if isinstance(base, (ChatDeepSeek, PaperTrailMiniMax)):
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

    def report_usage(message: AIMessage | None) -> None:
        """只记录完整响应中的显式用量，不推算断流前的部分用量。"""
        if message is not None and message.usage_metadata is not None and on_usage:
            on_usage(message.usage_metadata)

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
            report_usage(combined)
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

    async def dispatch() -> AIMessage:
        """在实际运行请求的协程里检查，避免等待调度期间沿用旧授权。"""
        streaming = hasattr(runnable, "astream")
        if before_dispatch is not None:
            before_dispatch()
        if streaming:
            return await stream()
        result = await runnable.ainvoke(messages)
        if isinstance(result, AIMessage):
            report_usage(result)
        return result

    try:
        await emit("model_started")
        response = await asyncio.wait_for(
            dispatch(), timeout=settings.request_timeout + 5
        )
        if not isinstance(response, AIMessage):
            raise TypeError("模型需要返回 AIMessage。")
        if (
            response.invalid_tool_calls
            and response.response_metadata.get("finish_reason") != "length"
        ):
            trace.record("model.invalid_tool_calls", response=response)
            raise ValueError(
                "模型工具参数 JSON 无效；原始返回已保存，未执行损坏的工具请求。"
            )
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
