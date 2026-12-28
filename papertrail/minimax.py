"""通过官方OpenAI兼容接口接入MiniMax，保留交错思考与工具回执。"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI

from papertrail.config import Settings


class PaperTrailMiniMax(ChatOpenAI):
    """补回通用OpenAI适配器未保留的MiniMax推理字段。"""

    def _get_request_payload(
        self, input_: LanguageModelInput, *, stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """工具多轮中回传原始reasoning_content，不拼接到用户正文。"""
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        messages = self._convert_input(input_).to_messages()
        for original, wire in zip(messages, payload["messages"], strict=True):
            if isinstance(original, AIMessage):
                reasoning = original.additional_kwargs.get("reasoning_content")
                if isinstance(reasoning, str):
                    wire["reasoning_content"] = reasoning
        return payload

    def _create_chat_result(
        self, response: Any, generation_info: dict[str, Any] | None = None,
    ) -> ChatResult:
        """保留非流式响应中的思考与真实供应方标识。"""
        result = super()._create_chat_result(response, generation_info)
        raw = response if isinstance(response, dict) else response.model_dump()
        for generation, choice in zip(result.generations, raw.get("choices", [])):
            generation.message.response_metadata["model_provider"] = "minimax"
            reasoning = choice.get("message", {}).get("reasoning_content")
            if isinstance(reasoning, str):
                generation.message.additional_kwargs["reasoning_content"] = reasoning
        return result

    def _convert_chunk_to_generation_chunk(
        self, chunk: dict[str, Any], default_chunk_class: type,
        base_generation_info: dict[str, Any] | None,
    ) -> ChatGenerationChunk | None:
        """沿用LangChain的工具参数拼接和usage解析，补回思考增量。"""
        result = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info,
        )
        if result:
            result.message.response_metadata["model_provider"] = "minimax"
            choices = chunk.get("choices", [])
            if choices:
                reasoning = choices[0].get("delta", {}).get("reasoning_content")
                if isinstance(reasoning, str):
                    result.message.additional_kwargs["reasoning_content"] = reasoning
        return result


def create_minimax_model(
    settings: Settings, api_key: str, model: str = "MiniMax-M4",
    base_url: str = "https://api.minimax.cn/v1", effort: str = "max",
) -> PaperTrailMiniMax:
    """阻止旧 MiniMax 入口发起请求；当前模型策略只允许 Flash。

    Parameters
    ----------
    settings : Settings
        沿用的输出上限和请求超时。
    api_key : str
        从本机环境读取的密钥，不写入实验配置。
    """
    raise ValueError("当前项目运行与评测只允许 deepseek-flash，MiniMax 调用已停用。")
