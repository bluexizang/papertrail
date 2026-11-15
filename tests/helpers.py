"""提供显式标注的合成 PDF 和云端接口替身。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject


def write_fixture_pdf(
    path: Path, pages: list[str], title: str = "Synthetic test paper"
) -> None:
    """生成带真实 PDF 文本流的测试文件，不伪装为科研论文。"""
    writer = PdfWriter()
    writer.add_metadata({"/Title": title})
    for text in pages:
        page = writer.add_blank_page(width=600, height=800)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
            }
        )
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 10 Tf 40 750 Td ({escaped}) Tj ET".encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    with path.open("wb") as output:
        writer.write(output)
    writer.close()


class FakeEmbedder:
    """只用于验证缓存、形状和索引的确定性向量替身。"""

    def __init__(self) -> None:
        self.document_calls = 0

    def embed_query(self, text: str) -> list[float]:
        """按测试关键词返回四维向量，不代表真实语义能力。"""
        if "alignment" in text.lower():
            return [1.0, 0.0, 0.0, 0.0]
        if "supervision" in text.lower():
            return [0.0, 1.0, 0.0, 0.0]
        return [0.0, 0.0, 1.0, 0.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """记录调用次数，供缓存复用验证。"""
        self.document_calls += 1
        return [self.embed_query(text) for text in texts]


class ReplayModel:
    """回放可核对的工具请求及 JSON 回答，不调用网络。"""

    def __init__(
        self,
        repeat_tools: bool = False,
        fail_report_once: bool = False,
        invalid_reports: int = 0,
    ) -> None:
        self.calls = 0
        self.report_calls = 0
        self.repeat_tools = repeat_tools
        self.fail_report_once = fail_report_once
        self.invalid_reports = invalid_reports

    def bind_tools(self, tools: list) -> Any:
        """返回研究节点回放器。"""
        return ReplayRunnable(self, "research")

    def bind(self, **kwargs: Any) -> Any:
        """返回报告节点回放器。"""
        return ReplayRunnable(self, "report")


class ReplayRunnable:
    """隔离研究与报告两个绑定，模拟 LangChain Runnable。"""

    def __init__(self, model: ReplayModel, mode: str) -> None:
        self.model = model
        self.mode = mode

    async def ainvoke(self, messages: list) -> AIMessage:
        """根据已检索的真实测试片段产生受控回放消息。"""
        if self.mode == "research":
            self.model.calls += 1
            context = json.loads(messages[1].content)
            evidence = context["retrieved_evidence"]
            if self.model.repeat_tools:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_passages",
                            "args": {"query": "alignment"},
                            "id": f"search-{self.model.calls}",
                            "type": "tool_call",
                        }
                    ],
                )
            if self.model.calls == 1 and evidence:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "read_passage",
                            "args": {"chunk_id": evidence[0]["chunk_id"]},
                            "id": "read-1",
                            "type": "tool_call",
                        }
                    ],
                )
            return AIMessage(content="已取得足够的测试原文。")
        self.model.report_calls += 1
        if self.model.fail_report_once and self.model.report_calls == 1:
            raise ConnectionError("合成的网络中断，用于检查点恢复测试")
        context = json.loads(messages[-1].content)
        passage = context["evidence"][0]
        return AIMessage(
            content=json.dumps(
                {
                    "claims": [
                        {
                            "text": "测试资料描述了其方法设置。",
                            "citations": [
                                {
                                    "chunk_id": passage["chunk_id"],
                                    "quote": (
                                        "x" * 501
                                        if self.model.report_calls
                                        <= self.model.invalid_reports
                                        else passage["text"][:120]
                                    ),
                                }
                            ],
                        }
                    ],
                    "limitations": ["此回答来自离线回放，不是真实模型实验。"],
                },
                ensure_ascii=False,
            )
        )
