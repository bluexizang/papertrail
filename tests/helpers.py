"""提供显式标注的合成 PDF 和云端接口替身。"""

from __future__ import annotations

from pathlib import Path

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
