"""验证扫描 PDF、页面图像与模型工具证据链。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
    messages_to_dict,
)

from papertrail.citations import AnswerDraft, validate_answer
from papertrail.config import ROOT, Settings
from papertrail.graph import visual_context
from papertrail.library import PaperLibrary
from papertrail.mcp_client import connect_library
from papertrail.pdf_visual import find_figures
from tests.helpers import FakeEmbedder, write_fixture_pdf


class PdfVisualTests(unittest.TestCase):
    """检查实际 OCR、页面渲染和图片引用。"""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.root = Path(self.temp.name)
        self.settings = Settings(data_dir=self.root / "data", embedding_dimensions=4)
        self.library = PaperLibrary(self.settings, FakeEmbedder())

    def tearDown(self) -> None:
        self.library.close()
        self.temp.cleanup()

    def test_scan_ocr_indexes_real_pixels(self) -> None:
        image = Image.new("RGB", (1200, 300), "white")
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 64)
        ImageDraw.Draw(image).text(
            (50, 90), "ALIGNMENT SOURCE LABELS", font=font, fill="black"
        )
        chinese_page = Image.new("RGB", (1200, 300), "white")
        chinese_font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 64)
        ImageDraw.Draw(chinese_page).text(
            (50, 90), "科学研究模型数据", font=chinese_font, fill="black"
        )
        path = self.root / "scan.pdf"
        image.save(
            path, "PDF", resolution=150.0, save_all=True, append_images=[chinese_page]
        )
        result = self.library.ingest(path)
        self.assertEqual(result["ocr_pages"], [1, 2])
        self.assertTrue(self.library.search("alignment", mode="keyword")["matches"])
        chinese = self.library.search("科学研究", mode="keyword")["matches"]
        self.assertTrue(chinese)
        self.assertEqual(chinese[0]["page"], 2)
        self.assertTrue(self.library.search("alignment", mode="dense")["matches"])

    def test_image_evidence_and_context(self) -> None:
        path = self.root / "paper.pdf"
        write_fixture_pdf(path, ["Figure 3. Alignment improves results."])
        paper = self.library.ingest(path, keyword_only=True)["paper_id"]
        self.assertEqual(self.library.list_figures(paper)["figures"][0]["page"], 1)
        passage = self.library.view_pdf_page(paper, 1)["passage"]
        self.assertTrue(
            (self.settings.data_dir / "page_images" / passage["image_file"]).is_file()
        )
        draft = AnswerDraft.model_validate(
            {
                "claims": [
                    {
                        "text": "The plot improves.",
                        "citations": [{"chunk_id": passage["chunk_id"]}],
                    }
                ]
            }
        )
        checked = validate_answer(draft, {passage["chunk_id"]: passage}, [paper])
        self.assertTrue(checked["valid"])
        import json

        state = {
            "messages": messages_to_dict(
                [
                    HumanMessage(content="看图"),
                    AIMessage(
                        content="",
                        tool_calls=[{"name": "view_pdf_page", "args": {}, "id": "x"}],
                    ),
                    ToolMessage(
                        name="view_pdf_page",
                        tool_call_id="x",
                        content=json.dumps({"passage": passage}),
                    ),
                ]
            )
        }
        blocks = visual_context(state, self.settings)[0].content
        self.assertTrue(
            blocks[1]["image_url"]["url"].startswith("data:image/png;base64,")
        )

    def test_unrecognized_figure_and_scope(self) -> None:
        self.assertEqual(find_figures("ordinary paragraph", 1), [])
        path = self.root / "paper.pdf"
        write_fixture_pdf(path, ["A page with no figures."])
        paper = self.library.ingest(path, keyword_only=True)["paper_id"]
        self.assertEqual(self.library.list_figures(paper)["figures"], [])
        with self.assertRaises(ValueError):
            self.library.view_pdf_page(paper, 2)


class PdfMcpTests(unittest.IsolatedAsyncioTestCase):
    """核对真实 MCP 子进程返回的页面来源。"""

    async def test_page_tools_over_stdio(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as temp:
            root = Path(temp)
            settings = Settings(data_dir=root / "data")
            path = root / "paper.pdf"
            write_fixture_pdf(path, ["Figure 1. A test chart."])
            library = PaperLibrary(settings)
            paper = library.ingest(path, keyword_only=True)["paper_id"]
            library.close()
            async with connect_library(settings) as client:
                names = {tool.name for tool in await client.tools()}
                self.assertTrue(
                    {"list_figures", "view_pdf_page", "read_figure", "read_full_papers"} <= names
                )
                full = await client.call("read_full_papers", {"paper_ids": [paper]})
                self.assertTrue(full["complete_ingested_text"])
                self.assertIn("test chart", str(full["matches"]).lower())
                result = await client.call(
                    "view_pdf_page", {"paper_id": paper, "page": 1}
                )
                self.assertEqual(result["passage"]["evidence_level"], "page_image")
                self.assertTrue(
                    (
                        settings.data_dir
                        / "page_images"
                        / result["passage"]["image_file"]
                    ).is_file()
                )


if __name__ == "__main__":
    unittest.main()
