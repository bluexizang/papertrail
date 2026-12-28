"""论文解析、切分、词法分词、排序融合与位置格式化等纯逻辑。"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from papertrail.pdf_visual import recognize_page

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    paper_id TEXT PRIMARY KEY, title TEXT NOT NULL, filename TEXT NOT NULL,
    page_count INTEGER NOT NULL, parser_version TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS passages (
    chunk_id TEXT PRIMARY KEY, paper_id TEXT NOT NULL REFERENCES papers(paper_id),
    page INTEGER NOT NULL, text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS passages_by_paper ON passages(paper_id, page, chunk_id);
CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING fts5(chunk_id UNINDEXED, tokens);
CREATE TABLE IF NOT EXISTS embedding_cache (
    profile TEXT NOT NULL, text_hash TEXT NOT NULL, vector TEXT NOT NULL,
    PRIMARY KEY(profile, text_hash)
);
CREATE TABLE IF NOT EXISTS passage_hashes (
    chunk_id TEXT PRIMARY KEY, paper_id TEXT NOT NULL, text_hash TEXT
);
CREATE INDEX IF NOT EXISTS hashes_by_paper ON passage_hashes(paper_id, text_hash);
CREATE INDEX IF NOT EXISTS hashes_by_text ON passage_hashes(text_hash);
CREATE TABLE IF NOT EXISTS vector_revision (
    id INTEGER PRIMARY KEY CHECK(id=1), stamp TEXT NOT NULL
);
INSERT OR IGNORE INTO vector_revision VALUES (1, hex(randomblob(16)));
CREATE TRIGGER IF NOT EXISTS track_new_passage AFTER INSERT ON passages BEGIN
    INSERT OR REPLACE INTO passage_hashes VALUES (NEW.chunk_id, NEW.paper_id, NULL);
    UPDATE vector_revision SET stamp=hex(randomblob(16));
END;
CREATE TRIGGER IF NOT EXISTS track_removed_passage AFTER DELETE ON passages BEGIN
    DELETE FROM passage_hashes WHERE chunk_id=OLD.chunk_id;
    UPDATE vector_revision SET stamp=hex(randomblob(16));
END;
CREATE TRIGGER IF NOT EXISTS track_edited_passage AFTER UPDATE ON passages BEGIN
    DELETE FROM passage_hashes WHERE chunk_id=OLD.chunk_id;
    INSERT OR REPLACE INTO passage_hashes VALUES (NEW.chunk_id, NEW.paper_id, NULL);
    UPDATE vector_revision SET stamp=hex(randomblob(16));
END;
"""
# 仅关联正文的向量变化才使派生索引失效，普通查询缓存不触发重建。
for _event, _condition in (
    ("INSERT", "text_hash=NEW.text_hash"),
    ("DELETE", "text_hash=OLD.text_hash"),
    ("UPDATE", "text_hash IN (OLD.text_hash,NEW.text_hash)"),
):
    SCHEMA += f"""
    CREATE TRIGGER IF NOT EXISTS track_embedding_{_event}
    AFTER {_event} ON embedding_cache
    WHEN EXISTS (SELECT 1 FROM passage_hashes WHERE {_condition}) BEGIN
        UPDATE vector_revision SET stamp=hex(randomblob(16));
    END;
    """


def lexical_tokens(text: str) -> list[str]:
    """产生英文词与中文二元词，供 FTS5 索引及查询共用。"""
    tokens = re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", text.lower())
    for sequence in re.findall(r"[\u4e00-\u9fff]+", text):
        tokens.extend(
            sequence[index : index + 2] for index in range(max(1, len(sequence) - 1))
        )
    return tokens


def reciprocal_rank_fusion_scores(rankings: list[list[str]]) -> dict[str, float]:
    r"""计算 :math:`s(d)=\sum_r(60+rank_r(d))^{-1}` 融合得分字典。"""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(dict.fromkeys(ranking), start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (60 + rank)
    return scores


def reciprocal_rank_fusion(rankings: list[list[str]], limit: int) -> list[str]:
    r"""使用 :math:`s(d)=\sum_r(60+rank_r(d))^{-1}` 融合排名并返回前 ``limit`` 项。"""
    scores = reciprocal_rank_fusion_scores(rankings)
    return sorted(scores, key=lambda key: (-scores[key], key))[:limit]


def format_passage_location(passage: dict[str, Any]) -> dict[str, Any]:
    """为按行号切分的纯文本片段补齐来源类型与人类可读位置。"""
    chunk_id = str(passage.get("chunk_id", ""))
    if ":l" in chunk_id:
        bounds = re.search(r":l(\d+)-(\d+):", chunk_id)
        passage.update(page=None, source_type="text", evidence_level="fulltext")
        if bounds:
            passage["location"] = f"第 {int(bounds[1])}–{int(bounds[2])} 行"
    return passage


def clean_paper_title(title: str | None, fallback: str) -> str:
    """规范化论文标题空白并截断至 300 字符。"""
    return re.sub(r"\s+", " ", title or "").strip()[:300] or fallback


def parse_pdf_document(
    path: Path,
    paper_id: str,
    title: str | None = None,
    fallback_title: str | None = None,
) -> dict[str, Any]:
    """解析 PDF 页面、按条件执行 OCR 并切分为可索引片段。

    Returns
    -------
    dict[str, Any]
        包含标题、页数、片段列表与空页/OCR 页报告的解析结果。
    """
    reader = PdfReader(path)
    if reader.is_encrypted:
        raise ValueError("不支持加密 PDF，请先提供可正常读取的版本。")
    if len(reader.pages) > 500:
        raise ValueError("第一版限制单篇 PDF 不超过 500 页。")
    metadata = reader.metadata
    resolved_title = title or (
        str(metadata.title) if metadata and metadata.title else None
    )
    resolved_title = clean_paper_title(
        resolved_title or fallback_title or path.stem, path.stem
    )
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1800,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", "。", " ", ""],
    )
    passages: list[dict[str, Any]] = []
    empty_pages: list[int] = []
    ocr_pages: list[int] = []
    ocr_empty_pages: list[int] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (
            (page.extract_text(extraction_mode="layout") or "")
            .replace("\x00", " ")
            .strip()
        )
        if len(re.sub(r"\s+", "", text)) < 40 and len(page.images):
            recognized = recognize_page(path, page_number).strip()
            if recognized:
                text = "\n".join(part for part in (text, recognized) if part)
                ocr_pages.append(page_number)
            else:
                ocr_empty_pages.append(page_number)
        if not text:
            empty_pages.append(page_number)
        for ordinal, chunk in enumerate(splitter.split_text(text)):
            passages.append(
                {
                    "chunk_id": f"{paper_id}:p{page_number:04d}:c{ordinal:04d}",
                    "paper_id": paper_id,
                    "page": page_number,
                    "text": chunk,
                }
            )
    if not passages:
        raise ValueError("PDF 未提取或识别出文本，请检查文档内容。")
    return {
        "title": resolved_title,
        "page_count": len(reader.pages),
        "parser_version": "pypdf-layout-v2",
        "passages": passages,
        "empty_pages": empty_pages,
        "ocr_pages": ocr_pages,
        "ocr_empty_pages": ocr_empty_pages,
    }


def parse_text_document(
    path: Path,
    content: bytes,
    identifier: str,
    title: str | None = None,
    fallback_title: str | None = None,
) -> dict[str, Any]:
    """按原始行号解析并切分 UTF-8/GB18030 纯文本或 Markdown 文件。"""
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("gb18030")
    if "\x00" in text or not text.strip():
        raise ValueError("文本为空或包含不支持的二进制内容。")
    lines = text.splitlines()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1800, chunk_overlap=200)
    passages = []
    for start in range(0, len(lines), 40):
        end = min(start + 40, len(lines))
        for ordinal, part in enumerate(
            splitter.split_text("\n".join(lines[start:end]))
        ):
            passages.append(
                {
                    "chunk_id": (
                        f"{identifier}:l{start + 1:06d}-{end:06d}:c{ordinal:04d}"
                    ),
                    "paper_id": identifier,
                    "page": 0,
                    "text": part,
                }
            )
    return {
        "title": (title or fallback_title or path.stem).strip()[:300],
        "passages": passages,
        "parser_version": "text-lines-v1",
    }


def text_sha256(text: str) -> str:
    """计算片段或查询文本的内容哈希，用于向量缓存键。"""
    return hashlib.sha256(text.encode()).hexdigest()
