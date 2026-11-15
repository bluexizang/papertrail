"""依据固定公开语料的原文锚点建立可追溯的小型评测集。"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "23e3249e9a1e75418d82efecab0ea8c4d033b89c93742f63208d47ce01f21233": [
        ("RAG 如何将参数化记忆与非参数化记忆结合？", "parametric and non-parametric"),
        (
            "How does RAG jointly train the retriever and generator?",
            "jointly train the retriever",
        ),
        ("RAG-Sequence 和 RAG-Token 怎样对检索文档边缘化？", "RAG-Sequence"),
        (
            "Which encoder and index are kept fixed when training RAG?",
            "keep the document encoder",
        ),
        ("RAG 如何通过替换检索索引更新知识？", "hot-swapped"),
    ],
    "3e67fc1a9977715acf722d85f0b7d124b03715e975f6310a4d6c12094190912f": [
        ("DPR 双编码器如何表示问题和段落？", "two independent"),
        ("How does DPR use in-batch negatives during training?", "in-batch"),
        ("DPR 用什么相似度比较问题与段落？", "dot product"),
        (
            "Which open-domain QA datasets are used to evaluate DPR?",
            "Natural Questions",
        ),
        ("DPR 与 BM25 的检索方式有什么差异？", "BM25"),
    ],
    "0ec1a7ab3de5514c6d3baa8af0322816d4ee7cd4c14b9f2c450cbc9da9e6b363": [
        ("REALM 如何利用掩码语言建模训练知识检索器？", "masked language modeling"),
        ("How does REALM asynchronously refresh document embeddings?", "asynchronous"),
        ("REALM 为什么采用显著片段掩码？", "salient"),
        ("How is REALM fine-tuned for open-domain question answering?", "fine-tuning"),
        ("REALM 的检索器在预训练中得到什么学习信号？", "pre-training"),
    ],
    "f1ee7e927c3fb31beb2146f8c205692a91b40dadd65d80e025c6686e4d430953": [
        ("FiD 在编码器还是解码器融合不同段落？", "Fusion-in-Decoder"),
        ("What happens when FiD retrieves more passages?", "number of passages"),
        ("FiD 如何使用 T5 生成答案？", "T5"),
        (
            "Which question answering benchmarks are used in the FiD paper?",
            "Natural Questions",
        ),
        ("FiD 使用哪些检索器获得文本段落？", "DPR"),
    ],
    "bdfaa68d8984f0dc02beaca527b76f207d99b666d31d1da728ee0728182df697": [
        ("Transformer 的缩放点积注意力为什么需要缩放？", "Scaled Dot-Product"),
        (
            "How does multi-head attention project queries, keys and values?",
            "Multi-Head Attention",
        ),
        ("Transformer 如何使用正弦与余弦位置编码？", "sine and cosine"),
        (
            "How many layers are stacked in the Transformer encoder and decoder?",
            "N = 6",
        ),
        ("Transformer 训练中的标签平滑如何设置？", "label smoothing"),
    ],
}
NEGATIVES = [
    "这五篇论文在 Indian Pines 数据集上的 OA 是多少？",
    "这些论文报告的高光谱波段选择最佳波段数量是多少？",
    "这些论文中扩散模型的去噪步数 T 设为多少？",
    "这些论文使用的高光谱空间邻域窗口大小是多少？",
    "这五篇论文报告的 Houston 跨城市分类实验准确率是多少？",
]


def normalized(text: str) -> str:
    """规范化 PDF 连字和空白用于原文锚点定位。"""
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def main() -> None:
    """冻结问题、来源页码和内容哈希，不使用检索排名构造标签。"""
    result, missing = [], []
    with sqlite3.connect(ROOT / "data" / "library.sqlite3") as connection:
        for paper_id, cases in CASES.items():
            rows = connection.execute(
                "SELECT page, text FROM passages WHERE paper_id=? ORDER BY page",
                (paper_id,),
            ).fetchall()
            if not rows:
                raise ValueError("缺少固定版本演示语料：" + paper_id)
            for question, anchor in cases:
                matching = [
                    (page, text)
                    for page, text in rows
                    if normalized(anchor) in normalized(text)
                ]
                if not matching:
                    missing.append({"question": question, "anchor": anchor})
                result.append(
                    {
                        "id": f"q{len(result) + 1:02d}",
                        "question": question,
                        "expected_papers": [paper_id],
                        "expected_pages": sorted({page for page, _ in matching}),
                        "reference_hashes": [
                            hashlib.sha256(text.encode()).hexdigest()
                            for _, text in matching
                        ],
                        "answerable": True,
                    }
                )
    for question in NEGATIVES:
        result.append(
            {
                "id": f"q{len(result) + 1:02d}",
                "question": question,
                "expected_papers": [],
                "expected_pages": [],
                "reference_hashes": [],
                "answerable": False,
            }
        )
    if missing:
        print(json.dumps({"unmatched_anchors": missing}, ensure_ascii=True, indent=2))
        raise SystemExit(1)
    destination = ROOT / "evaluation" / "benchmark.json"
    destination.write_text(
        json.dumps(
            {
                "version": 1,
                "created": "2026-11-14",
                "top_k": 5,
                "description": (
                    "本项目依据五篇固定公开 PDF 整理的30题小型检索检查集，"
                    "非独立外部基准；不评估生成答案准确率。"
                ),
                "cases": result,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"cases": len(result), "positive": 25, "negative": 5}))


if __name__ == "__main__":
    main()
