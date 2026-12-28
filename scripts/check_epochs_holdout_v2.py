"""离线复核 QASPER train 新留出语料和冻结锚点，默认不加载产品。"""

from __future__ import annotations

import hashlib
import io
import json
import re
import sys
import tarfile
import unicodedata
from collections import Counter
from pathlib import Path

if __package__:
    from . import check_epochs_holdout as base
else:
    import check_epochs_holdout as base

source = base.source
Row = base.Row
ARCHIVE = source.SOURCE.with_name("train-dev-v0.3.tgz")
ARCHIVE_SHA256 = "a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a"
TRAIN_SHA256 = "9458bfe76074a8fa8d1685af02bcc73537aa6d338ad20591dfaff1946bc88bf4"
FIXTURE = Path(__file__).with_name("fixtures") / "epochs_holdout_v2.json"
FROZEN = "4851f0eaadcde08932ade70b5db0b1771cb3f7a4b826aae4eee33f9d5fd14e8b"
SIZE = 48


def _papers(
    archive: tarfile.TarFile, split: str, sha: str, count: int
) -> dict[str, Row]:
    """按已知归档布局在解码前跳过整段问答，只保留论文资料。"""
    member = archive.getmember(f"qasper-{split}-v0.3.json")
    if not member.isfile() or not 0 < member.size <= 32_000_000:
        raise ValueError("语料成员类型或大小异常。")
    stream = archive.extractfile(member)
    if stream is None:
        raise ValueError("无法读取语料。")
    with stream:
        raw = stream.read()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("语料成员校验失败。")
    body, removed = re.subn(
        rb'^    "qas":.*?(?=^    "figures_and_tables":)', b"", raw, flags=re.M | re.S
    )
    if removed != count or b'"qas":' in body:
        raise ValueError("问答字段隔离失败。")
    papers = json.loads(body)
    keys = {"title", "abstract", "full_text", "figures_and_tables"}
    if len(papers) != count or any(set(paper) != keys for paper in papers.values()):
        raise ValueError("语料布局变化。")
    return papers


def _keys(pid: str, paper: Row) -> set[tuple[str, str]]:
    """按编号、标题、摘要或完整正文相同识别重复记录。"""
    keys = {("id", re.sub(r"v\d+$", "", pid))}
    body = "".join(p for s in paper["full_text"] for p in s["paragraphs"] if p)
    for field, text in (
        ("title", paper["title"]),
        ("abstract", paper["abstract"]),
        ("body", body),
    ):
        normalized = unicodedata.normalize("NFKC", text or "").casefold()
        value = "".join(ch for ch in normalized if ch.isalnum())
        if value:
            keys.add((field, hashlib.sha256(value.encode()).hexdigest()))
    return keys


def select() -> tuple[dict[str, list[Row]], Row]:
    """复建预选顺序，过滤所有开发论文和重复文献。

    Returns
    -------
    tuple
        按固定顺序排列的留出输入与抽样统计。
    """
    raw = ARCHIVE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("QASPER 归档校验失败。")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        dev = _papers(archive, "dev", source.SHA256, 281)
        train = _papers(archive, "train", TRAIN_SHA256, 888)
    seen = {key for pid, paper in dev.items() for key in _keys(pid, paper)}
    seen.update(("id", pid) for pid in source.REVIEW)
    eligible = {}
    duplicates = 0
    for pid, paper in sorted(train.items()):
        keys = _keys(pid, paper)
        duplicate = bool(keys & seen)
        seen.update(keys)
        if duplicate:
            duplicates += 1
            continue
        parts = source.passages(pid, paper)
        if base.mentions(parts):
            eligible[pid] = parts
    order = sorted(
        eligible,
        key=lambda pid: (
            hashlib.sha256(f"epochs-holdout-v2/{pid}".encode()).digest(),
            pid,
        ),
    )
    if len(order) < SIZE:
        raise ValueError("候选语料不足。")
    return {pid: eligible[pid] for pid in order[:SIZE]}, {
        "dev": len(dev),
        "train": len(train),
        "duplicates": duplicates,
        "eligible": len(order),
        "selected": SIZE,
        "order_sha256": hashlib.sha256("\n".join(order).encode()).hexdigest(),
    }


WORDS = "one two three four five six seven eight nine ten eleven twelve".split()
WORD_MENTION = re.compile(r"\b(" + "|".join(WORDS) + r")\s+epochs?\b", re.I)


def anchors(parts: list[Row]) -> list[Row]:
    """保留旧版数字锚点次序，末尾另附英文数词证据。"""
    result = base.mentions(parts)
    for part in parts:
        if "/figures_and_tables/" in part["chunk_id"]:
            continue
        for match in WORD_MENTION.finditer(part["text"]):
            result.append(
                {
                    "chunk_id": part["chunk_id"],
                    "span": list(match.span()),
                    "number": WORDS.index(match[1].lower()) + 1,
                    "paragraph_sha256": hashlib.sha256(
                        part["text"].encode()
                    ).hexdigest(),
                }
            )
    return result


def verify() -> tuple[list[Row], dict[str, list[Row]]]:
    """重建输入，核对冻结次序与字符锚点。

    Returns
    -------
    tuple
        与原版独立评分函数兼容的行和原始论文片段。
    """
    raw = FIXTURE.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != FROZEN:
        raise ValueError("留出集指纹变化。")
    fixture = json.loads(raw)
    cohort, stats = select()
    rows = fixture["rows"]
    if (
        fixture["version"] != 2
        or fixture["selection"] != stats
        or fixture["source_sha256"] != TRAIN_SHA256
        or fixture["archive_sha256"] != ARCHIVE_SHA256
        or [r["paper_id"] for r in rows] != list(cohort)
    ):
        raise ValueError("语料或留出顺序变化。")
    for row in rows:
        pid = row["paper_id"]
        parts = cohort[pid]
        refs = anchors(parts)
        indices = row["accepted"]
        expected = row["expected"]
        if (
            row["passages_sha256"] != base.fingerprint(parts)
            or row["anchors"] != refs
            or (row["category"] == "fixed") != (expected is not None)
            or bool(indices) != (expected is not None)
            or (expected is not None and (type(expected) is not int or expected < 1))
            or any(type(i) is not int or not 0 <= i < len(refs) for i in indices)
            or indices != sorted(set(indices))
            or any(refs[i]["number"] != expected for i in indices)
            or not row["reason"].strip()
        ):
            raise ValueError(f"{pid} 标注或输入不匹配。")
        chunks = {part["chunk_id"]: part["text"] for part in parts}
        for ref in refs:
            start, end = ref["span"]
            text = chunks[ref["chunk_id"]]
            quote = text[start:end]
            if not (0 <= start < end <= len(text)) or not (
                source.MENTION.fullmatch(quote) or WORD_MENTION.fullmatch(quote)
            ):
                raise ValueError(f"{pid} 原文回切失败。")
            token = quote.split()[0].lower()
            number = int(token) if token.isdigit() else WORDS.index(token) + 1
            if number != ref["number"]:
                raise ValueError(f"{pid} 数值回切失败。")
    return rows, cohort


def main() -> None:
    """仅显示语料验证摘要，评分需由外部独立调用。"""
    if Path(sys.executable).resolve() != source.PYTHON.resolve():
        raise SystemExit("请使用项目规定的 yolov8 解释器。")
    rows, cohort = verify()
    print(
        json.dumps(
            {
                "fixture_sha256_lf": FROZEN,
                "papers": len(rows),
                "anchors": sum(len(r["anchors"]) for r in rows),
                "numeric_anchors": sum(
                    len(base.mentions(parts)) for parts in cohort.values()
                ),
                "categories": Counter(r["category"] for r in rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
