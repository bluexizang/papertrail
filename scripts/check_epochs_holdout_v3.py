"""仅复核第三批公开论文输入与独立锚点，不导入产品或调用评分器。"""

from __future__ import annotations

import hashlib
import io
import json
import re
import sys
import tarfile
from pathlib import Path

if __package__:
    from . import check_epochs_holdout_v2 as v2
else:
    import check_epochs_holdout_v2 as v2

base = v2.base
source = v2.source
Row = v2.Row
FIXTURE = Path(__file__).with_name("fixtures") / "epochs_holdout_v3.json"
FROZEN = "19c2fa81778b410c1b3f0c79a35e2a3f570b91b2e44599d48ade94381142bd5c"
ORDER = "ad337870d9c4e616bd83d9637a4db9ec4d33ac9578672f4c1f1c995a5c359387"
IDS = "15515b1f6953d7c06a5ec1ea31b57d05ea547f38495f24ee93f5e13d13da2ccc"
INPUTS = "50f090cc9f057d348380f741a1b530cb9817a852db40fa79c32955f44f5dbe85"
EXTRA = re.compile(
    r"\b(?:[0-9]{1,3}(?:,[0-9]{3})+\s+epochs?|"
    r"[0-9]+\s+(?:additional|more|consecutive|unimproved)\s+epochs?|"
    r"epochs\s*(?:(?:is|to)\s+|:\s*)[0-9]+)\b",
    re.I,
)


def _digest(values: list[str]) -> str:
    """按顺序用 LF 分隔，不加末尾换行。"""
    return hashlib.sha256("\n".join(values).encode()).hexdigest()


def select() -> tuple[dict[str, list[Row]], Row]:
    """从隔离问答后的公开归档复建全序，选取第 49 至 96 名。

    Returns
    -------
    tuple
        固定的 48 份原文输入和去重、排序记录。
    """
    raw = v2.ARCHIVE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != v2.ARCHIVE_SHA256:
        raise ValueError("归档指纹变化。")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        dev = v2._papers(archive, "dev", source.SHA256, 281)
        train = v2._papers(archive, "train", v2.TRAIN_SHA256, 888)
    seen = {key for pid, paper in dev.items() for key in v2._keys(pid, paper)}
    seen.update(("id", pid) for pid in source.REVIEW)
    eligible = {}
    duplicates = 0
    for pid, paper in sorted(train.items()):
        keys = v2._keys(pid, paper)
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
    ids = order[48:96]
    previous, stats = v2.select()
    if (
        stats["order_sha256"] != ORDER
        or len(order) != 170
        or _digest(order) != ORDER
        or list(previous) != order[:48]
        or set(previous).intersection(ids)
        or len(ids) != 48
        or _digest(ids) != IDS
        or _digest([pid + " " + base.fingerprint(eligible[pid]) for pid in ids])
        != INPUTS
    ):
        raise ValueError("候选次序、前批隔离或本批原文输入变化。")
    return {pid: eligible[pid] for pid in ids}, {
        **stats,
        "duplicates": duplicates,
        "ranks": [49, 96],
        "ids_sha256": IDS,
        "inputs_sha256": INPUTS,
    }


def anchors(parts: list[Row]) -> list[Row]:
    """保留 v2 原有次序，末尾附加正文中千分位、倒装及带修饰语的证据。"""
    result = v2.anchors(parts)
    for part in parts:
        if "/figures_and_tables/" in part["chunk_id"]:
            continue
        for match in EXTRA.finditer(part["text"]):
            result.append(
                {
                    "chunk_id": part["chunk_id"],
                    "span": list(match.span()),
                    "number": int(re.sub(r"[^0-9]", "", match[0])),
                    "paragraph_sha256": hashlib.sha256(
                        part["text"].encode()
                    ).hexdigest(),
                }
            )
    return result


def verify() -> tuple[list[Row], dict[str, list[Row]]]:
    """核对本批冻结文件和逐个字符区间，返回可供独立评分的输入。"""
    raw = FIXTURE.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != FROZEN:
        raise ValueError("独立判读文件指纹不符。")
    fixture = json.loads(raw)
    cohort, stats = select()
    rows = fixture["rows"]
    if (
        fixture["version"] != 3
        or fixture["selection"] != stats
        or fixture["source_sha256"] != v2.TRAIN_SHA256
        or fixture["archive_sha256"] != v2.ARCHIVE_SHA256
        or [r["paper_id"] for r in rows] != list(cohort)
    ):
        raise ValueError("语料或论文顺序不符。")
    for row in rows:
        parts = cohort[row["paper_id"]]
        refs = anchors(parts)
        accepted, expected = row["accepted"], row["expected"]
        if (
            row["passages_sha256"] != base.fingerprint(parts)
            or row["anchors"] != refs
            or not row["reason"].strip()
            or (row["category"] == "fixed") != (expected is not None)
            or bool(accepted) != (expected is not None)
            or (expected is not None and (type(expected) is not int or expected < 1))
            or accepted != sorted(set(accepted))
            or any(
                type(i) is not int
                or not 0 <= i < len(refs)
                or refs[i]["number"] != expected
                for i in accepted
            )
        ):
            raise ValueError("判读、片段或锚点不符。")
        chunks = {p["chunk_id"]: p["text"] for p in parts}
        for ref in refs:
            start, end = ref["span"]
            text = chunks[ref["chunk_id"]]
            quote = text[start:end]
            if not 0 <= start < end <= len(text):
                raise ValueError("字符区间越界。")
            word = v2.WORD_MENTION.fullmatch(quote)
            if word:
                number = v2.WORDS.index(word[1].lower()) + 1
            elif source.MENTION.fullmatch(quote) or EXTRA.fullmatch(quote):
                number = int(re.sub(r"[^0-9]", "", quote))
            else:
                raise ValueError("原文回切失败。")
            if number != ref["number"]:
                raise ValueError("锚点数值不符。")
    return rows, cohort


if __name__ == "__main__":
    if Path(sys.executable).resolve() != source.PYTHON.resolve():
        raise SystemExit("请使用指定解释器。")
    checked, _ = verify()
    print(
        json.dumps(
            {
                "papers": len(checked),
                "fixture_sha256_lf": FROZEN,
                "ids_sha256": IDS,
                "inputs_sha256": INPUTS,
            }
        )
    )
