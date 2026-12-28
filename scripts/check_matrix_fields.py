"""在临时文献库中对冻结的整篇合成材料逐格核查，不发送网络请求。"""

from __future__ import annotations

import hashlib
import json
import re
import site
import sys
import tempfile
import unicodedata
from collections import Counter
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".runtime"
SAMPLE = ROOT / "scripts" / "fixtures" / "matrix_fields_v1.json"
SHA256 = "02f006bb08cb39410121292e46586eccc87f25ff67d628932be6679ea8ef461e"
site.addsitedir(str(RUNTIME / "site-packages"))
sys.path[:0] = [str(ROOT), str(RUNTIME / "site-packages")]

from papertrail.config import Settings  # noqa: E402
from papertrail.library import PaperLibrary  # noqa: E402
from papertrail.project_matrix_auto import extract_fields  # noqa: E402

Cell = dict[str, Any]
_LABEL = "目标域训练标签"
_USAGE = {"used": "是", "unused": "否"}


def _normalize(field: str, raw: Any) -> str:
    """匹配完整值，百分数与小数比例统一为百分数，绝不靠数字子串匹配。"""
    text = unicodedata.normalize("NFKC", str(raw)).strip().casefold()
    if field == "训练轮数":
        match = re.fullmatch(r"(\d+)(?:\.0+)?\s*(?:轮|epochs?)?", text)
        return str(int(match[1])) if match else text
    if field == "OA":
        match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(%?)", text)
        if match:
            number = Decimal(match[1])
            if not match[2] and number <= 1:
                number *= 100
            return str(number.normalize()) + "%"
    if field == _LABEL:
        if text in {"否", "未使用", "无", "不使用", "unused", "no", "false"}:
            return "否"
        if text in {"是", "使用", "有", "已使用", "used", "yes", "true"}:
            return "是"
    if field == "数据划分":
        text = re.sub(r"\s+", "", text)
        text = re.sub(r"^(?:数据划分[:=]?|(?:official)?split[:=]?)", "", text)
        if re.fullmatch(r"\d+%?[/：:]\d+%?", text):
            text = text.replace("/", ":").replace("%", "")
    return text


def _value(field: str, output: Cell) -> str:
    """目标列只询问是否使用，优先读结构化用法，无须额外提供标签数。"""
    if field == _LABEL and output.get("usage") in _USAGE:
        return _USAGE[output["usage"]]
    return _normalize(field, output.get("value", ""))


def _locations(
    passages: dict[str, Cell], evidence: list[Cell], full_text: str
) -> tuple[set[int], int]:
    """先逐字核对片段位置，再映射到原始行号。每篇短文必须完整回读。"""
    found = set()
    valid = 0
    for hit in evidence:
        passage = passages.get(hit.get("chunk_id"))
        start, end = hit.get("start"), hit.get("end")
        if (
            not passage
            or hit.get("paper_id") != passage["paper_id"]
            or type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= len(passage["text"])
            or passage["text"][start:end] != hit.get("quote")
        ):
            continue
        offset = full_text.index(passage["text"])
        first = full_text.count("\n", 0, offset + start) + 1
        last = full_text.count("\n", 0, offset + end - 1) + 1
        found.update(range(first, last + 1))
        valid += 1
    return found, valid


def _score(
    field: str, gold: Cell, output: Cell, passages: dict[str, Cell], full_text: str
) -> Cell:
    """区分抽取、值正确、冲突、放弃回答、误归属和证据定位。"""
    status = output.get("status", "absent")
    value = _value(field, output)
    if status == "missing" and field == _LABEL and output.get("usage") in _USAGE:
        status = "found"
    evidence = output.get("evidence", [])
    lines, valid = _locations(passages, evidence, full_text)
    expected = {_normalize(field, v) for v in gold["values"]}
    true = gold["status"]
    known = true == "known"
    asserted = status == "found"
    correct = asserted and known and value in expected
    unknown = status == "missing" and true == "unknown"
    conflict = status == "conflict" and true == "conflict"
    foreign = any(
        value == _normalize(field, v) and line in lines
        for v, line in gold.get("foreign", [])
    )
    required = set(gold["lines"])
    # 冲突必须覆盖双方，表格要求列标题与值都在。多条同义陈述任一即可。
    table = any(full_text.splitlines()[i - 1].startswith("|") for i in required)
    hit = required <= lines if conflict or table else bool(required & lines)
    anchored = hit and valid == len(evidence) and bool(evidence)
    counts = {
        "cells": 1,
        "known": known,
        "unknown": true == "unknown",
        "conflict": true == "conflict",
        "assertions": asserted,
        "correct_value": correct,
        "wrong_assertion": asserted and not correct,
        "wrong_attribution": asserted and not correct and foreign,
        "known_omitted": known and not asserted,
        "known_wrong_value": known and asserted and not correct,
        "explicit_unknown": unknown,
        "conflict_detected": conflict,
        "conflict_supported": conflict and anchored,
        "conflict_missed": true == "conflict" and not conflict,
        "false_conflict": status == "conflict" and not conflict,
        "no_output": status == "absent",
        "correct_cell": correct or conflict or unknown,
        "citations": len(evidence),
        "valid_offsets": valid,
        "value_with_gold_location": correct and anchored,
        "grounded_assertion": asserted and anchored,
    }
    return {
        "gold": gold,
        "output": output,
        "status": status,
        "normalized": value,
        "lines": sorted(lines),
        "counts": {k: int(v) for k, v in counts.items()},
    }


def _summary(records: list[Cell]) -> Cell:
    """以全部格子作分母报告状态命中率，另列已知值、断言和定位的分母。"""
    counts: Counter[str] = Counter()
    for record in records:
        counts.update(record["counts"])
    rates = {}
    for name, numerator, denominator in (
        ("precision", "correct_value", "assertions"),
        ("known_coverage", "correct_value", "known"),
        ("assertion_rate", "assertions", "cells"),
        ("cell_accuracy", "correct_cell", "cells"),
        ("unknown_recall", "explicit_unknown", "unknown"),
        ("evidence_offset_accuracy", "valid_offsets", "citations"),
        ("gold_location_given_correct", "value_with_gold_location", "correct_value"),
    ):
        total = counts[denominator]
        rates[name] = round(counts[numerator] / total, 5) if total else None
    return {"counts": dict(counts), "rates": rates}


def main() -> None:
    """拒绝变更的样本，单篇读取全文，明细仅存入本机运行目录。"""
    raw = SAMPLE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("冻结题集摘要不匹配。")
    spec = json.loads(raw)
    fields = spec["fields"]
    records = []
    with tempfile.TemporaryDirectory(dir=RUNTIME) as temp:
        root = Path(temp)
        settings = Settings(data_dir=root / "library")
        with closing(PaperLibrary(settings)) as library:
            for paper in spec["papers"]:
                text = "\n".join(paper["lines"])
                path = root / (paper["id"] + ".txt")
                path.write_bytes(text.encode())
                pid = library.ingest(path, keyword_only=True)["paper_id"]
                result = library.read_full_papers([pid])
                passages = result["matches"]
                if (
                    not result["complete_ingested_text"]
                    or len(passages) != 1
                    or passages[0]["text"] != text
                    or passages[0]["paper_id"] != pid
                ):
                    raise ValueError("短文未能按原文完整回读。")
                by_id = {p["chunk_id"]: dict(p) for p in passages}
                outputs = extract_fields(passages, list(fields))
                for field, gold in zip(fields, paper["gold"], strict=True):
                    record = _score(field, gold, outputs.get(field, {}), by_id, text)
                    records.append(dict(record, paper=paper["id"], field=field))
    source = ROOT / "papertrail" / "project_matrix_auto.py"
    summary = {
        "fixture_sha256": SHA256,
        "extractor_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "scorer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "papers": len(spec["papers"]),
        **_summary(records),
    }
    details = {
        **summary,
        "by_field": {
            name: _summary([row for row in records if row["field"] == name])
            for name in fields
        },
        "records": records,
    }
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=RUNTIME,
        prefix="matrix-fields-v1-",
        suffix=".json",
        delete=False,
    ) as out:
        json.dump(details, out, ensure_ascii=False, indent=2)
    print(json.dumps(dict(summary, report=Path(out.name).name), indent=2))


if __name__ == "__main__":
    main()
