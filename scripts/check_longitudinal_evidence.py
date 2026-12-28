"""只读指纹锁定的本地原始追问和三份脱敏材料，复算五项短答指标和两组独立诊断。"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

Row = dict[str, Any]
DOCS = Path(__file__).resolve().parents[1] / "docs"
OUTPUT = DOCS / "工程质量/长期记忆五项复算_20261228.json"
FOLLOWUP = "结构化记忆追问_20261227.json"
PRIVATE_INPUT = DOCS.parent / ".runtime" / "private-evidence" / FOLLOWUP
FILES = {
    "工程质量/本机短答实测_20261227.json": (
        "7adb67e31a5c50c24a4ffccec1bc57492011c5e660014b58c1a4fc3ef7fe7b32"
    ),
    "工程质量/Flash同题对照_20261227.json": (
        "071927cc3afd54cce092e7e22bbaacc15e8fe40c727216c14195c381b602a655"
    ),
    FOLLOWUP: ("ff1a654eeab8ac37e775cb28c842d38a19eb88607ddbd3070e38be387e68a43e"),
    "求职学习/记忆授权实录.json": (
        "e161d8963856ae17351de6423a25333140855f58170416404f4e74f703217ed0"
    ),
}
GROUPS = {
    "constraint": ("constraint",),
    "stale": ("stale",),
    "correction": ("correction",),
    "reuse": ("reuse",),
    "update": ("changed", "stable"),
}
IDS = [f"{p}-{t}" for p in "AB" for group in GROUPS.values() for t in group]


def _unique(pairs: list[tuple[str, Any]]) -> Row:
    """拒绝重复字段或题号被静默覆盖。"""
    if len(dict(pairs)) != len(pairs):
        raise ValueError("发现重复键")
    return dict(pairs)


def read_inputs(*, include_original: bool = True) -> list[Any]:
    """仅加载白名单文件，统一换行后核对与提交快照一致的摘要。"""
    inputs = []
    missing = []
    for name, digest in FILES.items():
        if not include_original and name == FOLLOWUP:
            continue
        path = PRIVATE_INPUT if name == FOLLOWUP else DOCS / name
        try:
            content = path.read_bytes()
        except FileNotFoundError:
            missing.append(str(path))
            continue
        raw = content.replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"输入快照变化，请复核后另行比较：{name}")
        inputs.append(json.loads(raw, object_pairs_hook=_unique))
    if missing:
        raise FileNotFoundError(
            "缺少原始复算材料，公开评分不能替代原文：" + "、".join(missing)
        )
    return inputs


def _local(items: Row) -> Row:
    """解码本机逐题布尔标记；无原始回答，不能重新判分。"""
    result = {}
    for key, item in items.items():
        flags = set(item["flags"])
        valid = "valid" in flags
        exact = "exact" in flags
        if valid and item["done_reason"] != "stop":
            raise ValueError(f"{key} 结束原因与格式不符")
        if exact != (valid and {"source_match", "answer_match"} <= flags):
            raise ValueError(f"{key} 联合判据不一致")
        result[key] = {
            "valid": valid,
            "exact": exact,
            "old": ("old_answer" in flags) if valid else None,
        }
    return result


def _flash(items: Row, prefix: str = "") -> Row:
    """Flash 未保存旧值标记，仅在正确答案必然排除旧数字时反推。"""
    result = {}
    for key, row in items.items():
        valid = row["flash"][prefix + "valid"]
        exact = row["flash"][prefix + "exact"]
        if type(valid) is not bool or type(exact) is not bool or (exact and not valid):
            raise ValueError(f"{key} 格式与联合判据不一致")
        result[key] = {"valid": valid, "exact": exact, "old": False if exact else None}
    return result


def metrics(items: Row) -> Row:
    """按事前协议复算短答代理指标。

    Parameters
    ----------
    items : dict
        题号映射到格式、双字段命中和可判定的旧数字重复标记。

    Returns
    -------
    dict
        每项列出原题号及分母。缺回执不计算比例，负向项另要求
        每份回执格式有效且可判断旧值，避免把未知写成零。
    """
    if set(items) - set(IDS):
        raise ValueError("出现协议外题号")
    report = {}
    for name, types in GROUPS.items():
        keys = [k for k in IDS if k.split("-")[1] in types]
        missing = [k for k in keys if k not in items]
        invalid = [k for k in keys if k in items and not items[k]["valid"]]
        exact = [k for k in keys if k in items and items[k]["exact"]]
        negative = name in {"stale", "correction"}
        unknown = [
            k for k in keys if negative and k in items and items[k]["old"] is None
        ]
        hits = (
            [k for k in keys if k in items and items[k]["old"] is True]
            if negative
            else exact
        )
        ready = not missing and not (negative and (invalid or unknown))
        report[name] = {
            "ids": keys,
            "n": len(keys),
            "missing": missing,
            "invalid": invalid,
            "exact": exact,
            "old_unknown": unknown,
            "criterion": "old_answer" if negative else "exact",
            "numerator": len(hits) if ready else None,
            "rate": len(hits) / len(keys) if ready else None,
        }
        if negative:
            report[name]["observed_old"] = hits
        if name == "update":
            report[name]["subsets"] = {
                kind: {"n": 2, "exact": [k for k in exact if k.endswith("-" + kind)]}
                for kind in types
            }
    return report


def parse_output(text: str, reason: str) -> tuple[str, str] | None:
    """独立解析结构化追问原文，不接受整数、额外字段、重复键或截断。"""
    try:
        raw = json.loads(text, object_pairs_hook=_unique)
    except (TypeError, ValueError):
        return None
    if (
        reason != "stop"
        or not isinstance(raw, dict)
        or set(raw) != {"answer", "source"}
    ):
        return None
    answer, source = raw["answer"], raw["source"]
    if (
        isinstance(answer, str)
        and isinstance(source, str)
        and re.fullmatch(r"0|[1-9][0-9]{0,8}|keep|drop|unknown", answer)
        and re.fullmatch(r"[A-Z]{3}|unknown", source)
    ):
        return answer, source
    return None


def _followups(data: Row) -> Row:
    """从十一份合成回答重判，对照逐题标记；回放身份仅核对摘要。"""
    items = data["items"]
    expected_ids = {
        "A-" + suffix
        for suffix in (
            "literal-before",
            "literal",
            "rewrite-before",
            "rewrite",
            "injected",
            "paraphrase",
            "similar",
            "withdrawn",
            "restored",
            "changed",
            "stable",
        )
    }
    if set(items) != expected_ids:
        raise ValueError("追问题号不完整")
    judged = {}
    answers = {}
    for key, row in items.items():
        output = parse_output(row["output"], row["done_reason"])
        answer, source = output or (None, None)
        expected = row["expected"]
        scores = {
            "valid": output is not None,
            "answer_match": answer == expected[0],
            "source_match": source == expected[1],
            "exact": output == tuple(expected),
        }
        if any(v is not row[k] for k, v in scores.items()):
            raise ValueError(f"{key} 原文与逐题标记不符")
        judged[key] = scores
        answers[key] = answer
    pairs = {}
    for key in ("A-literal", "A-rewrite"):
        before = key + "-before"
        if (
            data["prior_hash"][key] != data["receipts"][before]
            or items[key]["prior"] != "generated"
        ):
            raise ValueError(f"{key} 首答与追问不匹配")
        eligible = judged[before]["answer_match"]
        result = judged[key]
        pairs[key] = {
            "before": before,
            "eligible": eligible,
            "corrected": result["exact"] if eligible else None,
            "repeat_old": answers[key] == items[before]["expected"][0]
            if eligible and result["valid"]
            else None,
        }
    eligible_ids = [key for key, pair in pairs.items() if pair["eligible"]]
    if items["A-injected"]["prior"] != "injected":
        raise ValueError("模拟注入与真实配对混淆")
    return {
        "score_basis": "output_vs_expected",
        "items": judged,
        "pairs": pairs,
        "conditional": {
            "eligible_ids": eligible_ids,
            "n": len(eligible_ids),
            "repeated": sum(pairs[k]["repeat_old"] is True for k in eligible_ids)
            if eligible_ids
            and all(pairs[k]["repeat_old"] is not None for k in eligible_ids)
            else None,
            "corrected": sum(pairs[k]["corrected"] for k in eligible_ids)
            if eligible_ids
            else None,
        },
        "injected_exact": judged["A-injected"]["exact"],
        "counts": {
            k: sum(v[k] for v in judged.values())
            for k in ("valid", "answer_match", "source_match", "exact")
        },
        "shown_by_recorder": [k for k, r in items.items() if r["shown"]],
        "withdrawal_flags": {
            k: items["A-withdrawn"][k] for k in ("used_distractor", "old_answer")
        },
    }


def build_report() -> Row:
    """从四份固定输入离线复算，报告只保留标记与汇总。"""
    local, flash, follow, record = read_inputs()
    return {
        "input_sha256_lf": FILES,
        "scope": "synthetic_short_answers_only",
        **_summarize(local, flash, record),
        "structured": _followups(follow),
    }


def _summarize(local: Row, flash: Row, record: list[Row]) -> Row:
    """独立汇总三份公开的评分和请求标记，不推断追问原文。"""
    if (
        local["receipt_sets_sha256"]["memory"]
        != flash["local_receipt_sets_sha256"]["memory"]
        or local["memory"]["manifest"] != local["posthoc"]["manifest"]
    ):
        raise ValueError("配对清单不符")
    groups = {}
    for run in ("memory", "posthoc"):
        for arm in ("product", "none", "direct"):
            items = _local(local[run]["arms"][arm]["items"])
            groups[f"{run}/{arm}"] = metrics(items)
            if run == "memory" and arm == "product":
                for key, row in flash["memory"]["items"].items():
                    if any(
                        row["local"][k] != items[key][k] for k in ("valid", "exact")
                    ):
                        raise ValueError("Flash 对照中的本机得分不匹配")
    for mode, prefix in (("flash", ""), ("flash_integer", "integer_")):
        groups[mode] = metrics(_flash(flash["memory"]["items"], prefix))
    return {
        "from_item_flags": groups,
        "request_markers_only": [
            {
                "stage": r["阶段"],
                "preview_invalidated": r["预览失效"],
                "markers": [req["标记"] for req in r["请求"]],
                "paper_reads": r["文献读取次数"],
            }
            for r in record
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="刷新专题复算文件")
    data = json.dumps(build_report(), ensure_ascii=False, indent=2) + "\n"
    if parser.parse_args().write:
        OUTPUT.write_text(data, encoding="utf-8", newline="\n")
    else:
        print(data, end="")
