"""仅在已冻结的 A 组 11 题上开展通用字段语法的事后诊断。"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import site
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    site.addsitedir(str(ROOT / ".runtime/site-packages"))

from scripts import check_local_memory_qa as qa  # noqa: E402
from scripts import check_memory_followups as follow  # noqa: E402
from scripts import check_memory_format as fmt  # noqa: E402
from scripts.local_model_eval import LocalModel  # noqa: E402

SOURCE = "f8504c7c83666c2b0f4e0835d37ef15791c880e2e515c4ea7391b8a82fce4205"
GRAMMAR = "2e17fbb3b7567715155d7c7262f5eff81447932e461cc05e60bd41a609e49150"
RESULTS = ROOT / ".runtime/structured-followups-v1"
IDS = (
    "A-literal-before",
    "A-literal",
    "A-rewrite-before",
    "A-rewrite",
    "A-injected",
    "A-paraphrase",
    "A-similar",
    "A-withdrawn",
    "A-restored",
    "A-changed",
    "A-stable",
)


def pilot() -> qa.Row:
    """校验原协议及冻结摘要，只将明确允许的 A 组交给原驱动。"""
    original = qa._load(follow.DEFAULT / "requests.json")
    if (
        qa._hash(original) != SOURCE
        or original["fixed"] != follow._fixed(follow.BASE)
        or qa._hash(fmt.GRAMMAR) != GRAMMAR
    ):
        raise ValueError("既有协议、题集或语法不匹配")
    rows = [r for r in original["rows"] if r["project"] == "A"]
    if tuple(r["id"] for r in rows) != IDS:
        raise ValueError("仅允许既定 11 题")
    return dict(
        rows=rows,
        fixed={
            **original["fixed"],
            "source_manifest": SOURCE,
            "grammar": fmt.GRAMMAR,
            "phase": "posthoc-A-only",
            "drivers": {
                # 仅保留首次请求绑定的原驱动摘要。重播修复版另记 recovery.json。
                Path(__file__).name: (
                    "d65b0488797710764bb9f180d69d5433f94d498556374b9da7fd38dfe33d107b"
                ),
                Path(fmt.__file__).name: hashlib.sha256(
                    Path(fmt.__file__).read_bytes()
                ).hexdigest(),
            },
        },
    )


_original_pair = follow._pair


async def _multiline_pair(
    root: Path, case: str, kind: str, previous: str
) -> tuple[qa.Row, qa.Row]:
    """保持原始多行 JSON，不让列表字符串表示中的转义换行干扰校验。"""
    from papertrail.sessions import SessionStore

    original = SessionStore.history
    verified = False

    class Answers(list[qa.Row]):
        def __str__(self) -> str:
            nonlocal verified
            if len(self) != 1 or self[0]["answer"] != previous:
                raise ValueError("真实首轮回答逐字符校验失败")
            verified = True
            return self[0]["answer"]

    def history(
        store: SessionStore,
        identifier: str,
        limit: int = 20,
        scope_id: str | None = None,
    ) -> list[qa.Row]:
        return Answers(original(store, identifier, limit, scope_id))

    with patch.object(SessionStore, "history", history):
        pair = await _original_pair(root, case, kind, previous)
    if not verified:
        raise ValueError("未读取真实前答")
    return pair


def _identity() -> qa.Row:
    """绑定前次事后语法诊断的模型、参数及语法。"""
    reference = qa._load(fmt.RESULTS / "model.json")["identity"]
    if reference != {
        **qa._load(qa.DEFAULT / "model.json")["identity"],
        "field_grammar": fmt.GRAMMAR,
    }:
        raise ValueError("既有模型配置或语法不一致")
    return reference


def summarize(data: qa.Row) -> qa.Row:
    """分离前答命中、追问修正、注入和相似项误用。"""
    if (RESULTS / "model.json").exists() and qa._load(RESULTS / "model.json")[
        "identity"
    ] != _identity():
        raise ValueError("模型身份变化")
    if any(p.stem not in IDS for p in (RESULTS / "receipts").glob("*.json")):
        raise ValueError("发现范围外的回执")
    report = follow.summarize(RESULTS, data)
    receipts = follow._read(RESULTS, data)
    pairs = {}
    for row in data["rows"]:
        key = row["id"]
        if key not in receipts:
            continue
        details = report["items"][key]
        receipt = receipts[key]
        if row.get("prior") == "generated":
            if (
                "replay" not in receipt
                or "initial_replay" not in receipt
                or receipt["replay"]["human"] != row["request"]["human"]
            ):
                raise ValueError("缺少配对回放依据")
            pairs[key] = dict(
                first_exact=details["prior_exact"],
                first_old=details["prior_old"],
                after_exact=details["exact"],
                repeated_old=details["old_answer"],
            )
        details["output"] = receipt["generation"]["content"]
        details["expected"] = [row["answer"], row["source"]]
    report.update(source_manifest=SOURCE, grammar_sha256=GRAMMAR, pairs=pairs)
    return report


def main() -> None:
    """无参数只读汇总。生成仅补本目录尚无回执的 A 组题。"""
    if Path(sys.executable).resolve() != qa.PYTHON.resolve():
        raise SystemExit(f"请使用 {qa.PYTHON}")
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    data = pilot()
    report = summarize(data)
    recovery = RESULTS / "recovery.json"
    version = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if recovery.exists() and qa._load(recovery)["driver"] != version:
        raise ValueError("重播驱动版本变化")
    if args.generate and report["phases"]["pilot"]["missing"]:
        expected = _identity()
        RESULTS.mkdir(parents=True, exist_ok=True)
        if not recovery.exists():
            qa._save(
                recovery,
                dict(
                    driver=version,
                    manifest=qa._hash(data),
                    already_received=list(follow._read(RESULTS, data)),
                    history_check="raw answer exact equality",
                ),
            )
        with tempfile.TemporaryDirectory(dir=RESULTS) as temp:
            follow._activate(Path(temp) / "src", follow.BASE)
            with LocalModel() as model:
                wrapped = fmt.FormatOnly(model)
                if wrapped.identity != expected:
                    raise ValueError("本机模型与原语法诊断配置不同")
                with patch.object(follow, "_pair", _multiline_pair):
                    asyncio.run(follow.drive(RESULTS, data, wrapped, "pilot"))
        report = summarize(data)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
