"""在同一批记忆短答上仅改变输出字段的允许语法，不修改原题、原分或原结果。"""

from __future__ import annotations

import argparse
import json
import site
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    site.addsitedir(str(ROOT / ".runtime/site-packages"))

from scripts import check_local_memory_qa as qa  # noqa: E402
from scripts.local_model_eval import LocalModel  # noqa: E402

RESULTS = ROOT / ".runtime/local-memory-qa-format-v1"
GRAMMAR = {
    "type": "object",
    "properties": {
        "answer": {
            "type": "string",
            "pattern": "^(0|[1-9][0-9]{0,8}|unknown|keep|drop)$",
        },
        "source": {"type": "string", "pattern": "^([A-Z]{3}|unknown)$"},
    },
    "required": ["answer", "source"],
    "additionalProperties": False,
}


class FormatOnly:
    """由原始评分器允许的全部字符串定义语法，不从题面或金标提取选项。"""

    def __init__(self, model: LocalModel) -> None:
        self.model = model
        self.identity = {**model.identity, "field_grammar": GRAMMAR}

    def generate(
        self, messages: list[qa.Row], *, schema: qa.Row, max_tokens: int
    ) -> qa.Row:
        """检查原协议与预算一致后，原样转发消息，只收窄输出语法。"""
        if schema != qa.SCHEMA or max_tokens != 96:
            raise ValueError("只适用于原始记忆短答协议。")
        return self.model.generate(messages, schema=GRAMMAR, max_tokens=max_tokens)


def compare(frozen: dict[str, Any]) -> dict[str, Any]:
    """仅在双方均有生成回执时计入配对得失，按题保留错误类型。"""
    baseline = qa.summarize(qa.DEFAULT, frozen)
    trial = qa.summarize(RESULTS, frozen)
    if any(
        v["status"] == "missing" for a in baseline["items"].values() for v in a.values()
    ):
        raise ValueError("先完成原试点。")
    if (RESULTS / "model.json").exists():
        identity = qa._load(RESULTS / "model.json")["identity"]
        original = qa._load(qa.DEFAULT / "model.json")["identity"]
        if identity != {**original, "field_grammar": GRAMMAR}:
            raise ValueError("除字段语法外的模型配置必须完全相同。")
    report = {}
    for arm, rows in trial["items"].items():
        paired = [k for k, v in rows.items() if v["status"] != "missing"]
        reference = baseline["items"][arm]
        report[arm] = {
            "paired": len(paired),
            "exact_before": sum(reference[k]["exact"] for k in paired),
            "valid_after": sum(rows[k]["valid"] for k in paired),
            "exact_after": sum(rows[k]["exact"] for k in paired),
            "gains": [
                k for k in paired if rows[k]["exact"] and not reference[k]["exact"]
            ],
            "losses": [
                k for k in paired if reference[k]["exact"] and not rows[k]["exact"]
            ],
            "wrong_after": [k for k in paired if not rows[k]["exact"]],
        }
    return report


def main() -> None:
    """使用另外的结果目录，显式生成时才启动模型。"""
    if Path(sys.executable).resolve() != qa.PYTHON.resolve():
        raise SystemExit(f"请使用 {qa.PYTHON}")
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    frozen = qa.freeze(qa.DEFAULT, False)
    compare(frozen)
    if args.generate:
        with LocalModel() as model:
            if qa._load(qa.DEFAULT / "model.json")["identity"] != model.identity:
                raise ValueError("本机模型配置不同。")
            for arm in ("direct", "none", "product"):
                qa.drive(RESULTS, frozen, arm, FormatOnly(model))
    print(json.dumps(compare(frozen), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
