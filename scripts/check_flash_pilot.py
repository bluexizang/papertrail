"""离线核验已结项的 28 次 Flash 调用，逐题配对本机首答，不再提供发起请求的入口。"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from scripts import check_local_memory_qa as memory  # noqa: E402
from scripts import check_local_paper_qa as paper  # noqa: E402
from scripts import report_local_pilot as local  # noqa: E402

APPROVED = "9b92ccef41635beb07ef2b6e3d0dd022629950cc59a32018b7db849f0663f35b"
RECEIPTS = "ea266e07282e2c21ce0731b1c84bbdca6f06df69fe52626298aa10309758456c"
FOLDER = ROOT / ".runtime/flash-pilot-20261227"
REPORT = ROOT / "docs/工程质量/Flash同题对照_20261227.json"
MODEL = "deepseek-flash"
N_PAPER = 16
N = 28
Row = dict[str, Any]


def queue() -> tuple[list[Row], list[list[Row]]]:
    """复核当时使用的两组输入，不访问配置、模型和个人项目库。"""
    data = paper._load(paper.BASE / paper.MANIFEST / "manifest.json")
    fixed = memory._load(memory.DEFAULT / "requests.json")
    if paper.digest(data) != paper.MANIFEST or memory._hash(fixed) != local.MEMORY:
        raise ValueError("冻结题集发生变化")
    questions = data["cases"][:N_PAPER]
    records = fixed["rows"]
    prompts = [
        paper.messages(c["title"], c["question"], c["arms"]["oracle"]["texts"])
        for c in questions
    ] + [c["messages"]["product"] for c in records]
    if (
        len(questions) != N_PAPER
        or len(prompts) != N
        or paper.digest(prompts) != APPROVED
    ):
        raise ValueError("与审阅过的 28 份出站消息不一致")
    return questions + records, prompts


def _body(prompt: list[Row]) -> Row:
    """仅用于重算原请求指纹。"""
    return dict(
        model=MODEL,
        messages=prompt,
        thinking={"type": "disabled"},
        temperature=0,
        response_format={"type": "json_object"},
        max_tokens=96,
        stream=False,
    )


def _read_pair(folder: Path, index: int, prompt: list[Row]) -> tuple[Row, str]:
    """题位、请求、响应和计量必须相互吻合，缺失或异常不补发。"""
    request = paper.digest(_body(prompt))
    slot = paper._load(folder / f"{index:02}.attempt.json")
    entry = paper._load(folder / f"{index:02}.result.json")
    output = entry["response"]
    if (
        slot["request"] != request
        or entry["request"] != request
        or entry["checksum"] != paper.digest([request, output])
        or output.get("model") != MODEL
        or output.get("reasoning") is not False
        or output.get("done_reason") != "stop"
    ):
        raise ValueError(f"第 {index} 题的请求或回执异常")
    paper._result(output)
    hit = output["cache_hit_tokens"]
    if type(hit) is not int or not 0 <= hit <= output["input_tokens"]:
        raise ValueError("缓存计量异常")
    return output, entry["checksum"]


def receipts(folder: Path, prompts: list[list[Row]]) -> list[Row]:
    """限定原始 28 份占位及 28 份结果，排除重试和事后换答。"""
    for kind in ("attempt", "result"):
        files = {f.name for f in folder.glob(f"*.{kind}.json")}
        if files != {f"{i:02}.{kind}.json" for i in range(1, N + 1)}:
            raise ValueError("题位不完整或出现额外文件，无法核验历史回执")
    if len(prompts) != N or paper.digest(prompts) != APPROVED:
        raise ValueError("提示指纹异常")
    pairs = [_read_pair(folder, i, p) for i, p in enumerate(prompts, 1)]
    if paper.digest([checksum for _, checksum in pairs]) != RECEIPTS:
        raise ValueError("整批回执指纹变化")
    return [response for response, _ in pairs]


def _integer(text: str) -> int:
    """只接纳协议规定的无符号整数词形，保留负零等反例。"""
    if not text.isdecimal() or len(text) > 9:
        raise ValueError("数值类型或范围不符")
    return int(text)


def memory_scores(case: Row, content: str, reason: str) -> Row:
    """保留原始双字段分。另将合法 JSON 整数答案原样转写为字符串。

    Parameters
    ----------
    case
        冻结题及本地评分字段。
    content
        原始首答，不对来源、说明、单位、布尔值或浮点数做修复。
    reason
        真实停止原因，截断不能由转写补救。
    """
    original = memory.score(case, content, reason)
    diagnostic = original
    try:
        obj = json.loads(content, object_pairs_hook=memory._unique, parse_int=_integer)
    except (TypeError, ValueError, RecursionError):
        obj = None
    if isinstance(obj, dict) and type(obj.get("answer")) is int:
        obj["answer"] = str(obj["answer"])
        diagnostic = memory.score(case, json.dumps(obj), reason)
    return {
        "valid": original["valid"],
        "exact": original["exact"],
        "integer_valid": diagnostic["valid"],
        "integer_exact": diagnostic["exact"],
        "integer_answer": diagnostic["answer_match"],
        "integer_source": diagnostic["source_match"],
    }


def matched(left: dict[str, Row], right: dict[str, Row], field: str) -> Row:
    r"""保留同题得失，仅对论文二值指标给出双侧精确 McNemar 描述。

    若配对不一致的题数为 \(d\)，较少方向题数为 \(k\)，
    则 \(p=\min(1,2\sum_{i=0}^k {d\choose i}/2^d)\)。
    同项目下的记忆题不视为独立样本。
    """
    result = local.paired(left, right, field)
    if field == "grounded_joint":
        a, b = len(result["gain"]), len(result["loss"])
        tail = sum(math.comb(a + b, i) for i in range(min(a, b) + 1))
        result["exact_two_sided_p"] = min(1.0, 2 * tail / 2 ** (a + b))
    return result


def compare(
    left: dict[str, Row], right: dict[str, Row], fields: tuple[str, ...]
) -> Row:
    """仅发布评分白名单和匿名顺序号，不写问题、短答、档案码或参考答案。"""
    changes = {k: matched(left, right, k) for k in fields}

    def totals(rows: dict[str, Row]) -> Row:
        return {
            k: (
                round(statistics.mean(r[k] for r in rows.values()), 8)
                if k == "f1"
                else sum(r[k] for r in rows.values())
            )
            for k in fields
        }

    def compact(row: Row) -> Row:
        return {k: round(row[k], 8) if k == "f1" else row[k] for k in fields}

    return {
        "n": len(left),
        "local": totals(left),
        "flash": totals(right),
        "flash_vs_local": changes,
        "items": {
            k: {"local": compact(left[k]), "flash": compact(right[k])} for k in left
        },
    }


def replay() -> Row:
    """重新校验本机原始评测与 Flash 题位，再按冻结评分器同题复算。"""
    baseline = local.replay(ROOT / ".runtime")
    if baseline != paper._load(local.REPORT):
        raise ValueError("本机重放与已发布的原始报告不符")
    cases, prompts = queue()
    outputs = receipts(FOLDER, prompts)
    folder = paper.BASE / paper.MANIFEST / "runs" / local.RUN
    before, after, left, right = {}, {}, {}, {}
    for i, (case, output) in enumerate(zip(cases, outputs, strict=True), 1):
        if i <= N_PAPER:
            answer = paper._checked(*paper._record(folder, case, "oracle"))
            before[str(i)] = paper.score(case, "oracle", answer["content"])
            after[str(i)] = paper.score(case, "oracle", output["content"])
        else:
            key = memory._key(local.MEMORY, case, "product", baseline["model"])
            path = memory._result_path(memory.DEFAULT, case, "product")
            answer = memory._receipt(path, key)
            for scores, response in ((left, answer), (right, output)):
                scores[case["id"]] = memory_scores(
                    case, response["content"], response["done_reason"]
                )
    return {
        "model": MODEL,
        "queue_sha256": APPROVED,
        "receipt_set_sha256": RECEIPTS,
        "local_receipt_sets_sha256": local.RECEIPTS,
        "attempted": N,
        "completed": len(outputs),
        "normal_stops": sum(o["done_reason"] == "stop" for o in outputs),
        "tokens": {
            k: sum(o[k] for o in outputs)
            for k in ("input_tokens", "output_tokens", "cache_hit_tokens")
        },
        "paper": compare(before, after, ("em", "official", "grounded_joint", "f1")),
        "memory": compare(left, right, tuple(next(iter(left.values())))),
    }


def main() -> None:
    """只读复核，不接受发送、重抽或增量调用参数。"""
    if Path(sys.executable).resolve() != paper.PYTHON.resolve():
        raise SystemExit(f"请使用 {paper.PYTHON}")
    argparse.ArgumentParser(description=__doc__).parse_args()
    report = replay()
    if report != paper._load(REPORT):
        raise ValueError("重算结果与发布报告不符")
    for name in ("paper", "memory"):
        print(name, report[name]["local"], report[name]["flash"])
    print("28 份回执全部核对完成，未发起新请求。")


if __name__ == "__main__":
    main()
