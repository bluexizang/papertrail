"""按冻结裁决在两个隔离进程中首测训练轮数，默认仅校验已有报告。"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any
from uuid import uuid4
from zipfile import ZipFile

if __package__:
    from . import check_epochs_holdout_v3 as v3
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import check_epochs_holdout_v3 as v3

Row = dict[str, Any]
ROOT = v3.source.ROOT
WORK = ROOT / ".runtime/epochs-v3-eval"
REPORT = ROOT / "docs/工程质量/训练轮数第三组首测_20261228.json"
FREEZE = "4bbdb608413becb4994a393e21a64ddf6716ccdd"
FIRST = "94966123186de8ef80a48c8e6d8d2f1f8d68efa8"
SECOND = "bbe042e86e3b8c0493e42eed12bf1ac63b7d2f49"
BLOBS = {
    FIRST: "fa7a6fc6f3275d7e129a940d876eec2eac77f8e6",
    SECOND: "846f2a4811a644bd287c3081db319707b1bd6939",
}
FINAL = "4421362fc69e693b72afe7bbe66b29d73dc36d1d1f60fc4365621cf31ac1faca"
MODULE = "papertrail/project_matrix_auto.py"
DISPUTED = "2002.09758"
FIRST_REPORT = "667e0abeaff05ba0b3c08094d2440fb031a3cb0e1739a30e276445f3d1b672dc"


def _git(*args: str) -> bytes:
    """仅从本地对象库读取提交，不触发远程补取。"""
    return subprocess.check_output(["git", "--no-lazy-fetch", *args], cwd=ROOT)


def _dump(data: Row) -> bytes:
    """稳定使用 UTF-8 和末尾 LF。"""
    return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode()


def _check_second(row: Row, peer: Row, original_count: int) -> None:
    """将第二份独立判读的额外证据按原文区间唯一映射到第一份编号。"""
    indices = list(peer["accepted"])
    if any(type(i) is not int or not 0 <= i < original_count for i in indices):
        raise ValueError("常规锚点越界。")
    for ref in peer.get("supplementary", []):
        found = [
            i
            for i, anchor in enumerate(row["anchors"])
            if i >= original_count
            and all(anchor[k] == ref[k] for k in ("chunk_id", "span", "number"))
        ]
        if len(found) != 1:
            raise ValueError("补充位置没有唯一匹配。")
        indices.extend(found)
    if indices != row["accepted"] or any(
        row[k] != peer[k] for k in ("paper_id", "category", "expected")
    ):
        raise ValueError("裁决和独立复核不一致。")


def frozen() -> tuple[list[Row], dict[str, list[Row]]]:
    """核验 Git 冻结版脚本和题表，应用单题裁决并重建最终指纹。

    Returns
    -------
    tuple
        裁决后的题表及独立重建的有序论文片段。
    """
    fixtures = v3.FIXTURE.parent
    second = fixtures / "epochs_holdout_v3_rater2.json"
    resolution = fixtures / "epochs_holdout_v3_resolution.json"
    files = [Path(m.__file__) for m in (v3.source, v3.base, v3.v2, v3)]
    for path in [*files, v3.FIXTURE, second, resolution]:
        key = path.resolve().relative_to(ROOT).as_posix()
        if path.read_bytes().replace(b"\r\n", b"\n") != _git("show", f"{FREEZE}:{key}"):
            raise ValueError(f"冻结依赖有变化 {key}")
    rows, cohort = v3.verify()
    decision = json.loads(resolution.read_bytes())
    if (
        decision["paper_id"] != DISPUTED
        or rows[23]["paper_id"] != DISPUTED
        or rows[23]["expected"] is not None
        or decision["primary_before"] != FIRST[:7]
        or decision["primary_after"] != SECOND[:7]
        or decision["scoring"] != "check_epochs_holdout.score"
        or decision["adjudicated_sha256_lf"] != FINAL
    ):
        raise ValueError("预注册对照不符。")
    rows[23].update(decision["changes"])
    fixture = json.loads(v3.FIXTURE.read_bytes())
    fixture["rows"] = rows
    if hashlib.sha256(_dump(fixture)).hexdigest() != FINAL:
        raise ValueError("最终裁决指纹不符。")
    for row, peer in zip(rows, json.loads(second.read_bytes()), strict=True):
        _check_second(row, peer, len(v3.v2.anchors(cohort[row["paper_id"]])))
    return rows, cohort


def evaluate_commit(commit: str) -> Row:
    """隔离进程只加载指定提交的包，使用首版 evaluate 和 score 一次。"""
    if not (sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode):
        raise RuntimeError("需要隔离进程。")
    rows, cohort = frozen()
    if any(m == "papertrail" or m.startswith("papertrail.") for m in sys.modules):
        raise RuntimeError("发现预加载的产品代码。")
    blob = _git("rev-parse", f"{commit}:{MODULE}").decode().strip()
    if blob != BLOBS[commit]:
        raise ValueError("提取器版本不符。")
    with tempfile.TemporaryDirectory(dir=WORK) as temp:
        archive = Path(temp) / "product.zip"
        archive.write_bytes(_git("archive", "--format=zip", commit, "papertrail"))
        with ZipFile(archive) as package:
            contents = package.read(MODULE)
            if package.comment != commit.encode() or contents != _git(
                "show", f"{commit}:{MODULE}"
            ):
                raise ValueError("归档内容与 Git 不一致。")
        sys.path.insert(0, str(archive))
        from papertrail import project_matrix_auto as extractor

        if Path(extractor.__file__) != archive / MODULE:
            raise ValueError("未加载归档内的指定提取器。")
        result = v3.base.evaluate(rows, cohort)
        if any(
            v3.base.fingerprint(cohort[r["paper_id"]]) != r["passages_sha256"]
            for r in rows
        ):
            raise ValueError("产品修改了输入。")
    return dict(
        commit=commit,
        blob=blob,
        module_sha256=hashlib.sha256(contents).hexdigest(),
        fixture=FINAL,
        inputs=v3.INPUTS,
        python=sys.version,
        result=result,
    )


def summarize(details: list[Row]) -> Row:
    """拆开不应填却填、应填未填、错值与证据缺失。"""
    fixed = [d for d in details if d["expected"] is not None]
    found = [d for d in details if d["status"] == "found"]
    correct = sum(d["anchored"] for d in found)
    return dict(
        total=len(details),
        fixed=len(fixed),
        asserted=len(found),
        anchored=correct,
        exact=sum(d["exact"] for d in found),
        statuses=dict(Counter(d["status"] for d in details)),
        false_fill=sum(d["expected"] is None for d in found),
        missed=sum(d["status"] != "found" for d in fixed),
        wrong_value=sum(d["expected"] is not None and not d["exact"] for d in found),
        unanchored=sum(d["exact"] and not d["anchored"] for d in found),
        anchored_precision=correct / len(found) if found else None,
        anchored_recall=correct / len(fixed) if fixed else None,
    )


def comparison(before: list[Row], after: list[Row]) -> Row:
    """按同一题号比较，采用预注册精确率、召回率与误填数判据。"""
    a, b = summarize(before), summarize(after)
    pairs = list(zip(before, after, strict=True))
    if any(
        x["paper_id"] != y["paper_id"] or x["expected"] != y["expected"]
        for x, y in pairs
    ):
        raise ValueError("配对顺序或期望值不同。")
    metrics = ("anchored_precision", "anchored_recall")
    improved = (
        all(s[k] is not None for s in (a, b) for k in metrics)
        and all(b[k] >= a[k] for k in metrics)
        and any(b[k] > a[k] for k in metrics)
        and b["false_fill"] <= a["false_fill"]
    )
    return dict(
        before=a,
        after=b,
        improved=improved,
        gained=[x["paper_id"] for x, y in pairs if y["anchored"] and not x["anchored"]],
        lost=[x["paper_id"] for x, y in pairs if x["anchored"] and not y["anchored"]],
        changed=[x["paper_id"] for x, y in pairs if x != y],
    )


def sensitivity(details: list[Row]) -> list[Row]:
    """复用已冻结预测，按第一份独立判读把唯一分歧题还原为不应填。"""
    rows = deepcopy(details)
    row = next(r for r in rows if r["paper_id"] == DISPUTED)
    row.update(category="early_stopping", expected=None, exact=False, anchored=False)
    return rows


def _once(path: Path, content: bytes) -> None:
    """首次结果和环境故障均独占创建，绝不覆盖。"""
    with path.open("xb") as stream:
        stream.write(content)


def obtain(commit: str, run: bool) -> Row:
    """已完成的版本只读回原始结果，失败保留本次输出和错误。"""
    path = WORK / f"{commit}.json"
    if REPORT.exists():
        # 封存后只做复核。独立副本没有本机原始文件时，核对内嵌的完整数据。
        content = REPORT.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != FIRST_REPORT:
            raise ValueError("封存报告指纹变化。")
        report = json.loads(content)
        raw = next(r for r in report["runs"] if r["commit"] == commit)
        if path.exists() and path.read_bytes() != _dump(raw):
            raise ValueError("本机原始文件与封存报告不一致。")
    elif run and not path.exists():
        cp = subprocess.run(
            [
                str(v3.source.PYTHON),
                "-I",
                "-S",
                "-B",
                str(Path(__file__).resolve()),
                "--worker",
                commit,
            ],
            capture_output=True,
            cwd=ROOT,
        )
        if cp.returncode:
            _once(
                WORK / f"{commit}.failed-{uuid4().hex}.log",
                cp.stdout + b"\n" + cp.stderr,
            )
            raise RuntimeError("独立进程失败，已保存错误。")
        _once(path, cp.stdout)
        raw = json.loads(cp.stdout)
    else:
        raw = json.loads(path.read_bytes())
    if (
        raw["commit"] != commit
        or raw["blob"] != BLOBS[commit]
        or raw["fixture"] != FINAL
        or raw["inputs"] != v3.INPUTS
        or raw["module_sha256"]
        != hashlib.sha256(_git("show", f"{commit}:{MODULE}")).hexdigest()
    ):
        raise ValueError("首测版本或输入不一致。")
    return raw


def main() -> None:
    """默认仅从已有首测核验报告。--run 只处理缺失的版本。"""
    if Path(sys.executable).resolve() != v3.source.PYTHON.resolve():
        raise SystemExit("必须使用项目指定解释器。")
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--worker", choices=list(BLOBS))
    group.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.worker:
        if REPORT.exists() or (WORK / f"{args.worker}.json").exists():
            raise SystemExit("已有首测，不再次提取。")
        sys.stdout.buffer.write(_dump(evaluate_commit(args.worker)))
        return
    rows, _ = frozen()
    if args.run and not REPORT.exists():
        WORK.mkdir(exist_ok=True)
    runs = [obtain(c, args.run) for c in BLOBS]
    before, after = [r["result"]["details"] for r in runs]
    for run in runs:
        result = run["result"]
        for row, d in zip(rows, result["details"], strict=True):
            if any(row[k] != d[k] for k in ("paper_id", "category", "expected")):
                raise ValueError("逐篇判读与首测不一致。")
        totals = summarize(result["details"])
        if any(result[k] != v for k, v in totals.items() if k in result):
            raise ValueError("首版汇总与重算结果不一致。")
    report = dict(
        freeze=FREEZE,
        fixture=FINAL,
        inputs=v3.INPUTS,
        source=v3.v2.TRAIN_SHA256,
        raw_sha256={
            run["commit"]: hashlib.sha256(_dump(run)).hexdigest() for run in runs
        },
        primary=comparison(before, after),
        first_rater=comparison(sensitivity(before), sensitivity(after)),
        runs=runs,
    )
    if args.run and not REPORT.exists():
        _once(REPORT, _dump(report))
    if REPORT.read_bytes().replace(b"\r\n", b"\n") != _dump(report):
        raise ValueError("首测报告与原始结果不一致。")
    print(json.dumps(report["primary"], indent=2))


if __name__ == "__main__":
    main()
