"""P9 离线验收。只使用临时合成 PDF、预设判据和已有示例日志。"""

from __future__ import annotations

import json
import sqlite3
import statistics
import tempfile
import time
from collections.abc import Callable
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from typing import Any

from papertrail.citations import Citation, Claim
from papertrail.config import ROOT, Settings
from papertrail.experiment_report import experiment_command
from papertrail.library import PaperLibrary
from papertrail.project_commands import project_command
from papertrail.project_lookup import lookup
from papertrail.projects import ProjectStore
from papertrail.responses import Response, render_response
from tests.helpers import write_fixture_pdf

_THREAD = "workflow"
_PAGES = [
    "Protocol: the baseline was trained for 50 epochs.",
    "Accuracy improved by 2 points on the validation split.",
    "The trial was trained for 100 epochs.",
    "The evaluation used three seeds.",
    "Latency dropped by 4 milliseconds on the GPU.",
    "Appendix: no independent test was performed.",
]
_CASES = [
    ("accuracy", "相同训练轮数下是否仍有提升？", {1, 2, 3}),
    ("latency", "延迟结果使用了多少个随机种子？", {4, 5}),
    ("protocol", "训练方案是否经过独立测试？", {1, 6}),
]


def require(condition: bool, message: str) -> None:
    """即使启用优化模式也不能跳过验收判据。"""
    if not condition:
        raise AssertionError(message)


def confirmed(preview: str, prefix: str) -> str:
    """只使用程序实际返回的唯一一条确认命令。"""
    matches = [s for s in preview.splitlines() if s.startswith(prefix)]
    require(len(matches) == 1, "没有唯一的确认命令")
    return matches[0].split(" ", 1)[1]


def rejected(action: Callable[[], str], reason: str) -> None:
    """错误原因也必须匹配，防止以无关故障冒充有效拦截。"""
    try:
        action()
    except ValueError as error:
        require(reason in str(error), "拒绝原因不匹配")
        return
    raise AssertionError("预期拒绝的操作被放行")


def check_experiment_summary(text: str) -> None:
    """用固定样例的两对原始值复算均值和标准差，逐组核对版本与统计。"""
    gains = [Decimal(81 - 80), Decimal(85 - 82)]
    mean = statistics.mean(gains)
    deviation = statistics.stdev(gains)
    groups = (
        "synthetic / test / 50 轮 / 数据集版本 未知",
        "synthetic / validation / 50 轮 / 数据集版本 未知",
        "synthetic / validation / 80 轮 / 数据集版本 未知",
    )
    warning = " · 提示 · 数据集版本未知，仅在双方均未知时配对，需核实版本"
    expected = [
        "日志共 7 条 · 选中 3 组 · 2 对 · 排除 3 个组内种子",
        f"{groups[0]} · 配对 0 · 排除 1 个种子 · 无可比记录",
        f"{groups[1]} · 配对 2 · 排除 1 个种子 · "
        f"仅完整配对的平均改善 {mean:.10g} · 差值样本标准差 {deviation:.10g}",
        f"{groups[2]} · 配对 0 · 排除 1 个种子 · 无可比记录",
        *(name + warning for name in groups),
    ]
    actual = [
        line.strip()
        for line in text.splitlines()
        if line.strip().startswith("日志共 ")
        or " · 配对 " in line
        or " · 提示 · 数据集版本未知" in line
    ]
    require(sorted(actual) == sorted(expected), "同条件配对统计不符")


def coverage(library: PaperLibrary, paper: str, data: dict[str, Any]) -> dict[str, Any]:
    """比较单段、前后各一段和全部入库文字，以页号和原文共同判定覆盖。"""
    data["cases"] = []
    hits = {}
    for query, question, expected in _CASES:
        hit = library.search(query, [paper], top_k=1, mode="keyword")["matches"][0]
        hits[query] = hit
        row: dict[str, Any] = {
            "query": query,
            "question": question,
            "required_pages": sorted(expected),
        }
        data["cases"].append(row)
        for label, matches in (
            ("top1", [hit]),
            ("neighbors", library.read_neighbors(hit["chunk_id"])["matches"]),
            ("full", library.read_full_papers([paper])["matches"]),
        ):
            require(all(p["paper_id"] == paper for p in matches), "检索越界")
            found = sorted(
                {
                    p["page"]
                    for p in matches
                    if p["page"] in expected and _PAGES[p["page"] - 1] in p["text"]
                }
            )
            row[label] = {
                "covered": found,
                "complete": len(found) == len(expected),
                "characters": sum(len(p["text"]) for p in matches),
            }
    for label in ("top1", "neighbors", "full"):
        data[label] = {
            "covered": sum(len(c[label]["covered"]) for c in data["cases"]),
            "required": sum(len(c["required_pages"]) for c in data["cases"]),
            "complete_cases": sum(c[label]["complete"] for c in data["cases"]),
            "characters": sum(c[label]["characters"] for c in data["cases"]),
        }
    require(
        data["top1"]["covered"] == 3
        and data["neighbors"]["covered"] == 6
        and data["full"]["covered"] == 7,
        "固定对照覆盖发生变化，请检查逐页结果",
    )

    return hits["accuracy"]


def verify() -> dict[str, Any]:
    """串联提问、核对、修订、撤销旧预览和导出，记录失败及其后未执行项。"""
    report: dict[str, Any] = {
        "scope": "合成资料与固定脚本，无在线模型、无人工打分",
        "unmeasured": [
            "真实科研用时",
            "回答正确性",
            "人工判断质量",
            "在线模型费用与令牌",
        ],
        "tasks": [],
    }
    tasks = report["tasks"]
    with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as folder:
        root = Path(folder)
        store = ProjectStore(root / "projects.sqlite3")
        pid = store.create("P9", thread_id=_THREAD)["id"]
        question = store.add(pid, "question", _CASES[0][1], _THREAD)["id"]
        exports = root / "exports"
        ids: dict[str, str] = {}

        def command(text: str) -> str:
            """用与终端相同的分发函数访问当前项目。"""
            return project_command(ProjectStore(store.path), _THREAD, text)

        def ingest(data: dict[str, Any]) -> None:
            """入库两份有冲突记录的合成文献。"""
            with closing(PaperLibrary(Settings(data_dir=root))) as lib:
                for key, pages in (
                    ("paper", _PAGES),
                    ("other", ["Accuracy improved by 999 points."]),
                ):
                    pdf = root / f"{key}.pdf"
                    write_fixture_pdf(pdf, pages, key)
                    ids[key] = lib.ingest(pdf, keyword_only=True)["paper_id"]
                data["papers"] = len(set(ids.values()))
                require(data["papers"] == 2, "入库不完整")

        hit: dict[str, Any] = {}

        def search(data: dict[str, Any]) -> None:
            """重开库，保留未覆盖的远距离证据。"""
            with closing(PaperLibrary(Settings(data_dir=root))) as lib:
                hit.update(coverage(lib, ids["paper"], data))

        def citations(data: dict[str, Any]) -> None:
            """以检索实际返回的片段检查逐字引用、篡改和范围限制。"""

            def valid(quote: str, paper: str) -> bool:
                """使用产品的正式引用校验路径。"""
                key = hit["chunk_id"]
                claim = Claim(
                    text="验证集提升两个百分点。",
                    citations=[Citation(chunk_id=key, quote=quote)],
                )
                return render_response(Response(facts=[claim]), {key: hit}, [paper])[
                    "valid"
                ]

            original = _PAGES[1]
            data["accepted_original"] = valid(original, ids["paper"])
            data["rejected_changed"] = not valid(
                original.replace("2 points", "9 points"), ids["paper"]
            )
            data["rejected_scope"] = not valid(original, ids["other"])
            require(
                all(
                    data[k]
                    for k in ("accepted_original", "rejected_changed", "rejected_scope")
                ),
                "引用或范围检查失败",
            )

        def collect(data: dict[str, Any]) -> None:
            """核对范围边界、无命中提示与重复确认。"""
            paper = ids["paper"]

            def find(query: str) -> str:
                """仅允许在第一篇内查找。"""
                return lookup(store, _THREAD, query, [paper])

            rejected(lambda: find(f"find {ids['other']} 结果 Accuracy"), "范围")
            miss = find(f"find {paper} 结果 nonexistent")
            require("不能据此断言" in miss, "无命中时缺少限制说明")
            for key, keyword in (
                ("result", "Accuracy"),
                ("base", "baseline"),
                ("trial", "trial"),
            ):
                preview = find(f"find {paper} 实验 {keyword}")
                require("999 points" not in preview, "越界原文进入预览")
                accept = confirmed(preview, "/project accept ")
                find(accept)
                find(accept)
                ids[key] = store.items(pid)[0]["id"]
            require(
                len(store.items(pid)) == 4 and len(store.evidence_index(pid)) == 3,
                "确认后条目或证据数异常",
            )
            entry = store.snapshot(pid, ids["result"])["evidence"][0]
            require(
                entry["chunk_id"] == hit["chunk_id"] and entry["text"] == hit["text"],
                "收录与检索片段不一致",
            )
            data.update(saved=3, duplicate_writes=0, scope_blocked=True)

        def revise(data: dict[str, Any]) -> None:
            """对原文核实条件，按预设脚本修订，不计为真人意见。"""
            key = ids["result"]
            evidence = store.evidence_index(pid)
            text = " ".join(item["text"] for item in evidence)
            require(
                all(t in text for t in ("50 epochs", "100 epochs", "2 points")),
                "缺失实验条件",
            )
            start = time.perf_counter()
            review = command("check all")
            data["check_ms"] = round((time.perf_counter() - start) * 1000, 3)
            require(review.count("索引文本一致") == 3, "首版证据不一致")
            preview = command(f"review {key} 1 证据不足 脚本核对：训练轮数不同")
            command(confirmed(preview, "/project review-save "))
            command(f"learn mark {key} 1 已掌握")
            chosen = " ".join([question, key, ids["base"], ids["trial"]])
            stale = confirmed(
                command("brief meeting " + chosen), "/project brief-save "
            )
            command(
                f"revise {key} 1 验证集增加两个百分点，训练轮数不同，不能归因于模型。"
            )
            rejected(lambda: command(stale), "重新预览")
            require(not list(exports.glob("*.md")), "过期预览生成了文件")
            require("版本更新" in command("learn"), "学习状态仍沿用旧版")
            require(len(store.history(pid, key)) == 2, "修订历史不完整")
            data.update(revision=2, stale_export_blocked=True, review="预设脚本")

        def publish(data: dict[str, Any]) -> None:
            """重启后确认预览，核验实际写出的文件。"""
            chosen = " ".join([question, ids["result"], ids["base"], ids["trial"]])
            preview = command("brief meeting " + chosen)
            save = confirmed(preview, "/project brief-save ")
            command(save)
            files = list(exports.glob("meeting-*.md"))
            require(len(files) == 1, "导出文件数量异常")
            text = files[0].read_text(encoding="utf8")
            require(
                all(
                    v in text
                    for v in (
                        "历史意见，需重新复核",
                        "不能归因于模型",
                        "50 epochs",
                        "100 epochs",
                    )
                )
                and "999 points" not in text,
                "导出内容异常",
            )
            data["verified_files"] = 1

        def drift(data: dict[str, Any]) -> None:
            """模拟本机索引变化，首版记录必须仍可回查。"""
            originals = {
                ids[key]: store.snapshot(pid, ids[key])
                for key in ("result", "base", "trial")
            }
            chunk = hit["chunk_id"]
            expected = []
            for item_id, snapshot in originals.items():
                key = snapshot["evidence"][0]["chunk_id"]
                changed = item_id == ids["result"]
                require((key == chunk) == changed, "预设变化片段与条目不匹配")
                status = "片段内容已变化，待复核" if changed else "索引文本一致"
                expected.append(f"{item_id} · {key} · {status}")
            with closing(sqlite3.connect(root / "library.sqlite3")) as db, db:
                updated = db.execute(
                    "UPDATE passages SET text=? WHERE paper_id=? AND chunk_id=?",
                    ("Changed", ids["paper"], chunk),
                )
                require(updated.rowcount == 1, "未精确修改预设片段")
            rows = command("check all").splitlines()[1:]
            require(sorted(rows) == sorted(expected), "变化没有精确定位")
            require(
                all(store.snapshot(pid, k) == v for k, v in originals.items()),
                "首版快照被修改",
            )
            data.update(changed=1, unchanged=2)

        def experiment(data: dict[str, Any]) -> None:
            """检验日志配对、排除和报告保存，不依赖前序项目操作。"""
            log = ROOT / "examples/paired_runs.csv"
            params = f'"{log}" base trial accuracy max'
            preview = experiment_command("export " + params, exports, _THREAD)
            save = confirmed(preview, "/experiment export-save ")
            experiment_command(save, exports, _THREAD)
            files = list(exports.glob("report-*.md"))
            require(len(files) == 1, "报告数量异常")
            check_experiment_summary(files[0].read_text(encoding="utf8"))
            data.update(pairs=2, excluded=3, verified_files=1)

        passed = set()
        for action, deps in (
            (ingest, ()),
            (search, (ingest,)),
            (citations, (search,)),
            (collect, (citations,)),
            (revise, (collect,)),
            (publish, (revise,)),
            (drift, (publish,)),
            (experiment, ()),
        ):
            result: dict[str, Any] = {
                "name": action.__name__,
                "model_calls": 0,
                "human_review": False,
            }
            tasks.append(result)
            if not all(d in passed for d in deps):
                result.update(
                    status="blocked",
                    dependencies=[d.__name__ for d in deps if d not in passed],
                )
                continue
            start = time.perf_counter()
            try:
                action(result)
            except Exception as exc:
                result.update(
                    status="failed",
                    error=type(exc).__name__,
                    reason=str(exc)
                    .replace(str(root), "<temp>")
                    .replace(str(ROOT), "<root>")[:200],
                )
            else:
                passed.add(action)
                result["status"] = "passed"
            result["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 3)
    report["counts"] = {
        k: sum(t["status"] == k for t in tasks) for k in ("passed", "failed", "blocked")
    }
    return report


def main() -> int:
    """输出机器可读结果，失败或阻塞时返回非零退出码。"""
    output = verify()
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return int(any(t["status"] != "passed" for t in output["tasks"]))


if __name__ == "__main__":
    raise SystemExit(main())
