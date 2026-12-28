"""从仓库内的历史汇总和逐条记录复算求职项目数字，无需运行模型。"""

from __future__ import annotations

import json
import sys
from collections import Counter
from itertools import permutations
from pathlib import Path
from statistics import median
from typing import Any

DOCS = Path(__file__).resolve().parents[1] / "docs"
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
Report = dict[str, Any]


def _load(name: str) -> Report:
    """读取指定的项目报告，不扫描本机运行数据或模型回执。"""
    return json.loads((DOCS / f"{name}.json").read_text(encoding="utf-8"))


def _require(valid: bool, reason: str) -> None:
    """缺失、冲突或不可比的数据不输出为可信结果。"""
    if not valid:
        raise ValueError(reason)


def retrieval(group: Report) -> str:
    r"""核对有标注问题的命中迁移，区分失去部分证据和全部失去。

    Notes
    -----
    两路同时命中数为 \(H_\cap=H_{\mathrm{old}}-L=H_{\mathrm{new}}-G\)，
    其中 \(L\) 表示从有命中变为无命中，\(G\) 表示相反的变化。
    """
    n = group["gold_questions"]
    base, new = (group["summary"][key] for key in ("base", group["selected"]))
    gain = new["new_any"]
    loss = sum(
        bool(row["was_positions"]) and not row["now_positions"]
        for row in group["losses"]
    )
    both = base["any"] - loss
    neither = n - new["any"] - loss
    _require(
        0 < n <= group["questions"]
        and len({(r["paper_id"], r["question_id"]) for r in group["losses"]})
        == len(group["losses"])
        == new["with_loss"]
        and loss == new["lost_any"]
        and both == new["any"] - gain
        and min(both, neither, gain, loss) >= 0
        and all(
            len(x["first_hit"]) == 5
            and all(type(v) is int and v >= 0 for v in x["first_hit"])
            and 0 <= x["all"] <= x["any"] == sum(x["first_hit"])
            for x in (base, new)
        ),
        "有证据题数、首个命中位置或新旧得失不一致",
    )
    return (
        f"QASPER 单篇 Top-5（汇总及丢失记录）  {group['papers']} 篇 "
        f"{group['questions']} 问，带证据 {n} 问\n"
        f"  命中 {base['any']}/{n} → {new['any']}/{n}，"
        f"完整覆盖 {base['all']}/{n} → {new['all']}/{n}\n"
        f"  均命中 {both}，新增 {gain}，全失 {loss}，均未命中 {neither}\n"
        f"  截取前三位  {sum(base['first_hit'][:3])} → {sum(new['first_hit'][:3])}，"
        f"新方案第 4、5 位首次命中 {sum(new['first_hit'][3:5])} 题"
    )


def replay(record: Report) -> str:
    r"""用所有已完成轨迹求观察长度均值，逐条累计可见摘录。

    Notes
    -----
    估算观察量降幅为 \(1-\sum_i t_{i,\mathrm{auto}}/\sum_i t_{i,\mathrm{orig}}\)。
    无引用轨迹仍参与长度统计，不增加摘录分母。
    """
    rows = record["rows"]
    n = len(rows)
    quotes = sum(r["quoted"] for r in rows)
    _require(
        n > 0
        and n
        == len({r["task"] for r in rows})
        == record["completed"]
        == record["attempts"]
        and all(r["status"] == "completed" for r in rows)
        and quotes == record["quotes"]
        and sum(bool(r["quoted"]) for r in rows) == record["with_quotes"],
        "轨迹缺失、重复、未完成或引用总数异常",
    )
    lines = [f"MDA-QA 逐条回放  {n} 条轨迹，{record['with_quotes']} 条有摘录"]
    totals: dict[str, int] = {}
    for key, label in (
        ("original", "完整"),
        ("automatic", "自动压缩"),
        ("externalized", "再移出"),
        ("reread", "回读"),
    ):
        views = [r["views"][key] for r in rows]
        hits = sum(v["quote_hits"] for v in views)
        totals[key] = sum(v["observation_tokens"] for v in views)
        average = round(totals[key] / n)
        saved = record["summary"][key]
        _require(
            all(0 <= r["views"][key]["quote_hits"] <= r["quoted"] for r in rows)
            and all(v["observation_tokens"] >= 0 for v in views)
            and hits == saved["quote_hits"]
            and average == saved["mean_observation_tokens"],
            f"{label}逐条记录与汇总不一致",
        )
        lines.append(f"  {label}  平均估算 Token {average:,}，摘录 {hits}/{quotes}")
    longer = sum(
        r["views"]["reread"]["observation_tokens"]
        > r["views"]["original"]["observation_tokens"]
        for r in rows
    )
    _require(totals["original"] > 0, "原始观察为空，无法计算降幅")
    drop = 1 - totals["automatic"] / totals["original"]
    lines.append(f"  自动压缩减少 {drop:.1%}，回读后超过原始长度 {longer}/{n}")
    return "\n".join(lines)


def latency(entry: Report) -> str:
    """从交替样本分别取中位数，先确认两路结果一致。"""
    scan, batch = (entry["samples_ms"][key] for key in ("scan", "batch"))
    _require(
        entry["identical_top5"] is True
        and len(scan) == len(batch) > 0
        and all(t > 0 for t in [*scan, *batch])
        and all(
            median(values) == entry["median_ms"][key]
            for key, values in entry["samples_ms"].items()
        ),
        "检索结果不同、计时样本缺失或中位数不符",
    )
    return (
        f"本机 100 篇范围关键词检索  各 {len(scan)} 次，Top-5 一致，"
        f"中位数 {median(scan):.3f} → {median(batch):.3f} ms"
    )


def selection(groups: Report) -> str:
    """汇总三个固定题组，保留漏目标与多带记录的交集。"""
    counts: Counter[str] = Counter()
    for version in ("v4", "v5", "v6"):
        group = groups[version]["正例统计"]["挑选前三"]
        _require(
            group["正例"] > 0 and group["可选齐"] + group["漏目标题"] == group["正例"],
            f"{version} 题数不完整",
        )
        counts.update(group)
    complete, exact = counts["可选齐"], counts["集合全对"]
    extra, n = counts["含无关题"], counts["正例"]
    _require(
        0 <= exact <= complete == n - counts["漏目标题"]
        and complete - exact <= extra <= n - exact,
        "候选集合的数量不一致",
    )
    return (
        f"手记挑选前三（已见合成正例）  可选齐 {complete}/{n}，集合全对 {exact}/{n}，"
        f"混有非目标 {extra}，其中已找齐 {complete - exact}"
    )


def paper_pairs(pairs: Report, group: Report) -> str:
    r"""在同一篇内配对，排除无证据题后计算论文等权命中率。

    Notes
    -----
    有可评分题的论文数为 \(m\)，第 \(i\) 篇命中 \(h_i\) 题，
    等权命中率为 \(\frac{1}{m}\sum_i h_i/n_i\)，与按题平均分开。
    """
    rows = pairs["groups"]
    _require(
        pairs["source_digest"] == group["source_digest"]
        and pairs["columns"] == ["both", "gain", "loss", "neither", "papers"]
        and all(
            len(row) == 5
            and all(type(x) is int and x >= 0 for x in row)
            and sum(row[:4]) > 0
            and row[4] > 0
            for row in rows
        ),
        "按篇配对缺少来源或有效问题",
    )
    base, new = (group["summary"][key] for key in ("base", group["selected"]))
    both, gain, loss, neither = [sum(row[i] * row[4] for row in rows) for i in range(4)]
    count = sum(row[4] for row in rows)
    _require(
        0 < count <= group["papers"]
        and both + gain + loss + neither == group["gold_questions"]
        and both + loss == base["any"]
        and both + gain == new["any"]
        and (gain, loss) == (new["new_any"], new["lost_any"]),
        "按篇还原的命中与逐题汇总不符",
    )
    improved = sum(c for _, added, lost, _, c in rows if added > lost)
    worse = sum(c for _, added, lost, _, c in rows if added < lost)
    rates = [
        sum((r[0] + r[i]) * r[4] / sum(r[:4]) for r in rows) / count for i in (2, 1)
    ]
    return (
        f"有证据题的 {count} 篇论文  净增 {improved} 篇，净减 {worse} 篇，"
        f"持平 {count - improved - worse} 篇，按篇等权 {rates[0]:.2%} → {rates[1]:.2%}"
    )


def note_depth(notes: Report, report: Report) -> str:
    """仅截取同一次本机排序的前缀，逐组核对已有的前三和全部候选统计。"""
    _require(
        notes["suite_sha256"] == report["题库LF"]
        and set(notes["suite_sha256"]) == {"v4", "v5", "v6"}
        and notes["columns"]
        == ["suite", "targets", "shown", "matched_positions", "questions"],
        "候选顺序统计来源不一致",
    )
    out = ["手记候选前缀（已见合成正例，未模拟真实选择）"]
    for k in (1, 2, 3, 6):
        groups: dict[str, Counter[str]] = {s: Counter() for s in report["题库LF"]}
        for s, needed, size, positions, n in notes["groups"]:
            _require(
                s in groups
                and all(type(v) is int for v in (needed, size, n, *positions))
                and 1 <= needed <= 3
                and 0 <= size <= 6
                and n > 0
                and len(positions) <= needed
                and positions == sorted(set(positions))
                and all(1 <= p <= size for p in positions),
                "候选位置越界或出现重复",
            )
            shown = min(k, size)
            found = sum(p <= k for p in positions)
            groups[s].update(
                {
                    "正例": n,
                    "多目标题": n * (needed > 1),
                    "可选齐": n * (found == needed),
                    "多目标可选齐": n * (found == needed and needed > 1),
                    "集合全对": n * (found == needed == shown),
                    "展示条": n * shown,
                    "无关条": n * (shown - found),
                    "含无关题": n * (shown > found),
                }
            )
        if k in (3, 6):
            method = "挑选前三" if k == 3 else "挑选全部"
            for s, c in groups.items():
                saved = report["强制语义"][s]["正例统计"][method]
                _require(
                    bool(c) and all(v == saved[key] for key, v in c.items()),
                    "候选分组统计不符",
                )
        total = sum(groups.values(), Counter())
        out.append(
            f"  前{k}条  可选齐 {total['可选齐']}/{total['正例']}，"
            f"多目标可选齐 {total['多目标可选齐']}/{total['多目标题']}，"
            f"集合全对 {total['集合全对']}，"
            f"非目标记录 {total['无关条']}/{total['展示条']}"
        )
    return "\n".join(out)


def scope_cost(cost: Report) -> str:
    """核对四种方法的全部排列、查询次数和原始计时，再分别计算中位数。"""
    names = ["repeat", "catalog", "keys", "batch"]
    orders = {"".join(p) for p in permutations("rckb")}
    _require(
        cost["columns"] == ["scope", "order", *(n + "_ns" for n in names)]
        and all(len(row) == 6 for row in cost["rows"])
        and cost["controls"] == 28
        and len(cost["rows"]) * 4 == cost["verified_searches"] == 288,
        "检索对照数量或列顺序错误",
    )
    out = ["本机关键词检索分解  逐篇查目录 / 目录查一次 / 读取全部键 / 范围主键"]
    for n in (1, 20, 100):
        group = [row for row in cost["rows"] if row[0] == n]
        _require(
            len(group) == len(orders) and {row[1] for row in group} == orders,
            "顺序不均衡",
        )
        cells = []
        for i, name in enumerate(names, 2):
            values = [row[i] for row in group]
            entry = cost["summary"][str(n)][name]
            ms = median(values) / 1e6
            _require(
                all(type(x) is int and x > 0 for x in values)
                and round(ms, 4) == entry["median_ms"]
                and entry["connections"]
                == entry["selects"]
                == (n if name == "repeat" else 1),
                "检索耗时或查询次数不符",
            )
            cells.append(f"{ms:.2f}")
        out.append(f"  {n} 篇  " + " / ".join(cells) + " ms")
        if n == 100:
            faster = [sum(r[5] < r[i] for r in group) for i in (2, 3, 4)]
            out.append(
                "  100 篇的 24 组配对中，范围主键比前三种方法分别快 "
                + " / ".join(map(str, faster))
                + " 组"
            )
    return "\n".join(out)


def comparison(report: Report, followups: Report) -> str:
    """逐题复算短答与出处联合命中，分开报告事后解析和原始判据。"""
    paper, memory = report["paper"], report["memory"]
    _require(
        report["attempted"] == report["completed"] == paper["n"] + memory["n"]
        and all(
            row[k]["grounded_joint"] == (row[k]["em"] and row[k]["official"])
            for row in paper["items"].values()
            for k in ("local", "flash")
        ),
        "小样本首答不完整",
    )

    def score(block: Report, model: str, metric: str) -> str:
        """验证同一模型和协议下的分母与逐题结果。"""
        values = [row[model][metric] for row in block["items"].values()]
        _require(
            len(values) == block["n"] > 0
            and all(isinstance(value, bool) for value in values)
            and sum(values) == block[model][metric],
            "逐题首答与汇总不一致",
        )
        return f"{sum(values)}/{len(values)}"

    local, flash = (score(paper, k, "grounded_joint") for k in ("local", "flash"))
    paired = Counter(
        (r["local"]["grounded_joint"], r["flash"]["grounded_joint"])
        for r in paper["items"].values()
    )
    strict = [score(memory, k, "exact") for k in ("local", "flash")]
    relaxed = score(memory, "flash", "integer_exact")
    items = list(followups["items"].values())
    source = sum(r["source_match"] for r in items)
    exact = sum(r["exact"] for r in items)
    pilot = followups["phases"]["pilot"]
    _require(
        len(items) == pilot["received"] == pilot["n"] > 0
        and exact == pilot["exact"]
        and all(r["exact"] == (r["source_match"] and r["answer_match"]) for r in items),
        "新主题短答记录不完整",
    )
    return (
        f"给定证据的论文短答  本机 {local}，Flash {flash}，"
        f"均对 {paired[True, True]}，仅本机对 {paired[True, False]}，"
        f"仅 Flash 对 {paired[False, True]}，均错 {paired[False, False]}\n"
        f"记忆短答原协议  本机 {strict[0]}，Flash {strict[1]}，"
        f"Flash 事后接受整数 {relaxed}\n"
        f"本机新主题  来源 {source}/{len(items)}，回答与来源联合 {exact}/{len(items)}"
    )


def reservations(before: Report, after: Report) -> str:
    """核实同一受控竞争中申请量、限额和实际账本占用。"""
    a, b = before["same_owner_race"], after["same_owner_race"]
    _require(
        a["limit"] == b["limit"]
        and a["per_request"] == b["per_request"]
        and all(
            r["session_used"] == r["per_request"] * r["accepted"]
            and r["over_limit"] == (r["session_used"] > r["limit"])
            for r in (a, b)
        ),
        "预算条件或账本占用不一致",
    )
    return (
        f"同轮两线程各申请 {a['per_request']}，限额 {a['limit']}，"
        f"账本占用 {a['session_used']} → {b['session_used']}"
    )


def main() -> int:
    """只在所有报告交叉检查通过后输出数字，不改写原文件。"""
    runtime = _load("工程质量/运行验收_20261221")["runtime"]
    holdout = _load("工程质量/证据检索对照_20261227")["holdout"]
    notes = _load("工程质量/手记挑选上限_20261228")
    detail = _load("工程质量/求职指标分解_20261228")
    lines = [
        retrieval(holdout),
        paper_pairs(detail["papers"], holdout),
        replay(runtime["replay"]),
        latency(runtime["latency"]["100"]),
        scope_cost(detail["cost"]),
        selection(notes["强制语义"]),
        note_depth(detail["notes"], notes),
        comparison(
            _load("工程质量/Flash同题对照_20261227"),
            _load("工程质量/结构化记忆追问_20261227"),
        ),
        reservations(_load("求职学习/后端并发实验"), _load("求职学习/派发租约复测")),
    ]
    print("以下复算各次历史记录，不调用模型，不重跑检索。", *lines, sep="\n\n")
    return 0


if __name__ == "__main__":
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit(f"请使用 {PYTHON}")
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
