"""用临时项目复演配对、人工决策和来源更正，导出白名单教学摘要。"""

from __future__ import annotations

import argparse
import json
import re
import site
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "求职学习" / "研究判断案例.json"
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
HEADER = (
    "method,dataset,dataset_version,split,seed,epochs,metric,value,commit,config_hash\n"
)
ROWS = (
    "base,toy,r1,val,7,50,F1,80,v1,base\n",
    "trial,toy,r1,val,7,100,F1,82,v1,trial\n",
    "trial,toy,r1,val,7,50,F1,81,v1,trial\n",
    "base,toy,r1,val,8,50,F1,79,v1,base\n",
    "trial,toy,r1,val,8,50,F1,79,v1,trial\n",
    "base,toy,r1,val,9,50,F1,81,v1,base\n",
    "trial,toy,r1,val,9,50,F1,80,v1,trial\n",
)


def require(ok: bool, step: str) -> None:
    """核验回执，不将路径、随机编号和原始回执写入摘要。"""
    if not ok:
        raise AssertionError(step)


def extract(pattern: str, reply: str) -> str:
    """只接受命令实际返回的唯一编号或确认命令。"""
    matches = re.findall(pattern, reply, re.M)
    require(len(matches) == 1, pattern)
    return matches[0]


def run_case() -> dict[str, Any]:
    r"""复演一次合成案例，销毁项目后仅返回可公开的事实。

    Notes
    -----
    脚本只计算表面差值 \(d=c-b\)，配对与样本统计调用产品代码。
    """
    from papertrail.experiment_compare import compare_runs
    from papertrail.experiment_log import read_log
    from papertrail.experiment_plan import repair_plan
    from papertrail.project_commands import project_command
    from papertrail.projects import ProjectStore

    with TemporaryDirectory() as tmp:
        log = Path(tmp) / "模拟实验.csv"
        db = Path(tmp) / "projects.sqlite3"
        store = ProjectStore(db)
        store.create("模拟研究", thread_id="case")

        def command(raw: str) -> str:
            """经真实项目命令处理器操作临时库。"""
            return project_command(store, "case", raw.removeprefix("/project "))

        def decision(body: str) -> str:
            """模拟研究者登记判断。"""
            return extract(r"\[决策\] (\w+) v1", command("add decision " + body))

        log.write_text(HEADER + "".join(ROWS[:2]), encoding="utf-8")
        runs, _ = read_log(log)
        difference = runs[1].value - runs[0].value
        groups = compare_runs(runs, "base", "trial", "F1", "max")
        pair_count = sum(len(group.pairs) for group in groups)
        require(difference == 2 and pair_count == 0, "初始差值和配对数")
        require(
            len(groups) == 2
            and all("训练轮数覆盖不一致，未跨轮数配对" in g.warnings for g in groups),
            "跨轮数警告",
        )
        summary, jobs = repair_plan(runs, "base", "trial", "F1", 50)
        require("可补 2 对 · 预算内 1 对 · 估算 50/50 轮" in summary[0], "预算")
        require(
            len(jobs) == 2
            and jobs[0].startswith("预算内")
            and "种子 7 / 50 轮 · 补 trial" in jobs[0]
            and jobs[1].startswith("暂缓")
            and "种子 7 / 100 轮 · 补 base" in jobs[1],
            "补实验顺序",
        )

        log.write_text(HEADER + "".join(ROWS), encoding="utf-8")
        full, _ = read_log(log)
        paired, extra = compare_runs(full, "base", "trial", "F1", "max")
        require(
            paired.epochs == 50
            and not paired.excluded
            and extra.epochs == 100
            and not extra.pairs
            and len(extra.excluded) == 1,
            "轮数分组",
        )
        values = [
            (p.baseline.seed, p.baseline.value, p.candidate.value, p.gain)
            for p in paired.pairs
        ]
        require(
            values == [(7, 80, 81, 1), (8, 79, 79, 0), (9, 81, 80, -1)]
            and paired.mean == 0
            and paired.sample_sd == 1,
            "配对值",
        )

        keys = []
        for pair in paired.pairs:
            for row in (pair.baseline, pair.candidate):
                preview = command(f'record-run "{log}" {row.line}')
                saved = command(extract(r"^(/project record-run-save .+)$", preview))
                keys.append(extract(r"已登记实验手记 (\w+) v1", saved))
        require(len(set(keys)) == 6, "冻结六行")
        finding = decision("50 轮三对的平均改善为零")
        choice = decision("暂不替换基线，继续复核")
        control = decision("保留验证划分")
        for version, key in enumerate(keys, 1):
            receipt = command(f"link {finding} {version} 支持 {key} 1 配对输入之一")
            require(f"判断 {finding} v{version + 1}" in receipt, "判断版本")
        require(
            "已记录人工关系"
            in command(f"link {choice} 1 支持 {finding} 7 三对均值为零"),
            "下游决策",
        )
        require("暂无待复核判断" in command("pending"), "更正前")

        log.write_text(
            HEADER + "".join(ROWS[:-1]) + ROWS[-1].replace(",80,", ",83,"),
            encoding="utf-8",
        )
        preview = command(f'audit-run "{log}"')
        require(
            "拟停用 1 条" in preview and "暂无待复核判断" in command("pending"),
            "仅预览",
        )
        require(
            all("未停用" in command(f"show-run {key}") for key in keys), "预览无写入"
        )
        receipt = command(extract(r"^(/project audit-run-save .+)$", preview))
        require("已停用 1 条" in receipt, "确认停用")
        store = ProjectStore(db)
        pending = set(re.findall(r"\[待复核\] (\w+)", command("pending")))
        require(pending == {finding, choice} and control not in pending, "传播范围")
        frozen = command(f"show-run {keys[-1]}")
        require("已停用" in frozen and "F1 80" in frozen, "保留旧值")
        active = sum("未停用" in command(f"show-run {key}") for key in keys)
        require(active == 5, "其余来源")
        corrected, _ = read_log(log)
        revised, _ = compare_runs(corrected, "base", "trial", "F1", "max")
        require(
            revised.epochs == 50
            and [p.gain for p in revised.pairs] == [1, 0, 2]
            and revised.mean == 1,
            "重算",
        )

    return {
        "scope": "合成验证集，F1 百分制（0–100），差值用百分点。未训练、未调用模型。",
        "initial": {
            "base": int(runs[0].value),
            "base_epochs": runs[0].epochs,
            "trial": int(runs[1].value),
            "trial_epochs": runs[1].epochs,
            "raw_gain": int(difference),
            "pairs": pair_count,
        },
        "plan": {
            "budget_epochs": 50,
            "possible": len(jobs),
            "selected": 1,
            "deferred": 1,
        },
        "paired": {
            "epochs": paired.epochs,
            "seeds": [row[0] for row in values],
            "base": [int(row[1]) for row in values],
            "trial": [int(row[2]) for row in values],
            "gains": [int(row[3]) for row in values],
            "mean": int(paired.mean),
            "sample_sd": int(paired.sample_sd),
            "pairs": len(values),
            "expected_pairs": 3,
            "excluded_100": len(extra.excluded),
        },
        "judgment": {
            "sources": len(keys),
            "total": len({finding, choice, control}),
            "pending": 0,
        },
        "correction": {
            "seed": corrected[-1].seed,
            "old": int(full[-1].value),
            "new": int(corrected[-1].value),
            "proposed": 1,
            "pending_preview": 0,
            "inactive": len(keys) - active,
            "active": active,
            "pending": len(pending),
            "control_pending": control in pending,
            "gains": [int(p.gain) for p in revised.pairs],
            "mean": int(revised.mean),
            "pairs": len(revised.pairs),
        },
        "steps": steps(),
    }


def steps() -> list[dict[str, str]]:
    """给经过核验的固定案例补上解说，标明输入和输出由谁提供。"""
    rows = [
        (
            "initial",
            "表面提升",
            "种子 7，基线 50 轮 F1 80，候选 100 轮 82。",
            "相减得到 +2 个百分点，训练时长也变了。",
            "脚本设值并相减",
        ),
        (
            "plan",
            "拆开训练轮数",
            "检查可比性，只给 50 轮预算。",
            "0 对可比。两个缺项中可补候选 50 轮，基线 100 轮暂缓。",
            "产品检查和规划",
        ),
        (
            "paired",
            "逐种子对照",
            "脚本补候选并另加种子 8、9，固定 50 轮。",
            "配齐 3/3 对，差值 +1、0、−1，均值 0，样本标准差 1。",
            "产品配对统计",
        ),
        (
            "judgment",
            "登记判断",
            "登记 6 行，三对均值为零 → 暂不替换基线。另记保留验证划分。",
            "三个判断中 0 项待复核。",
            "脚本模拟人工登记，产品保存",
        ),
        (
            "preview",
            "更正一行",
            "把种子 9 的候选 F1 从 80 改为 83，预览核查。",
            "拟停用 1/6 条，待复核仍为 0/3。",
            "脚本改日志，产品预览",
        ),
        (
            "correction",
            "追踪影响",
            "确认停用并重新打开项目，单独重算日志。",
            "2/3 项待复核，独立判断未受影响。三对均值变为 +1，仍需人工决定。",
            "产品追踪并统计",
        ),
    ]
    return [
        dict(zip(("id", "title", "action", "observed", "origin"), row, strict=True))
        for row in rows
    ]


if __name__ == "__main__":
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit(f"请使用 {PYTHON}")
    sys.path[:0] = [str(ROOT), str(ROOT / ".runtime" / "site-packages")]
    site.addsitedir(str(ROOT / ".runtime" / "site-packages"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="更新教学摘要")
    args = parser.parse_args()
    result = json.dumps(run_case(), ensure_ascii=False, indent=2)
    if args.write:
        OUTPUT.write_text(result + "\n", encoding="utf-8", newline="\n")
    print(result)
