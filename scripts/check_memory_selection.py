"""复算已见手记的候选覆盖和阅读负担，不执行选择、确认或发送。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import sys
import tempfile
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
if __name__ == "__main__":
    if not PYTHON.samefile(sys.executable):
        raise SystemExit(f"请用 {PYTHON} 运行。")
    sys.path.insert(0, str(ROOT))
    sys.path.extend(
        [str(ROOT / ".runtime/site-packages"), str(PYTHON.parent / "lib/site-packages")]
    )

# 独立脚本以 -I -S 运行，先限定本地导入路径，再导入与产品相同的实现。
from papertrail import project_memory, project_recall, project_semantic  # noqa: E402
from papertrail.projects import ProjectStore  # noqa: E402
from scripts.check_memory_transfer import FIXTURES  # noqa: E402

SUITES = ("v4", "v5", "v6")
MODES = ("词面", "强制语义")
METHODS = ("自动", "显式", "挑选")
REPEATS = 3
Row = dict[str, Any]


def digest(path: Path) -> str:
    """按原始 UTF-8 字节统一行尾后校验。"""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read_suite(name: str) -> list[Row]:
    """限定已见题库，在解析前校验字节指纹。"""
    if name not in SUITES:
        raise ValueError("只能使用已见的 v4 至 v6。")
    raw = (
        (ROOT / f"scripts/fixtures/memory_transfer_{name}.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    if hashlib.sha256(raw).hexdigest() != FIXTURES[name]:
        raise ValueError("合成题库指纹不符。")
    return json.loads(raw)


def score(targets: list[str], items: list[str]) -> dict[str, int]:
    r"""对单个正例计数，显示窗口与允许挑选的条数分开。

    Notes
    -----
    设目标为 \(G\)，当前可见候选为 \(C\)。可选齐要求
    \(G \subseteq C \land |G| \le 3\)。不假定用户一定能挑对。
    """
    goal, shown = set(targets), set(items)
    if (
        not goal
        or len(goal) != len(targets)
        or len(shown) != len(items)
        or len(items) > 6
    ):
        raise ValueError("需要非空目标，候选不得重复或超过六条。")
    return {
        "正例": 1,
        "可选齐": int(len(goal) <= 3 and goal <= shown),
        "集合全对": int(goal == shown),
        "漏目标题": int(bool(goal - shown)),
        "漏目标条": len(goal - shown),
        "完全未命中": int(not goal & shown),
        "含无关题": int(bool(shown - goal)),
        "无关条": len(shown - goal),
        "展示条": len(items),
        "多目标题": int(len(goal) > 1),
        "多目标可选齐": int(1 < len(goal) <= 3 and goal <= shown),
    }


class Probe:
    """禁止强制语义组静默降级，词面组反向检查确实无模型输出。"""

    def __init__(self, semantic: bool) -> None:
        self.semantic = semantic
        self.calls = 0

    def __call__(
        self, query: str, texts: list[str], *, timeout_s: float = 0.8
    ) -> list[float] | None:
        self.calls += 1
        values = project_semantic.semantic_scores(query, texts, timeout_s=timeout_s)
        if self.semantic:
            if (
                values is None
                or len(values) != len(texts)
                or not all(map(math.isfinite, values))
            ):
                raise RuntimeError("本机语义缺失、超时或异常，拒绝生成混合结果。")
        elif values is not None:
            raise RuntimeError("词面组意外加载语义模型。")
        return values


def prepare(path: Path, group: Row) -> tuple[ProjectStore, dict[str, str]]:
    """在独占临时库中建立同项目新会话和异项目干扰。"""
    if path.exists():
        raise FileExistsError(path)
    store = ProjectStore(path)
    main = store.create("合成", thread_id="author")["id"]
    other = store.create("干扰", thread_id="other")["id"]
    ids = {}
    for label, (kind, text) in group["notes"].items():
        ids[store.add(main, kind, text, "author")["id"]] = label
        store.add(other, kind, text + " PT_FOREIGN", "other")
    fresh = ProjectStore(path)
    fresh.bind("reader", main)
    return fresh, ids


def timed(
    store: ProjectStore, ids: dict[str, str], method: str, query: str
) -> tuple[list[str], float]:
    """计入会话绑定、读取和排序，排除打印、手动选择和生成。"""
    start = time.perf_counter_ns()
    rows = project_memory._candidates(
        store, "reader", query, None, method == "自动", shortlist=method == "挑选"
    )
    elapsed = (time.perf_counter_ns() - start) / 1e6
    if len(rows) > (6 if method == "挑选" else 3) or any(
        item["id"] not in ids or "PT_FOREIGN" in item["text"] for item in rows
    ):
        raise RuntimeError("候选越界或数量超限。")
    return [ids[item["id"]] for item in rows], elapsed


def run_suite(name: str, groups: list[Row], directory: Path, probe: Probe) -> Row:
    """同题轮换三种方法的执行顺序，每题只计分一次。"""
    metrics: dict[str, Counter] = defaultdict(Counter)
    timings: dict[str, list[float]] = defaultdict(list)
    checks = Counter()
    semantic_calls = Counter()
    for index, group in enumerate(groups):
        store, ids = prepare(directory / f"{name}-{index}.sqlite3", group)
        for i, (query, targets) in enumerate(group["cases"]):
            if project_memory.note_prompt(store, "unbound", query, automatic=True):
                raise RuntimeError("未绑定会话出现候选。")
            if not targets:
                found, _ = timed(store, ids, "自动", query)
                checks.update({"负例": 1, "自动误报": int(bool(found))})
                continue
            first = {}
            for rep in range(REPEATS):
                offset = (i + index + rep) % len(METHODS)
                for method in METHODS[offset:] + METHODS[:offset]:
                    before = probe.calls
                    found, ms = timed(store, ids, method, query)
                    timings[method].append(ms)
                    if rep:
                        if first[method] != found:
                            raise RuntimeError("重复调用的候选或顺序不一致。")
                        continue
                    first[method] = found
                    semantic_calls[method] += probe.calls - before
            shown = {
                "自动": first["自动"],
                "显式": first["显式"],
                "挑选前三": first["挑选"][:3],
                "挑选全部": first["挑选"],
            }
            scored = {key: score(targets, items) for key, items in shown.items()}
            for key, values in scored.items():
                metrics[key].update(values)
                if name == "v6" and 3 <= i < 6:
                    metrics[key]["条件可选齐"] += values["可选齐"]
            for key in ("自动", "显式", "挑选前三"):
                change = scored["挑选全部"]["可选齐"] - scored[key]["可选齐"]
                checks.update(
                    {
                        key + "至全部新增": int(change > 0),
                        key + "至全部损失": int(change < 0),
                    }
                )
    if semantic_calls["挑选"] != metrics["挑选全部"]["正例"]:
        raise RuntimeError("挑选语义尝试次数不符。")
    return {
        "正例统计": metrics,
        "核对": checks,
        "正例耗时": latency(timings, semantic_calls, probe.semantic),
    }


def latency(times: dict[str, list[float]], attempts: Counter, semantic: bool) -> Row:
    r"""逐方法合并三轮正例，用中位数之比 \(m_i / m_{\rm 显式}\) 归一化。"""
    baseline = statistics.median(times["显式"])
    return {
        method: {
            "样本": len(values),
            "中位毫秒": round(statistics.median(values), 3),
            "P95毫秒": round(sorted(values)[math.ceil(0.95 * len(values)) - 1], 3),
            "中位耗时相对显式": round(statistics.median(values) / baseline, 3),
            "每轮语义尝试": attempts[method],
            "每轮语义成功": attempts[method] if semantic else 0,
        }
        for method, values in times.items()
    }


def evaluate(modes: tuple[str, ...]) -> Row:
    """只生成脱敏聚合，词面组指向不存在的模型目录。"""
    fixtures = {name: read_suite(name) for name in SUITES}
    files = [
        Path(__file__),
        Path(project_recall.__file__),
        Path(project_memory.__file__),
        Path(project_semantic.__file__),
        ROOT / "papertrail/projects.py",
        ROOT / "papertrail/request_scope.py",
        ROOT / "papertrail/turn_commands.py",
    ]
    report: Row = {
        "范围": "已见合成候选上限，无用户选择和模型回答",
        "题库LF": {name: FIXTURES[name] for name in SUITES},
        "源码LF": {p.name: digest(p) for p in files},
        "正例重复次数": REPEATS,
    }
    for mode in modes:
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            probe = Probe(mode == "强制语义")
            models = (
                project_semantic._DIRECTORY if probe.semantic else directory / "absent"
            )
            with (
                patch.object(project_semantic, "_DIRECTORY", models),
                patch.object(project_recall, "semantic_scores", probe),
            ):
                probe("合成预热", ["仅复核本机可用性"], timeout_s=8)
                report[mode] = {
                    name: run_suite(name, data, directory, probe)
                    for name, data in fixtures.items()
                }
            if probe.semantic:
                report["本机模型SHA256"] = project_semantic._FILES
    return report


def save(path: Path, report: Row) -> None:
    """仅新建文件，拒绝覆盖已存结果。"""
    data = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(data + "\n")


def offline(event: str, args: tuple[Any, ...]) -> None:
    """禁止评测进程外联和启动子进程。"""
    if event in {
        "socket.connect",
        "socket.getaddrinfo",
        "subprocess.Popen",
        "os.system",
    }:
        raise RuntimeError("只允许离线评测。")


def main() -> None:
    """独立运行两个模式，默认将新结果保存到本机运行目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("both", "lexical", "semantic"), default="both"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / ".runtime" / f"memory_selection_{uuid.uuid4().hex}.json",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    platform.system()
    sys.addaudithook(offline)
    modes = {"both": MODES, "lexical": MODES[:1], "semantic": MODES[1:]}
    save(args.output, evaluate(modes[args.mode]))
    print(args.output)


if __name__ == "__main__":
    main()
