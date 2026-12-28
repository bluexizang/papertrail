"""在独立临时目录运行白名单内的本地教学实验。"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

_USAGE = "用法：/experiment lab selection 候选数(1–64) 样本数(10–4096) 种子(0–999999)"


def selection_report(args: list[str]) -> str:
    r"""展示相同真实正确率下的筛选偏差，差值单位为百分点。

    设 \(R=1000\)，每轮 \(n\) 个样本，差值为
    \(100\sum_r(V_{j_k,r}-T_{j_k,r})/(Rn)\)。

    Parameters
    ----------
    args : list[str]
        只允许固定实验名和三个十进制整数。

    Returns
    -------
    str
        固定种子的可复现实验报告，不包含路径或会话数据。
    """
    if (
        len(args) != 4
        or args[0] != "selection"
        or not all(re.fullmatch("[0-9]{1,6}", value) for value in args[1:])
    ):
        raise ValueError(_USAGE)
    candidates, samples, seed = map(int, args[1:])
    if not (1 <= candidates <= 64 and 10 <= samples <= 4096):
        raise ValueError(_USAGE)
    worker = Path(__file__).resolve().with_name("selection_worker.py")
    env = {
        key: os.environ[key] for key in ("SystemRoot", "WINDIR") if key in os.environ
    }
    try:
        with tempfile.TemporaryDirectory(prefix="papertrail-lab-") as directory:
            result = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    "-B",
                    str(worker),
                    str(candidates),
                    str(samples),
                    str(seed),
                ],
                cwd=directory,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                check=True,
                timeout=10,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        rows = json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        raise ValueError("小实验超过 10 秒，已停止，可重试。") from None
    except (OSError, subprocess.SubprocessError, ValueError):
        raise ValueError("本地小实验未完成，请检查解释器与内置程序。") from None
    lines = [
        "合成小实验 · 验证集择优偏差",
        f"1000 轮 · 每组验证和独立测试各 {samples} 个样本 · 种子 {seed}",
        "每个候选的真实正确率均为 50%。每轮只按验证分选最高者，并列取最早者。",
        "候选数 | 平均验证正确率 | 平均独立测试正确率 | 验证减测试（百分点）",
    ]
    denominator = 1000 * samples
    for count, validation, test in rows:
        lines.append(
            f"{count} | {validation / denominator:.2%} | {test / denominator:.2%} | "
            f"{100 * (validation - test) / denominator:+.2f}"
        )
    lines.extend(
        [
            "各行共享同一批候选的前缀。筛选越多，越容易选中验证集上偶然得高分的候选。",
            "独立测试不参与筛选。结果仅演示抽样波动，不能估算真实模型的提升。",
            f"复现命令：/experiment lab selection {candidates} {samples} {seed}",
        ]
    )
    return "\n".join(lines)
