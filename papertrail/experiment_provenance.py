"""核验明确指定的本地 Git 提交与配置文件，不执行实验代码。"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from pathlib import Path

from papertrail.experiment_log import read_local_bytes, read_log


def _commit_status(root: Path, expected: str) -> str:
    """只允许完整对象编号，查询对象类型时禁止替换对象和按需拉取。"""
    if not expected:
        return "日志缺少 commit"
    if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", expected, re.I):
        return "需要完整的 Git 提交编号，不能用分支、标签或短编号"
    if root.anchor.startswith(("\\\\", "//")) or root.is_symlink():
        return "需要本地仓库根目录"
    marker = root / ".git"
    if marker.is_symlink() or not marker.is_dir():
        return "指定目录没有独立的 .git 目录"
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
    env.update(
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_TERMINAL_PROMPT="0",
        GIT_OPTIONAL_LOCKS="0",
        GIT_NO_REPLACE_OBJECTS="1",
        GIT_NO_LAZY_FETCH="1",
    )
    try:
        result = subprocess.run(
            [
                "git",
                "--no-lazy-fetch",
                "--no-replace-objects",
                "--git-dir=" + str(marker.absolute()),
                "-c",
                "protocol.allow=never",
                "cat-file",
                "--batch-check=%(objectname) %(objecttype)",
            ],
            input=(expected.lower() + "\n").encode("ascii"),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=8,
            env=env,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "无法运行本地 Git 检查"
    if result.returncode:
        return "本地 Git 查询失败，未确认提交"
    actual = result.stdout.decode("ascii", errors="replace").strip()
    if actual == expected.lower() + " commit":
        return "已找到完整提交 " + expected.lower()
    if actual.endswith(" missing"):
        return "本地未找到该提交"
    return "对象类型或完整编号不符"


def _config_status(config: Path, expected: str) -> str:
    """按文件原始字节核对 SHA256，不解析、打印或加载其中配置。"""
    if not expected:
        return "日志缺少 config_hash"
    digest = expected.lower().removeprefix("sha256:")
    if not re.fullmatch("[0-9a-f]{64}", digest):
        return "需要完整的 SHA256 摘要"
    try:
        actual = hashlib.sha256(read_local_bytes(config)).hexdigest()
    except ValueError:
        return "配置文件不可读、为空或超过 8 MiB"
    if actual != digest:
        return f"配置摘要不一致 · 当前 SHA256 {actual}"
    return "配置摘要一致 · SHA256 " + actual


def verify_run(
    log: Path,
    line: int,
    repository: Path,
    config: Path,
    *,
    expected_log: str | None = None,
) -> str:
    """核验单条实验记录中两个独立的来源声明。

    Parameters
    ----------
    log : Path
        只读 CSV 或 JSONL。
    line : int
        日志物理行号，从 1 开始，CSV 表头不算实验。
    repository, config : Path
        由用户明确提供的仓库根目录和配置文件路径。
    expected_log : str, optional
        先前对照报告的日志 SHA256，防止按旧行号误查已更新的记录。
    """
    runs, digest = read_log(log)
    if expected_log is not None and digest != expected_log.lower():
        raise ValueError("日志摘要不一致，请重新对照后再选行。")
    run = next((row for row in runs if row.line == line), None)
    if run is None:
        raise ValueError("该行不是实验记录，请使用对照报告中的原始行号。")
    return "\n".join(
        [
            f"实验来源核验 · 行 {line} · {run.method} · {run.dataset} / {run.split} "
            f"· 种子 {run.seed} · {run.epochs} 轮 · {run.metric} {run.value}",
            f"日志 SHA256 {digest}",
            "日志与对照报告一致。"
            if expected_log
            else "未指定旧日志摘要，按当前文件核验。",
            "代码 · " + _commit_status(repository, run.commit),
            "配置 · " + _config_status(config, run.config_hash),
            "只检查提交对象和文件字节，无法证明训练实际使用了该版本或配置。",
        ]
    )
