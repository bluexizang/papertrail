"""一次性核查或显式前台轮询，按 Ctrl+C 停止，不建立后台任务。"""

from __future__ import annotations

import argparse
import math
import site
import sys
from collections.abc import Iterator
from pathlib import Path
from threading import Event

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
site.addsitedir(str(ROOT / ".runtime" / "site-packages"))

from papertrail.manuscript_review import MANUSCRIPT_HELP, manuscript_report  # noqa: E402


def changes(args: list[str], interval: float, stop: Event) -> Iterator[str]:
    """轮询全部获准文件，内容摘要变化、报错或恢复时重新输出。

    Parameters
    ----------
    args : list[str]
        和终端 manuscript 子命令相同的位置参数。
    interval : float
        两次轮询的间隔秒数。
    stop : Event
        调用方可随时设置停止信号。
    """
    if not math.isfinite(interval) or not 0.1 <= interval <= 3600:
        raise ValueError("间隔须在 0.1 至 3600 秒之间。")
    previous = None
    while not stop.is_set():
        try:
            current = manuscript_report(args)
        except ValueError as error:
            current = f"本次检查未完成，旧结果暂不可用 · {error}"
        if current != previous:
            yield current
            previous = current
        if stop.wait(interval):
            break


def main(argv: list[str] | None = None) -> int:
    """不带 --watch 时只运行一次，拒绝非法参数或不可读文件。"""
    parser = argparse.ArgumentParser(description=__doc__, epilog=MANUSCRIPT_HELP)
    parser.add_argument("fields", nargs=10, metavar="参数")
    parser.add_argument("--version", help="指定数据版本")
    parser.add_argument("--watch", action="store_true", help="前台监听，按 Ctrl+C 停止")
    parser.add_argument("--max-updates", type=int, help="限制报告次数，包含首次")
    parser.add_argument(
        "--interval", type=float, default=1.0, help="轮询间隔秒数，默认 1"
    )
    args = parser.parse_args(argv)
    if args.max_updates is not None and (not args.watch or args.max_updates < 1):
        parser.error("--max-updates 须与 --watch 搭配并为正整数。")
    fields = args.fields + (
        ["--version", args.version] if args.version is not None else []
    )
    try:
        if not args.watch:
            print(manuscript_report(fields))
            return 0
        print("前台监听 · 按 Ctrl+C 停止", flush=True)
        for i, result in enumerate(changes(fields, args.interval, Event()), 1):
            print(f"第 {i} 次更新\n{result}", flush=True)
            if i == args.max_updates:
                return 2 if result.startswith("本次检查未完成") else 0
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("已停止监听。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
