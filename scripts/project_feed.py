"""仅在用户明确启动的前台执行已经授权的分类检查，按 Ctrl+C 退出。"""

from __future__ import annotations

import argparse
import re
import site
import sqlite3
import sys
from pathlib import Path
from threading import Event

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
site.addsitedir(str(ROOT / ".runtime" / "site-packages"))

from papertrail.project_feed import run_feed  # noqa: E402
from papertrail.projects import ProjectStore  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """必须同时提供已授权的问题、会话及联网开关。"""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--thread", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument(
        "--online",
        action="store_true",
        required=True,
        help="确认本次允许请求固定 arXiv 分类 API",
    )
    args = parser.parse_args(argv)
    path = ROOT / "data" / "projects.sqlite3"
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.thread) or not re.fullmatch(
        "[a-f0-9]{12}", args.question
    ):
        parser.error("会话或问题编号无效。")
    try:
        if not path.is_file():
            raise ValueError("请先在终端确认问题订阅。")
        for message in run_feed(
            ProjectStore(path), args.thread, args.question, Event()
        ):
            print(message, flush=True)
    except KeyboardInterrupt:
        print("已停止本次前台检查。撤销授权请在终端使用 /project feed-stop 问题ID。")
    except (OSError, sqlite3.Error):
        print("无法读取有效授权，请在终端确认订阅。", file=sys.stderr)
        return 2
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
