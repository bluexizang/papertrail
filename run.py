"""使用固定解释器和项目内依赖启动 PaperTrail。"""

from __future__ import annotations

import os
import site
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")


def main() -> int:
    """校验运行环境并进入命令行。

    Returns
    -------
    int
        命令退出码。
    """
    if Path(sys.executable).resolve() != EXPECTED.resolve():
        print(f"请使用指定解释器：{EXPECTED}", file=sys.stderr)
        return 2
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    local_packages = ROOT / ".runtime" / "site-packages"
    if local_packages.is_dir():
        site.addsitedir(str(local_packages))
        sys.path.insert(0, str(local_packages))
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("LANGSMITH_TRACING", "false")
    if sys.platform == "win32" and "--quiet-console" in sys.argv:
        import ctypes

        runtime = ROOT / ".runtime"
        runtime.mkdir(exist_ok=True)
        log = (runtime / "desktop.log").open("a", encoding="utf-8", buffering=1)
        sys.stdout = log
        sys.stderr = log
        # 仅让当前 Python 进程脱离控制台，不隐藏桌面主窗口。
        ctypes.windll.kernel32.FreeConsole()
    from papertrail.cli import main as cli_main

    return cli_main()


if __name__ == "__main__":
    raise SystemExit(main())
