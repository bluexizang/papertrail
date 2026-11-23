"""检查当前解释器和锁文件对应依赖，不读取密钥内容。"""

from __future__ import annotations

import json
import site
import sys
from importlib import metadata
from pathlib import Path


def main() -> int:
    """核对当前锁定依赖，输出可用于复现的环境摘要。"""
    expected = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
    root = Path(__file__).resolve().parents[1]
    packages = root / ".runtime" / "site-packages"
    site.addsitedir(str(packages))
    sys.path.insert(0, str(packages))
    sys.stdout.reconfigure(encoding="utf-8")
    mismatches = []
    for line in (
        (root / "requirements.lock.txt").read_text(encoding="utf-8").splitlines()
    ):
        if "==" not in line:
            continue
        name, version = line.split("==", 1)
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError:
            actual = None
        if actual != version:
            mismatches.append({"package": name, "expected": version, "actual": actual})
    valid = Path(sys.executable).resolve() == expected.resolve() and not mismatches
    print(
        json.dumps(
            {
                "valid": valid,
                "python": sys.executable,
                "dependency_mismatches": mismatches,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
