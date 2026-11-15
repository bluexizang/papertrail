"""记录项目隔离安装的实际分发版本，不混入原环境包。"""

from __future__ import annotations

import sys
from importlib.metadata import distributions
from pathlib import Path


def main() -> None:
    """使用指定解释器生成项目依赖锁文件。"""
    expected = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
    if Path(sys.executable).resolve() != expected.resolve():
        raise RuntimeError(f"请使用指定解释器：{expected}")
    root = Path(__file__).resolve().parents[1]
    packages = root / ".runtime" / "site-packages"
    versions = {
        item.metadata["Name"]: item.version
        for item in distributions(path=[str(packages)])
    }
    destination = root / "requirements.lock.txt"
    destination.write_text(
        "# Windows / Python 3.10 项目内依赖；由实际已验证安装记录生成。\n"
        + "\n".join(
            f"{name}=={version}"
            for name, version in sorted(
                versions.items(), key=lambda item: item[0].casefold()
            )
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Recorded {len(versions)} distributions")


if __name__ == "__main__":
    main()
