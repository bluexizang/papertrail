"""锁定当前直接依赖的实际传递闭包，排除环境中不再使用的包。"""

from __future__ import annotations

import sys
from importlib.metadata import distributions
from pathlib import Path


def main() -> None:
    """在指定解释器下从已安装元数据生成当前平台锁文件。"""
    expected = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
    if Path(sys.executable).resolve() != expected.resolve():
        raise RuntimeError(f"请使用指定解释器：{expected}")
    root = Path(__file__).resolve().parents[1]
    packages = root / ".runtime" / "site-packages"
    sys.path.insert(0, str(packages))
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    installed = {
        canonicalize_name(item.metadata["Name"]): item
        for item in distributions(path=[str(packages)])
    }
    queue = [
        Requirement(line)
        for line in (root / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    visited: set[tuple[str, tuple[str, ...]]] = set()
    selected = {}
    while queue:
        requirement = queue.pop()
        name = canonicalize_name(requirement.name)
        distribution = installed[name]
        if not requirement.specifier.contains(distribution.version, prereleases=True):
            raise ValueError(f"已安装版本不满足当前约束：{requirement}")
        identity = (name, tuple(sorted(requirement.extras)))
        if identity in visited:
            continue
        visited.add(identity)
        selected[name] = distribution.version
        for text in distribution.requires or []:
            dependency = Requirement(text)
            if dependency.marker is None or any(
                dependency.marker.evaluate({"extra": extra})
                for extra in requirement.extras or [""]
            ):
                queue.append(dependency)
    (root / "requirements.lock.txt").write_text(
        "# Windows / Python 3.10，当前直接依赖的已验证传递闭包。\n"
        + "\n".join(f"{name}=={version}" for name, version in sorted(selected.items()))
        + "\n",
        encoding="utf-8",
    )
    print(f"Locked {len(selected)} distributions")


if __name__ == "__main__":
    main()
