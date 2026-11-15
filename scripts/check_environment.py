"""检查 PaperTrail 的解释器、依赖清单与原始源码快照。"""

from __future__ import annotations

import hashlib
import json
import os
import site
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

EXPECTED_EXECUTABLE = Path(
    r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe"
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_ROOT = PROJECT_ROOT / "references" / "odr-1b7d2e8"
PACKAGES = (
    "langchain",
    "langchain-core",
    "langchain-openai",
    "langgraph",
    "langgraph-checkpoint-sqlite",
    "mcp",
    "qdrant-client",
    "pypdf",
    "starlette",
    "uvicorn",
    "pydantic",
)


def installed_versions() -> dict[str, str | None]:
    """读取包分发版本，不导入包或触发模型加载。

    Returns
    -------
    dict[str, str | None]
        包名与已安装版本；不存在时为 None。
    """
    versions: dict[str, str | None] = {}
    for package in PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def verify_snapshot() -> dict[str, bool]:
    """按 Git blob 格式核验原始文本文件。

    Returns
    -------
    dict[str, bool]
        文件相对路径与内容哈希是否匹配。
    """
    manifest_path = SNAPSHOT_ROOT / "SOURCE_MANIFEST.json"
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    results: dict[str, bool] = {}
    for entry in manifest["files"]:
        file_path = SNAPSHOT_ROOT / entry["path"]
        content = file_path.read_bytes()
        header = f"blob {len(content)}\0".encode("ascii")
        # SHA-1 仅用于与 Git 的原始文件标识对照。
        actual_sha = hashlib.sha1(header + content).hexdigest()
        results[entry["path"]] = actual_sha == entry["blob_sha"]
    return results


def main() -> int:
    """输出只读检查结果，并在解释器或快照不匹配时返回失败。

    Returns
    -------
    int
        0 表示检查通过，1 表示解释器或源码快照不匹配。
    """
    sys.stdout.reconfigure(encoding="utf-8")
    local_packages = PROJECT_ROOT / ".runtime" / "site-packages"
    if local_packages.is_dir():
        site.addsitedir(str(local_packages))
        sys.path.insert(0, str(local_packages))
    actual_executable = os.path.normcase(os.path.realpath(sys.executable))
    expected_executable = os.path.normcase(os.path.realpath(EXPECTED_EXECUTABLE))
    snapshot_matches = verify_snapshot()
    valid = (
        actual_executable == expected_executable
        and sys.version_info >= (3, 10)
        and all(snapshot_matches.values())
    )
    report = {
        "executable": sys.executable,
        "expected_executable_matches": (actual_executable == expected_executable),
        "python_version": sys.version.split()[0],
        "packages": installed_versions(),
        "snapshot_matches": snapshot_matches,
        "status": "passed" if valid else "failed",
        "scope": "环境与原始快照检查；未验证依赖兼容或 Agent 功能",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
