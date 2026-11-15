"""导出不含密钥、原始论文、运行数据和依赖目录的源码包。"""

from __future__ import annotations

import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main() -> None:
    """按明确白名单打包，并检查本机 API 密钥未被包含。"""
    expected = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
    if Path(sys.executable).resolve() != expected.resolve():
        raise RuntimeError(f"请使用指定解释器：{expected}")
    root = Path(__file__).resolve().parents[1]
    directories = {
        "papertrail",
        "tests",
        "scripts",
        "docs",
        "evaluation",
        "examples",
        "design-system",
        "references",
    }
    suffixes = {".py", ".md", ".txt", ".json", ".html", ".css", ".js", ".jpg", ".toml"}
    filenames = {
        "run.py",
        "README.md",
        "LICENSE",
        "CHANGELOG.md",
        "THIRD_PARTY_NOTICES.md",
        "pyproject.toml",
        "requirements.txt",
        "requirements.lock.txt",
        ".env.example",
        ".gitignore",
        ".gitattributes",
        "启动PaperTrail.cmd",
        "启动PaperTrail桌面版.cmd",
        "启动PaperTrail桌面版.vbs",
    }
    files = [
        path for path in root.iterdir() if path.is_file() and path.name in filenames
    ]
    for directory in directories:
        files.extend(
            path
            for path in (root / directory).rglob("*")
            if path.is_file()
            and "__pycache__" not in path.parts
            and (path.suffix in suffixes or path.name == "LICENSE")
        )
    secrets = []
    if (root / ".env").is_file():
        for line in (root / ".env").read_text(encoding="utf-8-sig").splitlines():
            name, separator, value = line.partition("=")
            if separator and name.strip() in {"DEEPSEEK_API_KEY", "EMBEDDING_API_KEY"}:
                value = value.strip().strip("\"'")
                if len(value) > 12:
                    secrets.append(value.encode())
    target = root / "outputs" / "PaperTrail-v0.3.0-source.zip"
    target.parent.mkdir(exist_ok=True)
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(set(files)):
            content = path.read_bytes()
            if any(secret in content for secret in secrets):
                raise RuntimeError("源码含实际 API 密钥，已拒绝导出。")
            archive.writestr(str(path.relative_to(root)).replace("\\", "/"), content)
    with ZipFile(target) as archive:
        if archive.testzip() is not None or ".env" in archive.namelist():
            raise RuntimeError("源码包校验失败。")
    print(f"Exported {len(set(files))} source files: {target.name}")


if __name__ == "__main__":
    main()
