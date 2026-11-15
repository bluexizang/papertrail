"""下载公开论文作为可选真实演示资料，不调用模型。"""

from __future__ import annotations

import argparse
import site
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
CORPUS = [
    ("RAG_2005.11401", "2005.11401"),
    ("DPR_2004.04906v3", "2004.04906v3"),
    ("REALM_2002.08909v1", "2002.08909v1"),
    ("FiD_2007.01282v2", "2007.01282v2"),
    ("Transformer_1706.03762v7", "1706.03762v7"),
]


def main() -> None:
    """下载 arXiv 公开的 RAG 论文并验证文件标识。"""
    if Path(sys.executable).resolve() != EXPECTED.resolve():
        raise RuntimeError(f"请使用指定解释器：{EXPECTED}")
    sys.stdout.reconfigure(encoding="utf-8")
    packages = ROOT / ".runtime" / "site-packages"
    site.addsitedir(str(packages))
    sys.path.insert(0, str(packages))
    import httpx

    parser = argparse.ArgumentParser(description="下载公开论文，不执行模型调用")
    parser.add_argument("--all", action="store_true", help="下载五篇演示论文")
    arguments = parser.parse_args()
    sources = CORPUS if arguments.all else CORPUS[:1]
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        for filename, arxiv_id in sources:
            destination = ROOT / "data" / "demo" / f"{filename}.pdf"
            if not destination.exists():
                response = client.get(f"https://arxiv.org/pdf/{arxiv_id}")
                response.raise_for_status()
                if not response.content.startswith(b"%PDF"):
                    raise ValueError("下载内容不是 PDF。")
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(response.content)
            print(destination)


if __name__ == "__main__":
    main()
