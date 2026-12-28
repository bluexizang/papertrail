"""在临时目录生成论文、配置及训练源文件，逐个核对静态路径。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
PAPER = "消融实验移除 adapter。\n$loss = main + alpha * aux$\n"
LOSS = "    loss = main + alpha * aux\n    return loss\n"
ENTRY = "def train(cfg):\n"
BRANCH = "    if cfg['use_adapter']:\n        adapter()\n"
CASES = {
    "forced": (
        ENTRY + "    adapter()\n" + LOSS.replace(" + ", " - "),
        "移除声明冲突",
        "公式符号冲突",
    ),
    "guard": (ENTRY + BRANCH + LOSS, "关闭分支已排除", "公式同形同号"),
    "helper": (
        "def step():\n    adapter()\n\n" + ENTRY + "    step()\n" + LOSS,
        "移除声明冲突",
        "公式同形同号",
    ),
    "dead": (
        ENTRY + LOSS + "    adapter()\n    loss = main - alpha * aux\n",
        "移除声明未知",
        "公式同形同号",
    ),
    "dynamic": (
        ENTRY + "    if runtime_flag():\n        adapter()\n" + LOSS,
        "移除声明未知",
        "公式未知",
    ),
    "alias": (
        ENTRY + "    f = globals()['adapter']\n    f()\n" + LOSS,
        "移除声明未知",
        "公式未知",
    ),
    "overwritten": (
        ENTRY + "    loss = main - alpha * aux\n" + BRANCH + LOSS,
        "关闭分支已排除",
        "公式同形同号",
    ),
    "other_terms": (
        ENTRY + BRANCH + LOSS.replace("main +", "other -"),
        "关闭分支已排除",
        "公式未知",
    ),
    "negative_guard": (
        ENTRY + BRANCH.replace("if cfg", "if not cfg") + LOSS,
        "移除声明冲突",
        "公式同形同号",
    ),
    "untrusted": (
        "raise RuntimeError('NEVER_RUN')\n" + ENTRY + "    adapter()\n" + LOSS,
        "移除声明未知",
        "公式未知",
    ),
}


def main() -> None:
    """逐项保留合成输入与输出，未命中预期时返回失败。"""
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit(f"请使用 {PYTHON}")
    sys.path.insert(0, str(ROOT))
    from papertrail.experiment_code_review import code_review

    records = {}
    with TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "paper.md").write_text(PAPER, encoding="utf8")
        (root / "config.json").write_text('{"use_adapter":false}', encoding="utf8")
        for key, (source, component, formula) in CASES.items():
            (root / "train.py").write_text(source, encoding="utf8")
            report = code_review(
                [folder, "paper.md", "train.py", "config.json", "train"]
            )
            records[key] = {
                "source": source,
                "expected": [component, formula],
                "report": report,
                "passed": component in report and formula in report,
            }
    print(json.dumps(records, ensure_ascii=False, indent=2))
    if not all(item["passed"] for item in records.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
