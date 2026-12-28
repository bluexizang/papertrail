"""隔离临时项目，比较同题异答、修订作答和跨轮失效，按实际输出报告。"""

from __future__ import annotations

import json
import re
import site
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")


def run(root: Path) -> dict[str, object]:
    """在新目录用合成训练日志通过实际命令开题并验证不同路径。"""
    from papertrail.project_commands import project_command
    from papertrail.projects import ProjectStore

    store = ProjectStore(root / "projects.sqlite3")
    project = store.create("模拟答辩", thread_id="a")["id"]
    store.bind("b", project)

    def command(raw: str, thread: str = "a") -> str:
        return project_command(store, thread, raw.removeprefix("/project "))

    def reply(question: str, answer: str, thread: str = "a") -> str:
        prefix = question.splitlines()[-1].removesuffix("完整作答")
        return command(prefix + answer, thread)

    log = root / "fake.csv"
    log.write_text(
        "method,dataset,dataset_version,split,epochs,seed,metric,value\n"
        "Base,Toy,v1,val,50,7,F1,80\n"
        "New,Toy,v1,val,100,7,F1,82\n",
        encoding="utf8",
    )
    topic = store.add(project, "question", "验证集 F1 变化可以归因于新方法吗？", "a")[
        "id"
    ]
    keys = [topic]
    for i in (2, 3):
        preview = command(f'record-run "{log}" {i}')
        result = command(preview.splitlines()[-1])
        keys.append(re.findall(r"show-run ([a-f0-9]{12})", result)[0])
    log.rename(root / "offline.csv")
    prompt = "defense " + " ".join(keys)
    first = command(prompt)
    second = command(prompt, "b")
    weak = "[2]=80，[3]=82，证明新方法导致提升。"
    strong = (
        "[2]=80，[3]=82。因为训练轮数不同，不能归因于模型。"
        "固定训练轮数，同划分多种子配对重跑。"
    )
    bad = reply(first, weak)
    good = reply(second, strong, "b")
    revised = reply(bad, strong + "若差异消失则撤回判断。")

    def question(result: str) -> str:
        return next(line for line in result.splitlines() if line.startswith("追问："))

    checks = {
        "同一初问": first.splitlines()[:-1] == second.splitlines()[:-1],
        "因果越界": "因果越界" in bad and "因果越界" not in good,
        "条件与编号": "训练轮数 [2] 50 / [3] 100" in bad,
        "补实验": "固定相同训练轮数" in bad,
        "差异追问": question(bad) != question(good) and "撤回条件" in question(good),
        "补答复评": "本次未再触发：因果越界" in revised and "清单已覆盖" in revised,
    }
    for label, source, answer in (
        ("错引", good, "[2]=82，[3]=80。仅为观察。"),
        ("缺引", revised, "不能据此归因。"),
    ):
        reply_text = reply(source, answer, "b" if label == "错引" else "a")
        checks[label] = ("数值不符" if label == "错引" else "引用缺口") in reply_text
    store.revise(project, topic, 1, "已换题", "a")
    try:
        command("defense")
    except ValueError as exc:
        checks["旧题失效"] = "重新开题" in str(exc)
    else:
        checks["旧题失效"] = False
    if not all(checks.values()):
        raise AssertionError([name for name, value in checks.items() if not value])
    return {
        "合成检查": checks,
        "越界回答": question(bad),
        "谨慎回答": question(good),
        "完整补答": question(revised),
    }


if __name__ == "__main__":
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit(f"请使用 {PYTHON}")
    sys.path[:0] = [str(ROOT), str(ROOT / ".runtime" / "site-packages")]
    site.addsitedir(str(ROOT / ".runtime" / "site-packages"))
    with TemporaryDirectory() as temp:
        print(json.dumps(run(Path(temp)), ensure_ascii=False, indent=2))
