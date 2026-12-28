"""同文、同条目、同自评的两位模拟读者，经真实导入和命令路由对照个人路线。"""

from __future__ import annotations

import json
import re
import site
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")


def run(root: Path) -> dict[str, object]:
    """只导入本次生成的合成短文，预设答题序列独立于实现中的答案表。"""
    from papertrail.config import Settings
    from papertrail.library import PaperLibrary
    from papertrail.project_commands import project_command
    from papertrail.project_lookup import lookup
    from papertrail.projects import ProjectStore

    settings = Settings(data_dir=root / "data")
    source = root / "paper.txt"
    source.write_text(
        "We report F1, precision and recall for the positive class.", encoding="utf8"
    )
    with closing(PaperLibrary(settings)) as library:
        paper = library.ingest(source, keyword_only=True)["paper_id"]
    store = ProjectStore(settings.data_dir / "projects.sqlite3")
    project = store.create("同一论文", thread_id="a")["id"]
    store.bind("b", project)
    item = store.add(project, "question", "如何理解 F1？", "a")["id"]
    for reader in ("a", "b"):
        project_command(store, reader, f"learn mark {item} 1 已掌握")

    def answer(reader: str, output: str, value: str) -> str:
        token = re.findall(r"tutor-answer ([0-9a-f]+) 数值", output)[0]
        return lookup(store, reader, f"tutor-answer {token} {value}", [paper])

    def steps(output: str) -> int:
        return int(re.findall(r"剩余 (\d+) 步", output)[0])

    opening = f"tutor {item} {paper} 1"
    a, b = (lookup(store, reader, opening, [paper]) for reader in ("a", "b"))

    def visible(text: str) -> list[str]:
        return [line for line in text.splitlines() if not line.startswith("/project ")]

    checks = {"同文同题同自评": visible(a) == visible(b) and "自评 已掌握" in a}
    routes = {"读者甲": [steps(a)], "读者乙": [steps(b)]}
    for value in ("3/4", "60%", "2/3"):
        a = answer("a", a, value)
        routes["读者甲"].append(steps(a))
    first = answer("b", b, "3/5")
    second = answer("b", first, "7/11")
    checks["错用分母"] = "同题的查全率" in first
    checks["自评矛盾"] = "自评与实答不一致" in first
    checks["独立进度"] = "剩余 0 步" in lookup(store, "a", "tutor", [paper])
    checks["插入基础题"] = "反复困难" in second and "预测阳性数 → 查准率" in second
    routes["读者乙"].extend([steps(first), steps(second)])
    b = second
    for value in ("8", "4/5", "0.6", "0.667"):
        b = answer("b", b, value)
        routes["读者乙"].append(steps(b))
    checks["重测缩短"] = routes == {
        "读者甲": [3, 2, 1, 0],
        "读者乙": [3, 3, 4, 3, 2, 1, 0],
    }
    checks["自评保留"] = "自评已掌握 1/1" in project_command(store, "b", "learn")
    retest = lookup(store, "b", "tutor-retest 2", [paper])
    checks["依赖重测"] = "剩余 2 步 · 查全率 → F1" in retest and "TP=7" in retest
    try:
        lookup(store, "b", "tutor", [])
    except ValueError as exc:
        checks["收回授权"] = "范围" in str(exc)
    else:
        checks["收回授权"] = False
    if not all(checks.values()):
        raise AssertionError([k for k, v in checks.items() if not v])
    return {"同文实答检查": checks, "剩余步骤": routes}


if __name__ == "__main__":
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit(f"请使用 {PYTHON}")
    sys.path[:0] = [str(ROOT), str(ROOT / ".runtime" / "site-packages")]
    site.addsitedir(str(ROOT / ".runtime" / "site-packages"))
    with TemporaryDirectory() as temp:
        print(json.dumps(run(Path(temp)), ensure_ascii=False, indent=2))
