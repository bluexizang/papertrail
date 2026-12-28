"""两条路线从同一历史观点出发，各收录论文、登记实验并合回主线。"""

from __future__ import annotations

import json
import re
import site
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")


def run(root: Path) -> dict[str, object]:
    """用独立合成索引和两个 CSV 核验真实终端命令的预览、冲突和恢复。"""
    from papertrail.project_branches import merge
    from papertrail.project_commands import project_command
    from papertrail.project_lookup import lookup
    from papertrail.projects import ProjectStore

    store = ProjectStore(root / "projects.sqlite3")
    main = store.create("主线", thread_id="m")["id"]
    decision = store.add(main, "decision", "待确定方案", "m")["id"]
    store.revise(main, decision, 1, "父项目更新观点", "m")
    store.add(main, "constraint", "派生之后才有的条件", "m")
    with closing(sqlite3.connect(root / "library.sqlite3")) as db, db:
        db.executescript("""
          CREATE TABLE papers(paper_id TEXT PRIMARY KEY,title TEXT);
          CREATE TABLE passages(chunk_id TEXT PRIMARY KEY,paper_id TEXT,
            page INTEGER,text TEXT);
          INSERT INTO papers VALUES('paper-a','甲'),('paper-b','乙');
          INSERT INTO passages VALUES('pass-a','paper-a',1,'文本甲 尚未外发'),
                                     ('pass-b','paper-b',2,'文本乙 尚未外发');
        """)

    def cmd(thread: str, command: str) -> str:
        return project_command(store, thread, command.removeprefix("/project "))

    routes = {}
    checks = {}
    before = store.timeline(main)
    for thread, other in (("a", "b"), ("b", "a")):
        cmd(thread, f"fork {main} 1 路线{thread}")
        branch = store.current(thread)["id"]
        children = store.items(branch)
        checks["旧时点" + thread] = (
            len(children) == 1 and children[0]["text"] == "待确定方案"
        )
        child = children[0]["id"]
        paper = f"paper-{thread}"
        preview = lookup(store, thread, f"find {paper} 结果 文本", [paper])
        accepted = lookup(
            store, thread, preview.splitlines()[-1].removeprefix("/project "), [paper]
        )
        source = re.findall(r"摘录 ([0-9a-f]{12})", accepted)[0]
        path = root / f"private {thread}.csv"
        path.write_text(
            "method,dataset,dataset_version,split,epochs,seed,metric,value\n"
            f"{thread},Toy,v1,val,50,7,F1,{80 if thread == 'a' else 82}\n",
            encoding="utf8",
        )
        record = cmd(thread, f'record-run "{path}" 2')
        receipt = cmd(thread, record.splitlines()[-1])
        experiment = re.findall(r"show-run ([0-9a-f]{12})", receipt)[0]
        path.rename(root / f"offline-{thread}.csv")
        condition = store.add(branch, "constraint", f"只限域{thread}", thread)["id"]
        for version, (rel, key, why) in enumerate(
            (
                ("支持", source, "相关论文"),
                ("支持", experiment, "实测行"),
                ("限定", condition, "域边界"),
            ),
            1,
        ):
            cmd(thread, f"link {child} {version} {rel} {key} 1 {why}")
        listing = cmd(thread, "materials")
        checks["独立材料" + thread] = (
            all(v in listing for v in (paper, "实测行", "域边界", experiment))
            and f"paper-{other}" not in listing
        )
        routes[thread] = (branch, child)
    checks["父项目不变"] = before == store.timeline(main)
    (root / "library.sqlite3").rename(root / "offline-library.sqlite3")
    for version, (thread, (branch, child)) in enumerate(routes.items(), 2):
        plan = cmd("m", f"merge {branch}")
        checks["冲突预览" + thread] = all(
            value in plan
            for value in ("冲突", "域边界", "登记实验", f"paper-{thread}", "整批暂停")
        ) and all(value not in plan for value in ("尚未外发", "private "))
        old = merge(store, "m", branch)["token"]
        cmd(thread, f"resolve {child} 4 {version} 合成观点{thread}")
        try:
            merge(store, "m", branch, old)
        except ValueError:
            checks["旧码拒绝" + thread] = True
        else:
            checks["旧码拒绝" + thread] = False
        preview = cmd("m", f"merge {branch}")
        response = cmd("m", "merge " + preview.rsplit("/project merge ", 1)[1])
        checks["合并回执" + thread] = response.count("→ 父项目") == 4
        store = ProjectStore(store.path)
        checks["无重复" + thread] = "暂无待合并" in cmd("m", f"merge {branch}")
    materials = cmd("m", "materials")
    checks["合并集合"] = (
        "paper-a、paper-b" in materials and materials.count("登记实验 v1") == 2
    )
    basis = cmd("m", f"basis {decision}")
    checks["关联待审"] = basis.count("跨分支待确认") == 6 and decision in cmd(
        "m", "pending"
    )
    runs = [r["id"] for r in store.items(main) if r["kind"] == "experiment"]
    checks["重开快照"] = len(runs) == 2 and all(
        "登记字段 SHA256" in cmd("m", f"show-run {key}") for key in runs
    )
    checks["父项目历史"] = [r["text"] for r in store.history(main, decision)] == [
        "待确定方案",
        "父项目更新观点",
        "合成观点a",
        "合成观点b",
    ]
    if not all(checks.values()):
        raise AssertionError([key for key, value in checks.items() if not value])
    return {
        "检查": checks,
        "独立分支": len(routes),
        "合回实验": len(runs),
        "待审关系": basis.count("跨分支待确认"),
    }


if __name__ == "__main__":
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit(f"请使用 {PYTHON}")
    sys.path[:0] = [str(ROOT), str(ROOT / ".runtime" / "site-packages")]
    site.addsitedir(str(ROOT / ".runtime" / "site-packages"))
    with TemporaryDirectory() as temp:
        print(json.dumps(run(Path(temp)), ensure_ascii=False, indent=2))
