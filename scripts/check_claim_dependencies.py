"""用固定种子的多条研究路线，独立检查撤销后的影响范围。"""

from __future__ import annotations

import json
import random
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from papertrail.project_commands import project_command  # noqa: E402
from papertrail.projects import ProjectStore  # noqa: E402


def evaluate(path: Path, seed: int) -> dict[str, int]:
    """只使用空的临时库，对照 Python 集合推导与实际终端指令。

    Parameters
    ----------
    path : Path
        尚未创建的数据库文件。
    seed : int
        生成依赖关系的固定种子。

    Returns
    -------
    dict
        期望受影响、实际漏标、误标与重复条目数量。
    """
    if path.exists():
        raise ValueError("测试只允许新建临时数据库。")
    rng = random.Random(seed)
    store = ProjectStore(path)
    project = store.create("合成研究路线", thread_id="a")["id"]
    store.bind("b", project)
    ids = []
    versions = []
    roots: list[set[int]] = []
    depth = []
    edges = 0
    for i in range(28):
        kind = "experiment" if i < 6 else "decision"
        key = store.add(project, kind, f"合成记录 {i}", "a")["id"]
        parents = [] if i < 6 else rng.sample(range(i), rng.randint(1, 3))
        # 拓扑顺序下逐条合并原始实验编号，与产品的递归查询相互独立。
        roots.append(set().union(*(roots[j] for j in parents)) if parents else {i})
        depth.append(1 + max((depth[j] for j in parents), default=-1))
        for v, j in enumerate(parents, 1):
            relation = rng.choice(["支持", "反驳", "限定"])
            project_command(
                store, "a", f"link {key} {v} {relation} {ids[j]} {versions[j]} 依据{j}"
            )
        edges += len(parents)
        ids.append(key)
        versions.append(1 + len(parents))
    if project_command(store, "b", "pending") != "暂无待复核判断。":
        raise AssertionError("原始关系尚未发生变化却已标记。")

    def pending(text: str) -> list[str]:
        """只解析实际终端返回的编号。"""
        return re.findall(r"^\[待复核\] ([0-9a-f]{12}) v\d+", text, flags=re.MULTILINE)

    missing = extra = duplicate = hits = unaffected = 0
    changed = set()
    for i in (1, 4):
        action = "retire" if i == 1 else "revise"
        project_command(store, "a", f"{action} {ids[i]} 1 数据订正")
        changed.add(i)
        store = ProjectStore(path)
        for request, selected in (("pending", changed), (f"impact {ids[i]}", {i})):
            expected = {ids[j] for j in range(6, len(ids)) if roots[j] & selected}
            actual = pending(project_command(store, "b", request))
            missing += len(expected - set(actual))
            extra += len(set(actual) - expected)
            duplicate += len(actual) - len(set(actual))
            hits += len(expected)
            unaffected += len(ids) - 6 - len(expected)
    return {
        "种子": seed,
        "关联数": edges,
        "最长依赖层数": max(depth),
        "应标记": hits,
        "应排除": unaffected,
        "漏标": missing,
        "误标": extra,
        "重复": duplicate,
    }


def main() -> int:
    """写出全部计数，任何差异均以失败退出。"""
    with tempfile.TemporaryDirectory() as temp:
        rows = [
            evaluate(Path(temp) / f"{seed}.sqlite3", seed)
            for seed in (3, 11, 17, 29, 41, 53)
        ]
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return int(any(r[k] for r in rows for k in ("漏标", "误标", "重复")))


if __name__ == "__main__":
    raise SystemExit(main())
