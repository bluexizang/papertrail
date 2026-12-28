"""在临时目录构造 OA 与 AA 反向变化的合成分类例子。"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from papertrail.experiment_confusion import confusion_report  # noqa: E402


def fixture() -> tuple[dict[str, Any], dict[str, Any]]:
    """三个类别，十一个有效像素，一个共同忽略位。"""
    common = dict(
        dataset="合成地物",
        dataset_version="r1",
        split="test-01",
        seed=7,
        labels=["林", "水", "农"],
    )
    truth = [
        ["林", "林", "林", "水"],
        ["林", "林", "水", "水"],
        ["水", "水", "农", None],
    ]
    a = dict(
        **common,
        truth=truth,
        matrix=[[5, 0, 0], [1, 4, 0], [1, 0, 0]],
        prediction=[
            ["林", "林", "林", "水"],
            ["林", "林", "水", "林"],
            ["水", "水", "林", None],
        ],
    )
    b = dict(
        **common,
        truth=[row.copy() for row in truth],
        matrix=[[2, 2, 1], [0, 5, 0], [0, 0, 1]],
        prediction=[
            ["水", "水", "林", "水"],
            ["农", "林", "水", "水"],
            ["水", "水", "农", None],
        ],
    )
    return a, b


def main() -> None:
    """只读写临时合成数据，执行正常比较和不同划分反例。"""
    a, b = fixture()
    with tempfile.TemporaryDirectory() as directory:
        left, right, control = [
            Path(directory) / name
            for name in ("基线.json", "候选.json", "不同划分.json")
        ]
        for path, obj in ((left, a), (right, b), (control, {**b, "split": "val"})):
            path.write_bytes(json.dumps(obj, ensure_ascii=False).encode("utf-8"))
        print(confusion_report(f'"{left}" "{right}"'))
        print(confusion_report(f'"{left}" "{control}"'))


if __name__ == "__main__":
    main()
