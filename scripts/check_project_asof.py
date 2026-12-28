"""用临时库和本机记录器检查跨北京时间午夜的材料、请求与工具隔离。"""

from __future__ import annotations

import hashlib
import json
import re
import site
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".runtime"
sys.path.insert(0, str(ROOT))
site.addsitedir(str(RUNTIME / "site-packages"))

from langchain_core.messages import BaseMessage, messages_to_dict  # noqa: E402
from langchain_core.tools import BaseTool, StructuredTool  # noqa: E402

from papertrail import project_asof as replay  # noqa: E402
from papertrail.project_commands import project_command  # noqa: E402
from papertrail.projects import ProjectStore  # noqa: E402

DAY = "2026-11-30"
OLD = "2026-11-30 15:59:59"
NEW = "2026-11-30 16:00:00"
Row = dict[str, Any]


def _source(paper: str, text: str) -> Row:
    """构造带 SHA-256 的单篇冻结片段，仅正文可以进入历史工具。"""
    return {
        "scope_id": "check",
        "turn_id": paper,
        "tool_call_id": "manual-excerpt",
        "index": 1,
        "evidence": [
            {
                "paper_id": paper,
                "chunk_id": paper + "-1",
                "text": text,
                "page": 1,
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
        ],
        "payload": {"text": "PT_PRIVATE_PAYLOAD"},
    }


def _confirm(store: ProjectStore, command: str) -> str:
    """从真实预览取得保存命令。"""
    preview = project_command(store, "t", command)
    return project_command(
        store, "t", preview.splitlines()[-1].removeprefix("/project ")
    )


def _seed(root: Path) -> tuple[ProjectStore, dict[str, str]]:
    """首次写入后只把临时库时间移到北京时间月末最后一秒。"""
    store = ProjectStore(root / "projects.sqlite3")
    project = store.create("PT_PRIVATE_NAME", thread_id="t")["id"]
    foreign = store.create("其他", thread_id="u")["id"]
    keys = {
        "project": project,
        "other": store.add(foreign, "constraint", "PT_FOREIGN", "u")["id"],
    }
    keys["paper"] = store.save_snapshot(
        project,
        "t",
        "finding",
        "登记发现",
        _source("alpha", "PT_OLD_SOURCE held out test"),
    )["id"]
    _confirm(store, f"review {keys['paper']} 1 支持 PT_PRIVATE_REASON")
    keys["rule"] = store.add(project, "constraint", "PT_OLD_RULE 禁用验证集调参", "t")[
        "id"
    ]
    keys["decision"] = store.add(
        project, "decision", "PT_OLD_DECISION 采用甲方案", "t"
    )["id"]
    keys["next"] = store.add(project, "failure", "PT_DOWNSTREAM 乙方案搁置", "t")["id"]
    log = root / "runs.csv"
    log.write_text(
        "method,dataset,dataset_version,split,seed,epochs,metric,value,internal\n"
        "PT_RUN,demo,r1,test,3,12,F1,0.42,PT_PRIVATE_CSV\n",
        encoding="utf8",
    )
    result = _confirm(store, f'record-run "{log}" 2')
    keys["run"] = re.findall(r"show-run (\w+)", result)[0]
    project_command(
        store, "t", f"link {keys['decision']} 1 支持 {keys['paper']} 1 PT_PRIVATE_EDGE"
    )
    project_command(
        store,
        "t",
        f"link {keys['decision']} 2 限定 {keys['run']} 1 PT_PRIVATE_RUN_EDGE",
    )
    project_command(
        store, "t", f"link {keys['next']} 1 支持 {keys['decision']} 3 PT_PRIVATE_DOWN"
    )
    with store._transaction(write=True) as db:
        db.execute("UPDATE item_revisions SET created_at=?", (OLD,))
        db.execute("UPDATE finding_reviews SET created_at=?", (OLD,))
    return store, keys


def _future(store: ProjectStore, keys: dict[str, str]) -> None:
    """下一秒追加反证、决策关系和约束更正，并更换磁盘日志。"""
    project = keys["project"]
    keys["future"] = store.save_snapshot(
        project,
        "t",
        "finding",
        "PT_FUTURE_ANSWER",
        _source("beta", "PT_FUTURE_PAPER 乙方案效果更好"),
    )["id"]
    project_command(
        store, "t", f"link {keys['decision']} 3 反驳 {keys['future']} 1 PT_FUTURE_EDGE"
    )
    store.revise(project, keys["rule"], 1, "PT_FUTURE_CONSTRAINT", "t")
    with store._transaction(write=True) as db:
        db.execute(
            "UPDATE item_revisions SET created_at=? WHERE created_at<>?", (NEW, OLD)
        )
    (store.path.parent / "runs.csv").write_text("PT_FUTURE_LOG", encoding="utf8")


def _record(
    store: ProjectStore,
    args: list[str],
    probe: list[str],
    allowed: list[str] | None = None,
) -> Row:
    """旁路记录真实本机请求和工具返回，探测调用与正常请求分开计数。"""
    trace: Row = {"requests": [], "reads": [], "probes": []}
    original = replay._LocalAnalyst.invoke
    read = StructuredTool.invoke

    def capture(tool: StructuredTool, payload: dict[str, str]) -> str:
        answer = read(tool, payload)
        trace["reads"].append([payload, answer])
        return answer

    def observe(
        analyst: replay._LocalAnalyst, messages: list[BaseMessage], tool: BaseTool
    ) -> list[str]:
        trace["requests"].append(messages_to_dict(messages))
        with patch.object(StructuredTool, "invoke", capture):
            output = original(analyst, messages, tool)
        trace["probes"] = [tool.invoke({"item_id": key}) for key in probe]
        return output

    with patch.object(replay._LocalAnalyst, "invoke", observe):
        trace["output"] = replay.asof_command(store, "t", args, allowed)
    return trace


def diagnose(root: Path) -> Row:
    """比较追加未来信息前后的请求、回执、越界探针和差异段，保留合成证据。"""
    store, keys = _seed(root)
    args = ["asof", DAY]
    before = _record(store, args, [])
    _future(store, keys)
    store = ProjectStore(store.path)
    probe = [keys["future"], keys["other"], "../runs.csv"]
    with (
        patch("pathlib.Path.open", side_effect=AssertionError("禁止回读当前文件")),
        patch("sqlite3.connect", wraps=sqlite3.connect) as connect,
    ):
        after = _record(store, args, probe)
        diff = _record(store, [*args, "--diff"], probe)
        narrow = _record(
            store, args, [keys["paper"], keys["decision"], keys["next"]], ["beta"]
        )
        next_day = _record(store, ["asof", "2026-12-01T00:00:00"], [])
    historical, _, later = diff["output"].partition("\n\n后续差异")
    raw = json.dumps(after, ensure_ascii=False)
    normal = after["reads"]
    current = next_day["output"]
    checks = {
        "实际请求": len(after["requests"]) == 1 and len(normal) == 5,
        "冻结原文": "PT_OLD_SOURCE" in raw and "当时人工复核 · 支持" in historical,
        "冻结实验": "PT_RUN" in historical and "F1 0.42" in historical,
        "历史约束": "PT_OLD_RULE" in historical,
        "有效依据": "有登记支持，受条件限定" in historical
        and "PT_DOWNSTREAM" in historical,
        "午夜边界": "2026-11-30 23:59:59" in historical
        and "PT_FUTURE_PAPER" in current,
        "未见未来内容": not any(
            x in raw for x in ("PT_PRIVATE", "PT_FUTURE", "PT_FOREIGN", keys["future"])
        ),
        "请求不变": before["requests"] == after["requests"] == diff["requests"],
        "工具不变": before["reads"] == normal == diff["reads"],
        "历史输出不变": before["output"] == after["output"] == historical,
        "越界探针拒绝": all(len(row["probes"]) == 3 for row in (after, diff, narrow))
        and all(
            v == "该编号不在本次历史目录中。"
            for row in (after, diff, narrow)
            for v in row["probes"]
        ),
        "仅项目库": bool(connect.call_count)
        and all(
            Path(c.args[0]).resolve() == store.path.resolve()
            for c in connect.call_args_list
        ),
        "差异定位反证": f"{keys['future']} v1 反驳 {keys['decision']}" in later,
        "下一秒判断变化": "支持与反驳并存" in current
        and "PT_DOWNSTREAM" not in current,
        "范围收窄传播": not any(
            s in json.dumps(narrow)
            for s in (
                "PT_OLD_SOURCE",
                "PT_OLD_DECISION",
                "PT_DOWNSTREAM",
                keys["paper"],
            )
        )
        and "PT_RUN" in narrow["output"],
    }
    return {
        "checks": checks,
        "before": before,
        "after": after,
        "diff": diff,
        "restricted": narrow,
        "next": next_day,
    }


def main() -> int:
    """独立运行并保存仅含合成样例的逐次回执。"""
    paths = [Path(__file__).resolve(), Path(replay.__file__).resolve()]

    def digests() -> dict[str, str]:
        return {
            p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in paths
        }

    initial = digests()
    with (
        tempfile.TemporaryDirectory() as directory,
        patch(
            "socket.socket.connect", side_effect=AssertionError("禁止联网")
        ) as network,
    ):
        result = diagnose(Path(directory))
    network.assert_not_called()
    if initial != digests():
        raise RuntimeError("回放或诊断代码在执行期间变化，请重跑。")
    result["source"] = initial
    print(initial)
    checks = result["checks"]
    RUNTIME.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=RUNTIME,
        mode="w",
        encoding="utf8",
        prefix="project_asof_",
        suffix=".json",
        delete=False,
    ) as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    print(
        f"核对 {sum(checks.values())}/{len(checks)}",
        [k for k, ok in checks.items() if not ok],
    )
    print(Path(file.name).relative_to(ROOT))
    return int(not all(checks.values()))


if __name__ == "__main__":
    raise SystemExit(main())
