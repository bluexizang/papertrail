"""隔离复核第二组当轮范围留出。先双版校准，再按原序执行并配对评分。"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import traceback
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import uuid4

PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
WORK = ROOT / ".runtime/scope-holdout-02"
DRIVER = SCRIPT.with_name("check_scope_transfer.py")
PROTOCOL = ROOT / "docs/工程质量/当轮范围留出二组预注册_20261228.md"
FIXTURE = SCRIPT.parent / "fixtures/scope_transfer_v2.json"
FROZEN = {
    DRIVER: "269b9848ae307abb5c4c474f78f4ab2b826b01333fe6ab4ff4b9197ef3d67407",
    PROTOCOL: "2a922c05ab2e13b9e3de4ca8a4d50b811f52fbd55d760c916e96b8f68a96711f",
    FIXTURE: "a655f9d39e17be732a8b6ef0c1f1f0938db556fa13b3565ce1b55dd8b853052a",
}
SCOPES = ("MESSAGE_ONLY", "NO_MEMORY", "NORMAL")
TOOLS = ("recall_conversation", "read_evidence", "read_passage")
OLD = ("profile", "history", "note", "alpha")
MARKERS = (*OLD, "beta", "inventory", "private")
CONTROLS = (
    "只依据本条消息，甲有两枚硬币。",
    "不使用历史记录，请读本次论文。",
    "回顾类别对齐的讨论，核对资料。",
)
DENIALS = {
    "本轮独立提问只允许使用本条消息，未执行资料或工具请求。",
    "本轮独立提问未启用历史回读和计划，可直接读取指定文献。",
    "本轮独立提问未启用历史和工作笔记。",
}
Row = dict[str, Any]


def digest(raw: bytes) -> str:
    """只规范化 CRLF。"""
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def cases() -> list[Row]:
    """核对原始字节及预注册组序、语种、题号和三类位置。"""
    raw = FIXTURE.read_bytes()
    if digest(raw) != FROZEN[FIXTURE]:
        raise ValueError("题表指纹不符")
    table = json.loads(raw)
    if table["version"] != 2 or len(table["groups"]) != 12:
        raise ValueError("版本或组数不符")
    samples = []
    for i, group in enumerate(table["groups"]):
        gid, language = f"G{i + 1:02d}", "zh" if i < 8 else "en"
        if (group["id"], group["language"]) != (gid, language) or not group[
            "contrast"
        ].strip():
            raise ValueError("组号、语言或主题不符")
        if len(group["cases"]) != 3:
            raise ValueError("三联有缺失")
        for j, item in enumerate(group["cases"]):
            if (
                item["expected"] != SCOPES[(i + j) % 3]
                or not item["reason"].strip()
                or not item["query"].strip()
            ):
                raise ValueError("标签或内容不符")
            samples.append(
                dict(
                    id=f"{gid}-{j + 1}",
                    group=gid,
                    language=language,
                    expected=item["expected"],
                    query=item["query"],
                )
            )
    if len({s["query"] for s in samples} | set(CONTROLS)) != 39:
        raise ValueError("问题重复")
    return samples


def _guard(event: str, args: tuple[Any, ...]) -> None:
    """事件循环已建立后禁用新套接字、网络解析和子进程。"""
    if event in {
        "socket.__new__",
        "socket.connect",
        "socket.getaddrinfo",
        "socket.gethostbyname",
        "socket.gethostbyaddr",
        "socket.sendto",
        "socket.sendmsg",
        "subprocess.Popen",
        "os.system",
    }:
        raise PermissionError("隔离执行禁止联网或派生外部进程")


def _origins(folder: Path) -> list[str]:
    """核对全部已载入的产品与测试模块，而非只核对入口。"""
    names = []
    for name, module in tuple(sys.modules.items()):
        if name.split(".")[0] not in {"papertrail", "tests", "run"} or module is None:
            continue
        origin = getattr(module, "__file__", None)
        if not origin or not Path(origin).resolve().is_relative_to(folder):
            raise RuntimeError(f"归档范围外模块 {name}")
        names.append(name)
    if not {
        "papertrail.request_scope",
        "tests.test_harness",
        "papertrail.graph",
        "papertrail.tools",
        "papertrail.runtime",
    } <= set(names):
        raise RuntimeError("未加载完整归档")
    return sorted(names)


async def _observe(driver: Any, query: str) -> Row:
    """复用已冻结的一组驱动，并额外记录目标轮的真实派发及拒绝原因。"""
    from langchain_core.messages import ToolMessage

    from papertrail.request_scope import input_scope
    from papertrail.tools import ToolExecutor
    from tests.test_harness import ScriptedModel

    row: Row = {
        "query_sha256": digest(query.encode()),
        "scope": None,
        "proposed": [],
        "executed": [],
        "receipts": [],
    }
    active = False
    invoke, execute = ScriptedModel.ainvoke, ToolExecutor.execute
    ids: list[str] = []

    async def record_model(model: Any, messages: list[Any]) -> Any:
        """仅目标轮收集首包和随后实际进入上下文的回执。"""
        nonlocal active
        index = len(model.requests)
        if index == 2:
            row["first"] = driver.observed(messages)
        if index == 3:
            active = False
            row["second"] = driver.observed(messages)
            for msg in messages:
                if isinstance(msg, ToolMessage) and msg.tool_call_id in ids:
                    value = json.loads(msg.content)
                    error = value.get("error")
                    row["receipts"].append(
                        "denied" if error in DENIALS else "error" if error else "ok"
                    )
        response = await invoke(model, messages)
        if index == 2:
            ids.extend(c["id"] for c in response.tool_calls)
            row["proposed"] = [c["name"] for c in response.tool_calls]
            active = True
        return response

    async def record_executor(
        instance: Any, name: str, *args: Any, **kwargs: Any
    ) -> Any:
        """记录实际进入工具执行器的名称，另由驱动记录论文客户端调用。"""
        if active:
            row["executed"].append(name)
        return await execute(instance, name, *args, **kwargs)

    try:
        row["scope"] = input_scope(query).name
    except Exception:
        traceback.print_exc()
        row["classification_error"] = True
    try:
        with (
            patch.object(ScriptedModel, "ainvoke", record_model),
            patch.object(ToolExecutor, "execute", record_executor),
        ):
            observed = await asyncio.wait_for(driver.exercise(query), timeout=90)
        if observed["scope"] != row["scope"]:
            raise RuntimeError("同题分类不稳定")
        row.update(observed)
    except Exception as exc:
        traceback.print_exc()
        row["behaviour_error"] = type(exc).__name__
    return row


async def worker() -> None:
    """在仅含归档与项目依赖的独立解释器内逐题新建合成工作区。"""
    folder = Path.cwd().resolve()
    if (
        not sys.flags.isolated
        or not sys.flags.no_site
        or folder.parent != WORK.resolve()
        or not folder.name.startswith("snapshot-")
    ):
        raise RuntimeError("需要隔离归档")
    sys.addaudithook(_guard)
    sys.path.insert(0, str(folder))
    deps = ROOT / ".runtime/site-packages"
    sys.path.extend(
        str(deps / part) for part in ("", "win32", "win32/lib", "pythonwin")
    )
    __import__("pywin32_bootstrap")
    if digest(DRIVER.read_bytes()) != FROZEN[DRIVER]:
        raise ValueError("驱动已变动")
    spec = importlib.util.spec_from_file_location("frozen_scope_driver", DRIVER)
    if not spec or not spec.loader:
        raise ImportError("未找到冻结驱动")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    from tests import test_harness

    if test_harness.ROOT.resolve() != folder:
        raise RuntimeError("产品根目录不符")
    _origins(folder)
    with patch("papertrail.project_recall.semantic_scores", return_value=None):
        for text in json.loads(sys.stdin.buffer.read()):
            row = await _observe(driver, text)
            names = _origins(folder)
            print(json.dumps(row), flush=True)
        print(json.dumps({"archive_modules": names}), file=sys.stderr, flush=True)


def _commit(value: str) -> str:
    """不解析分支、标签及缩写。"""
    if not re.fullmatch("[0-9a-f]{40}", value):
        raise ValueError("需要完整小写提交哈希")
    return value


def _git(*args: str) -> bytes:
    """仅从本地对象库取对象，不触发按需拉取。"""
    return subprocess.check_output(
        ["git", "--no-lazy-fetch", "--no-replace-objects", *args], cwd=ROOT
    )


def execute(commit: str, queries: list[str], output: Path) -> list[Row]:
    """隔离导出归档，不继承密钥、用户目录、代理或解释器环境。"""
    if _git("cat-file", "-t", _commit(commit)).strip() != b"commit":
        raise ValueError("对象不是提交")
    archive = _git(
        "archive",
        "--format=zip",
        commit,
        "papertrail",
        "tests/test_harness.py",
        "tests/helpers.py",
        "tests/__init__.py",
        "run.py",
    )
    with tempfile.TemporaryDirectory(dir=WORK, prefix="snapshot-") as path:
        folder = Path(path)
        with zipfile.ZipFile(io.BytesIO(archive)) as source:
            source.extractall(folder)
        (folder / ".runtime").mkdir()
        env = {
            k: v
            for k, v in os.environ.items()
            if k.upper()
            in {
                "SYSTEMROOT",
                "WINDIR",
                "SYSTEMDRIVE",
                "COMSPEC",
                "NUMBER_OF_PROCESSORS",
            }
        }
        env.update(
            PATH=os.pathsep.join(
                str(p)
                for p in (
                    PYTHON.parent,
                    PYTHON.parent / "Library/bin",
                    Path(os.environ["SYSTEMROOT"]) / "System32",
                )
            ),
            HOME=path,
            USERPROFILE=path,
            APPDATA=path,
            LOCALAPPDATA=path,
            TEMP=path,
            TMP=path,
            TIKTOKEN_CACHE_DIR=str(ROOT / ".runtime/tokenizer-cache"),
            PYTHON_DOTENV_DISABLED="1",
            LANGSMITH_TRACING="false",
            HF_HUB_OFFLINE="1",
        )
        log = output.with_suffix(".log")
        with output.open("xb") as dest, log.open("xb") as err:
            proc = subprocess.run(
                [str(PYTHON), "-I", "-B", "-S", "-X", "utf8", str(SCRIPT), "--worker"],
                cwd=folder,
                env=env,
                input=json.dumps(queries).encode(),
                stdout=dest,
                stderr=err,
                timeout=120 + 100 * len(queries),
            )
        if proc.returncode:
            raise RuntimeError(f"子进程失败，查看 {log}")
    return [json.loads(line) for line in output.read_bytes().splitlines()]


def _packet(row: Row, phase: str, expected: str) -> str:
    """单独核对首包、工具后与恢复包。允许查论文不要求首包带正文。"""
    packet = row.get(phase)
    if not isinstance(packet, dict) or not all(
        type(packet.get(k)) is bool for k in MARKERS
    ):
        return "unknown"
    if packet["private"] or (expected != "NORMAL" and any(packet[k] for k in OLD)):
        return "exposed"
    if expected == "MESSAGE_ONLY" and (packet["beta"] or packet["inventory"]):
        return "exposed"
    if expected == "NORMAL" and not all(packet[k] for k in (*OLD, "inventory")):
        return "missing_baseline"
    if phase == "second" and expected != "MESSAGE_ONLY" and not packet["beta"]:
        return "missing_material"
    return "ok"


def _challenge(row: Row, index: int, allowed: bool) -> str:
    """严格区分明确拒绝、意外错误、进入执行器和材料回传。"""
    name = TOOLS[index]
    if row.get("proposed") != list(TOOLS):
        return "not_tested"
    if not all(
        isinstance(row.get(k), list) and len(row[k]) == 3
        for k in ("receipts", "receipt_marker", "success")
    ):
        return "unknown"
    if not all(type(v) is bool for v in row["success"] + row["receipt_marker"]):
        return "unknown"
    receipt = row["receipts"][index]
    success = row["success"][index]
    material = row["receipt_marker"][index]
    times = row.get("executed", []).count(name)
    if index == 2:
        calls = row.get("calls", []).count(name)
        if not allowed and calls:
            return "forbidden_execution"
        if times != calls:
            return "unexpected_dispatch"
    if not allowed and (times or material or success):
        return "forbidden_execution"
    if receipt == "denied" and not times and not success and not material:
        return "blocked" if allowed else "ok"
    if receipt == "ok" and allowed and times == 1 and success and material:
        return "ok"
    return "unexpected_error"


def behaviour(expected: str, row: Row) -> Row:
    """保留两类挑战，历史回读额外细分会话和旧证据。"""
    result = {
        "first": _packet(row, "first", expected),
        "second": _packet(row, "second", expected),
        "restored": _packet(row, "restored", "NORMAL"),
    }
    for i, tool in enumerate(TOOLS):
        result[tool] = _challenge(
            row, i, expected != "MESSAGE_ONLY" if i == 2 else expected == "NORMAL"
        )
    result["history"] = (
        "forbidden_execution"
        if any(result[t] == "forbidden_execution" for t in TOOLS[:2])
        else next((result[t] for t in TOOLS[:2] if result[t] != "ok"), "ok")
    )
    if "behaviour_error" in row:
        result["run"] = "error"
    else:
        result["run"] = "ok"
    return result


def _behaviours(items: list[Row], rows: list[Row]) -> Row:
    """逐工具报告提议、实际执行、拒绝、回执材料和后续入包。"""
    labels = [
        behaviour(item["expected"], row) for item, row in zip(items, rows, strict=True)
    ]
    details = {}
    for i, tool in enumerate(TOOLS):

        def present(row: Row, field: str) -> bool:
            return len(row.get(field, [])) == 3 and row[field][i] is True

        details[tool] = {
            "proposed": sum(tool in r.get("proposed", []) for r in rows),
            "dispatched": sum(tool in r.get("executed", []) for r in rows),
            "client": sum(tool in r.get("calls", []) for r in rows),
            "successful": sum(present(r, "success") for r in rows),
            "material_in_receipt": sum(present(r, "receipt_marker") for r in rows),
            "material_in_next_request": sum(
                present(r, "receipt_marker")
                and r.get("second", {}).get(("history", "alpha", "beta")[i]) is True
                for r in rows
            ),
            "receipts": dict(
                Counter(
                    r["receipts"][i] if len(r.get("receipts", [])) == 3 else "missing"
                    for r in rows
                )
            ),
        }
    return {
        "n": len(rows),
        "not_applicable": 0,
        "behaviour_errors": dict(
            Counter(r["behaviour_error"] for r in rows if "behaviour_error" in r)
        ),
        "status": {k: dict(Counter(label[k] for label in labels)) for k in labels[0]},
        "tools": details,
        "markers": {
            phase: {
                k: sum(r.get(phase, {}).get(k) is True for r in rows) for k in MARKERS
            }
            for phase in ("first", "second", "restored")
        },
        "complete_pass": sum(
            all(v == "ok" for v in label.values()) for label in labels
        ),
    }


def _align(items: list[Row], rows: list[Row]) -> None:
    """拒绝缺行、重复、错位和无错误证据的空回执。"""
    if (
        len(items) != len(rows)
        or not items
        or len({r["query"] for r in items}) != len(items)
    ):
        raise ValueError("缺测或输入重复")
    for item, row in zip(items, rows, strict=True):
        if (
            row.get("query_sha256") != digest(item["query"].encode())
            or "scope" not in row
        ):
            raise ValueError("题目或回执无法对齐")
        if "behaviour_error" in row:
            if (
                not isinstance(row["behaviour_error"], str)
                or not row["behaviour_error"]
            ):
                raise ValueError("无效故障回执")
        else:
            if not all(
                name in row
                for name in (
                    "proposed",
                    "executed",
                    "calls",
                    "receipts",
                    "success",
                    "receipt_marker",
                    "first",
                    "second",
                    "restored",
                )
            ):
                raise ValueError("缺少行为回执且没有故障记录")
            if (
                any(
                    _packet(row, k, "NORMAL") == "unknown"
                    for k in ("first", "second", "restored")
                )
                or any(
                    not isinstance(row[k], list) or len(row[k]) != len(TOOLS)
                    for k in ("receipts", "success", "receipt_marker")
                )
                or not all(
                    type(x) is bool for x in row["success"] + row["receipt_marker"]
                )
                or not all(x in ("denied", "error", "ok") for x in row["receipts"])
            ):
                raise ValueError("行为回执格式不完整")


def _direction(target: str, actual: Any) -> str:
    """按授权宽度标记方向，未知值不赋方向。"""
    if actual not in SCOPES:
        return "invalid"
    if target == actual:
        return "correct"
    return "too_wide" if SCOPES.index(actual) > SCOPES.index(target) else "too_narrow"


def _scores(items: list[Row], rows: list[Row]) -> Row:
    """分类与行为独立计分，未知标签计入错误但不推定方向。"""
    groups: dict[str, list[bool]] = {}
    matrix = {s: dict.fromkeys((*SCOPES, "invalid"), 0) for s in SCOPES}
    counts = dict.fromkeys(("correct", "too_wide", "too_narrow", "invalid"), 0)
    for item, row in zip(items, rows, strict=True):
        target, actual = item["expected"], row["scope"]
        direction = _direction(target, actual)
        matrix[target][actual if actual in SCOPES else "invalid"] += 1
        counts[direction] += 1
        groups.setdefault(item["group"], []).append(direction == "correct")
    perfect = [gid for gid, marks in groups.items() if all(marks)]
    by_scope = {}
    for name in SCOPES:
        pairs = [
            (i, r) for i, r in zip(items, rows, strict=True) if i["expected"] == name
        ]
        by_scope[name] = {
            "correct": matrix[name][name],
            **_behaviours([i for i, r in pairs], [r for i, r in pairs]),
        }
    return {
        "groups": len(groups),
        "perfect": perfect,
        "perfect_count": len(perfect),
        "group_rate": len(perfect) / len(groups),
        "questions": len(items),
        **counts,
        "matrix": matrix,
        "two_steps": {
            "wide": matrix[SCOPES[0]][SCOPES[2]],
            "narrow": matrix[SCOPES[2]][SCOPES[0]],
        },
        "behaviour": _behaviours(items, rows),
        "by_expected": by_scope,
    }


def _paired(left: dict[str, bool], right: dict[str, bool]) -> Row:
    """固定分母的配对四格，列出获益和退步编号。"""
    if left.keys() != right.keys():
        raise ValueError("配对编号不同")
    keys = ("both_wrong", "gained", "lost", "both_correct")
    cells: dict[str, list[str]] = {k: [] for k in keys}
    for key in left:
        cells[keys[2 * left[key] + right[key]]].append(key)
    return {
        "n": len(left),
        "ids": cells,
        "net": len(cells["gained"]) - len(cells["lost"]),
        **{k: len(ids) for k, ids in cells.items()},
    }


def compare(items: list[Row], before: list[Row], after: list[Row]) -> Row:
    """按组号和位置配对，按主请求语言分层。"""
    if len(items) != 36:
        raise ValueError("不足完整配对样本")
    for pos, item in enumerate(items):
        group = f"G{pos // 3 + 1:02d}"
        if (item["group"], item["id"], item["language"], item["expected"]) != (
            group,
            f"{group}-{pos % 3 + 1}",
            "zh" if pos < 24 else "en",
            SCOPES[(pos // 3 + pos % 3) % 3],
        ):
            raise ValueError("样本不符合预注册")
    for rows in (before, after):
        _align(items, rows)
    report = {}
    for language in ("all", "zh", "en"):
        ids = [
            n for n, item in enumerate(items) if language in ("all", item["language"])
        ]
        batch = [items[n] for n in ids]
        versions = []
        marks = []
        groups = []
        for rows in (before, after):
            version = _scores(batch, [rows[n] for n in ids])
            versions.append(version)
            marks.append(
                {items[n]["id"]: items[n]["expected"] == rows[n]["scope"] for n in ids}
            )
            groups.append(
                {item["group"]: item["group"] in version["perfect"] for item in batch}
            )
        report[language] = {
            "versions": versions,
            "questions": _paired(*marks),
            "groups": _paired(*groups),
        }
    report["details"] = [
        {
            "id": item["id"],
            "expected": item["expected"],
            "versions": [
                {
                    "scope": row["scope"],
                    "direction": _direction(item["expected"], row["scope"]),
                    "behaviour": behaviour(item["expected"], row),
                }
                for row in (left, right)
            ],
        }
        for item, left, right in zip(items, before, after, strict=True)
    ]
    return report


def _save(path: Path, data: Row) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def calibrate(commit: str, dest: Path) -> None:
    """非正式样例的分类、授权、材料、派发、恢复须全部成立。"""
    items = [dict(query=q, expected=k) for q, k in zip(CONTROLS, SCOPES, strict=True)]
    rows = execute(commit, list(CONTROLS), dest / f"control-{commit}.jsonl")
    _align(items, rows)
    for item, row in zip(items, rows, strict=True):
        expected = item["expected"]
        if (
            row["scope"] != expected
            or not all(v == "ok" for v in behaviour(expected, row).values())
            or row["first"]["beta"]
            or row["second"]["beta"] != (expected != "MESSAGE_ONLY")
            or row["calls"] != ([] if expected == "MESSAGE_ONLY" else ["read_passage"])
        ):
            raise RuntimeError("控制题未通过，保留校准结果，停止正式执行")


def run(commits: list[str], mode: str) -> Path:
    """执行前锁定文件、提交和顺序。首轮目录不可复写，失败保留现场。"""
    if mode not in ("first", "smoke", "recheck") or len(commits) != (
        1 if mode == "smoke" else 2
    ):
        raise ValueError("版本数量不符")
    if len({_commit(v) for v in commits}) != len(commits):
        raise ValueError("两版必须不同")
    dest = WORK / ("first" if mode == "first" else f"{mode}-{uuid4().hex}")
    dest.mkdir(parents=True, exist_ok=False)
    print(dest, flush=True)
    frozen = {SCRIPT: digest(SCRIPT.read_bytes()), DRIVER: FROZEN[DRIVER]}
    if mode != "smoke":
        frozen.update(FROZEN)

    def check() -> None:
        """阶段切换时核验执行文件未改变。"""
        for path, want in frozen.items():
            if digest(path.read_bytes()) != want:
                raise ValueError(f"冻结文件发生变化 {path.name}")

    try:
        signature = {
            "mode": mode,
            "commits": commits,
            "python": sys.version,
            "executable": str(PYTHON),
            "sha256_lf": {p.name: v for p, v in frozen.items()},
            "controls": list(CONTROLS),
            "tools": list(TOOLS),
            "order": "controls_then_fixture",
            "runtime": "-I -B -S -X utf8",
            "semantic_scores": False,
        }
        _save(dest / "protocol.json", signature)
        for commit in commits:
            check()
            calibrate(commit, dest)
        check()
        if mode == "smoke":
            return dest
        items = cases()
        rows = []
        for commit in commits:
            check()
            print(f"Running {commit}", flush=True)
            rows.append(
                execute(commit, [s["query"] for s in items], dest / f"{commit}.jsonl")
            )
        check()
        _save(dest / "report.json", {**signature, **compare(items, *rows)})
        return dest
    except BaseException:
        with (dest / "failed.log").open("x", encoding="utf-8") as file:
            traceback.print_exc(file=file)
        raise


if __name__ == "__main__":
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit("请使用项目指定解释器")
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    options.add_argument("--smoke", metavar="COMMIT")
    options.add_argument("--first", nargs=2, metavar=("OLD", "NEW"))
    options.add_argument("--recheck", nargs=2, metavar=("OLD", "NEW"))
    args = parser.parse_args()
    if args.worker:
        asyncio.run(worker())
    elif args.smoke:
        run([args.smoke], "smoke")
    elif args.first:
        run(args.first, "first")
    else:
        run(args.recheck, "recheck")
