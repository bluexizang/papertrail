"""从固定Git测试源码和原始日志重建133项基线报告，不重新执行测试。"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
COMMIT = "0e8641139051256717aec7973ed34286cc86324a"
LOG = ROOT / ".runtime/audit-baseline-unrestricted-20261204.log"
LOG_SHA256 = "5bb1e23065b6e6a316a2fa390c347f0d6338ee60b40fa9663a41ecb5c46d5a23"
DIRECTORY = ROOT / "docs/工程质量"
MODULES = {
    "test_collections": (
        "文件导入、知识库与RAG管理",
        "本地文件/SQLite，部分ASGI与选择器替身",
    ),
    "test_folders": ("文件夹同步和资料范围", "真实本地文件与索引，合成资料"),
    "test_harness": (
        "研究状态图、上下文、引用、预算和恢复",
        "真实图/SQLite，模型脚本与进程内工具替身",
    ),
    "test_library": (
        "论文库、向量数值、检索与引用",
        "真实本地索引；云端Embedding为替身",
    ),
    "test_model": ("模型适配、流式协议与思考开关", "SDK与HTTP替身/序列化检查"),
    "test_qasper_adapter": ("旧QASPER评测适配器", "合成QASPER数据；不执行真实问答"),
    "test_scholarly": (
        "学术来源、下载与旧检索指标",
        "来源响应替身；本地解析/缓存与服务函数",
    ),
    "test_terminal": ("终端交互、归档与上下文", "真实终端/SQLite；研究执行替身"),
    "test_tracing": ("轨迹持久化与脱敏", "真实本地日志；部分异常注入"),
    "test_web_jobs": (
        "本地接口、任务队列与前端入口",
        "ASGI/队列，研究替身；嵌套Node检查",
    ),
    "test_web_search": (
        "网页工具、快照、校验与缓存",
        "HTTP/来源替身，另有真实stdio缺Key检查",
    ),
}


def git_file(path: str) -> bytes:
    """只读固定提交的文件，不切换或覆盖工作区。"""
    return subprocess.check_output(["git", "show", f"{COMMIT}:{path}"], cwd=ROOT)


def evidence_kind(number: int, module: str) -> str:
    """为涉及特殊执行边界的用例单独标注证据类别。"""
    overrides = {
        9: "webview选择器替身+真实批次校验",
        30: "真实子进程硬退出+真实图/SQLite；租约时钟快进",
        44: "真实本机MCP stdio+合成论文",
        62: "真实SQLite租约；无模型调用",
        79: "真实本地Qdrant+FakeEmbedder向量",
        80: "真实LangChain/SDK+httpx.MockTransport SSE",
        81: "真实LangChain/SDK+httpx.MockTransport SSE",
        83: "终端交互+AsyncMock研究执行",
        84: "真实模型客户端请求序列化；不发网络请求",
        91: "真实请求时钟表+AsyncMock sleep",
        94: "HTTP流与元数据替身+真实文件写入",
        98: "进程内FastMCP server.call_tool；不是stdio",
        112: "Path.replace/sleep异常替身",
        115: "真实Node进程执行前端函数；DOM替身",
        127: "真实httpx请求构造+MockTransport",
        130: "真实httpx错误路径+MockTransport",
        132: "真实本机MCP stdio；仅验证工具发现和缺Key",
    }
    return overrides.get(number, MODULES[module][1])


def inventory() -> tuple[list[dict[str, Any]], dict[str, str]]:
    """将日志测试头、通过标记与固定源码中的方法逐项对齐。"""
    if hashlib.sha256(LOG.read_bytes()).hexdigest() != LOG_SHA256:
        raise ValueError("原始基线日志哈希不同，拒绝覆盖报告。")
    log = LOG.read_text("utf-8")
    headers = list(re.finditer(r"^(test_\w+) \((test_\w+\.\w+)\)", log, re.M))
    summary = re.search(r"Ran (\d+) tests in ([\d.]+)s\s+OK\s*$", log)
    if not summary or int(summary[1]) != 133 or len(headers) != 133:
        raise ValueError("日志总数/测试头/结束状态不符。")
    files = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", COMMIT, "tests"],
        cwd=ROOT,
        text=True,
    ).splitlines()
    methods, hashes = {}, {}
    for name in files:
        if not Path(name).name.startswith("test_") or not name.endswith(".py"):
            continue
        content = git_file(name)
        hashes[name] = hashlib.sha256(content).hexdigest()
        for cls in ast.parse(content.decode("utf-8")).body:
            if not isinstance(cls, ast.ClassDef):
                continue
            for method in cls.body:
                if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if not method.name.startswith("test_"):
                    continue
                identifier = f"{Path(name).stem}.{cls.name}.{method.name}"
                methods[identifier] = {
                    "id": identifier,
                    "file": name,
                    "line": method.lineno,
                    "end_line": method.end_lineno,
                    "assert_expressions": [
                        ast.unparse(n)
                        for n in ast.walk(method)
                        if isinstance(n, ast.Call)
                        and isinstance(n.func, ast.Attribute)
                        and n.func.attr.startswith("assert")
                    ],
                }
    rows = []
    for index, header in enumerate(headers):
        identifier = header[2] + "." + header[1]
        end = headers[index + 1].start() if index + 1 < len(headers) else len(log)
        block = log[header.end() : end]
        if not re.search(r"(?:\.\.\. |\n)ok\s*(?:\n|$)", block):
            raise ValueError("缺少单项通过标记：" + identifier)
        rows.append(
            {
                "number": index + 1,
                **methods[identifier],
                "status": "passed",
                "log_header_line": log.count("\n", 0, header.start()) + 1,
            }
        )
    if {r["id"] for r in rows} != set(methods) or len(methods) != 133:
        raise ValueError("固定源码与日志测试方法不一一对应。")
    node = git_file("tests/web_failure_ui.cjs")
    hashes["tests/web_failure_ui.cjs"] = hashlib.sha256(node).hexdigest()
    return rows, hashes


def main() -> int:
    """生成分层阅读报告及逐项证据，保持旧测试与当前实现的边界。

    Returns
    -------
    int
        所有身份/哈希/数量/通过标记核对成功返回0，不执行历史测试。
    """
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise RuntimeError(f"必须使用指定解释器：{PYTHON}")
    sys.stdout.reconfigure(encoding="utf-8")
    rows, hashes = inventory()
    annotations_path = DIRECTORY / "133项基线测试说明.json"
    annotations = json.loads(annotations_path.read_text("utf-8"))
    if annotations["baseline_commit"] != COMMIT:
        raise ValueError("中文说明的源码版本不符。")
    notes = {r["test_id"]: r for r in annotations["cases"]}
    if set(notes) != {r["id"] for r in rows}:
        raise ValueError("中文说明与日志清单不一致。")
    for row in rows:
        note = notes[row["id"]]
        if row["number"] != note["number"]:
            raise ValueError("中文说明的顺序不一致。")
        row.update({k: v for k, v in note.items() if k not in {"test_id", "number"}})
        row["evidence_kind"] = evidence_kind(row["number"], row["id"].split(".")[0])
        row["source_url"] = (
            f"https://github.com/bluexizang/papertrail/blob/{COMMIT}/"
            f"{row['file']}#L{row['line']}"
        )
    counts = Counter(r["id"].split(".")[0] for r in rows)
    node_lines = git_file("tests/web_failure_ui.cjs").decode("utf-8").splitlines()
    node_cases = []
    for line_number, line in enumerate(node_lines, 1):
        match = re.match(r'^test\("([^"\n]+)"', line)
        if match:
            node_cases.append({"name": match[1], "line": line_number})
    if len(node_cases) != 6:
        raise ValueError("固定Node源文件中的嵌套用例数量不同。")
    verified = {
        "baseline_commit": COMMIT,
        "reported_seconds": 109.402,
        "log": LOG.relative_to(ROOT).as_posix(),
        "log_sha256": LOG_SHA256,
        "log_header_count": len(rows),
        "source_method_count": len(rows),
        "individual_pass_markers": len(rows),
        "failures": 0,
        "errors": 0,
        "skips": 0,
        "module_counts": dict(counts),
        "historical_source_sha256": hashes,
        "annotation_sha256": hashlib.sha256(annotations_path.read_bytes()).hexdigest(),
        "report_builder_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "assert_expressions_scope": "静态AST表达式；不是断言执行次数/顺序或覆盖率",
        "nested_node_suite": {
            "python_wrapper": rows[114]["id"],
            "asserted_result": "subprocess returncode == 0",
            "separate_tap_saved_in_main_log": False,
            "declared_cases": node_cases,
        },
        "limits": [
            "这是旧日志和固定Git测试方法的身份核对，不重新运行133项。",
            "旧日志未保存所有当时运行时源码和安装依赖的完整指纹。",
            "没有语句/分支覆盖率、逐项耗时、真实模型正确率或WebView视觉验收。",
            "6个Node用例由其中1个Python方法嵌套启动，不额外加到133。",
        ],
        "cases": rows,
    }
    (DIRECTORY / "133项基线测试核对.json").write_text(
        json.dumps(verified, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# 133项基线测试逐项明细",
        "",
        "对应第2/15项。只依据0.7.4提交0e86411的测试源码及原始133项日志，"
        "按原日志顺序编号B001—B133。不是重新执行结果，不包含0.8.0新增用例。",
        "",
        "先读[总结报告](133项基线测试报告.md)；表达式和哈希见"
        "[机器核对清单](133项基线测试核对.json)。每项边界按实际断言填写，"
        "不把方法名当作覆盖证明。",
        "",
    ]
    for module, (title, _) in MODULES.items():
        selected = [r for r in rows if r["id"].startswith(module + ".")]
        lines += [f'<a id="{module}"></a>', f"## {title}（{len(selected)}项）", ""]
        for row in selected:
            identifier = f"B{row['number']:03d}"
            lines += [
                f"### {identifier}｜{row['title']}",
                "",
                f"- 操作：{row['operation']}。",
                f"- 判定通过：{row['expected']}。",
                f"- 验证边界：{row['limitation']}。证据类型：{row['evidence_kind']}。",
                f"- 历史用例：[{row['id']}]({row['source_url']})；"
                f"原日志第{row['log_header_line']}行起，状态通过。",
                "",
            ]
    lines += [
        "## B115内部的6项Node检查（不增加133的计数）",
        "",
        "Python入口检查Node退出码；其独立TAP输出没有写入主日志。"
        "以下名称和行号取自固定Git版本的JS文件。",
        "",
    ]
    for case in node_cases:
        url = (
            f"https://github.com/bluexizang/papertrail/blob/{COMMIT}/"
            f"tests/web_failure_ui.cjs#L{case['line']}"
        )
        lines.append(f"- [{case['name']}]({url})。")
    (DIRECTORY / "133项基线测试逐项明细.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "OK",
                "cases": len(rows),
                "modules": len(counts),
                "individual_ok_markers": len(rows),
                "runtime_tests_rerun": False,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
