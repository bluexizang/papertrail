"""从当前代码生成实际状态图，核对架构文档中的符号与调用表达式。"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import site
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
REPORT = ROOT / "docs/工程质量/系统审查与真实数据流.md"
START = "<!-- actual-langgraph:start -->"
END = "<!-- actual-langgraph:end -->"


def definitions(path: Path) -> dict[str, ast.AST]:
    """按限定名称索引函数、异步函数和类，包含嵌套函数。"""
    found: dict[str, ast.AST] = {}

    def visit(nodes: list[ast.stmt], prefix: str = "") -> None:
        for node in nodes:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                name = prefix + node.name
                found[name] = node
                visit(node.body, name + ".")
            else:
                visit(
                    [
                        child
                        for child in ast.iter_child_nodes(node)
                        if isinstance(child, ast.stmt)
                    ],
                    prefix,
                )

    visit(ast.parse(path.read_text("utf-8")).body)
    return found


def main() -> int:
    """核对可机械验证的结构，保留人工语义审查的边界。

    Returns
    -------
    int
        所有结构核对通过为0；不调用模型、不打开用户数据库。
    """
    if Path(sys.executable).resolve() != EXPECTED.resolve():
        raise RuntimeError(f"必须使用指定解释器：{EXPECTED}")
    sys.stdout.reconfigure(encoding="utf-8")
    packages = ROOT / ".runtime/site-packages"
    site.addsitedir(str(packages))
    sys.path[:0] = [str(ROOT), str(packages)]
    from papertrail.config import Settings
    from papertrail.graph import build_research_graph

    graph = build_research_graph(Settings()).get_graph()
    mermaid = graph.draw_mermaid().strip()
    document = REPORT.read_text("utf-8")
    actual = document.split(START, 1)[1].split(END, 1)[0].strip()
    if actual != "```mermaid\n" + mermaid + "\n```":
        raise ValueError("文档中的实际LangGraph图与当前构建结果不同。")
    symbols: list[dict[str, Any]] = []
    for label, relative, line in re.findall(
        r"\[([^\]]+)\]\(../../(papertrail/[a-z_]+\.py)#L(\d+)\)", document
    ):
        lookup = definitions(ROOT / relative)
        if label not in lookup or lookup[label].lineno != int(line):
            raise ValueError(f"源码符号定位不符：{relative}:{label}:{line}")
        symbols.append({"file": relative, "symbol": label, "line": int(line)})

    calls = {
        ("runtime.py", "run_question"): [
            "create_chat_model",
            "run_graph",
            "store.acquire",
        ],
        ("graph.py", "run_graph"): [
            "model.bind_tools",
            "build_research_graph",
            "graph.ainvoke",
        ],
        ("graph.py", "model_node"): [
            "build_context",
            "invoke_model",
            "context.store.reserve_request",
        ],
        ("graph.py", "tools_node"): [
            "context.executor.execute",
            "_read_batch",
            "_parallel_reads",
        ],
        ("graph.py", "_read_batch"): ["context.executor.prepare"],
        ("graph.py", "_parallel_reads"): [
            "asyncio.gather",
            "context.executor.available[name].ainvoke",
            "context.executor.accept_evidence",
            "context.commit",
        ],
        ("library.py", "PaperLibrary._search"): [
            "self._validate_scope",
            "vector_coverage",
            "self._read_passages",
        ],
        ("graph.py", "verify_node"): ["context.executor.verify_response"],
        ("graph.py", "ResearchContext.emit"): [
            "self._receipts.append",
            "self._publish",
        ],
        ("graph.py", "ResearchContext.step"): [
            "self.commit",
            "self._publish",
            "self._receipts.clear",
        ],
        ("graph.py", "ResearchContext.commit"): ["self.store.save", "self.trace.save"],
        ("graph.py", "ResearchContext._publish"): [
            "self.trace.record",
            "self.on_event",
        ],
        ("model.py", "invoke_model.stream"): ["runnable.astream", "emit"],
        ("tools.py", "ToolExecutor.execute"): ["self.available[name].ainvoke"],
        ("mcp_client.py", "LibraryClient.tools.callback_for.invoke"): ["self.call"],
        ("mcp_client.py", "LibraryClient.call"): ["self.session.call_tool"],
    }
    checked = []
    for (file, symbol), expected in calls.items():
        node = definitions(ROOT / "papertrail" / file)[symbol]
        seen = {ast.unparse(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)}
        missing = set(expected) - seen
        if missing:
            raise ValueError(f"调用表达式未找到：{file}:{symbol}:{missing}")
        checked.append({"file": file, "symbol": symbol, "calls": expected})
    result = {
        "status": "OK",
        "scope": "实际图构建、源码符号准确行号、指定调用表达式；不证明所有运行路径语义",
        "actual_graph": graph.to_json(),
        "symbols": symbols,
        "call_sites": checked,
        "source_sha256": {
            p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / "papertrail").glob("*.py"))
        },
        "document_sha256": hashlib.sha256(REPORT.read_bytes()).hexdigest(),
        "checker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "limitations": [
            "手绘的函数装配与展示流图是源码说明，不是LangGraph额外节点。",
            "本命令不请求DeepSeek、不启动MCP、不执行UI可用性验收。",
            "调用表达式出现不证明每个分支必定执行。",
        ],
    }
    behavior_log = ROOT / ".runtime/architecture-review-behavior.log"
    if behavior_log.exists():
        log = behavior_log.read_text("utf-8")
        total = re.search(r"Ran (\d+) tests in ([\d.]+)s", log)
        result["historical_controlled_behavior_check"] = {
            "status": "OK" if total and log.rstrip().endswith("OK") else "UNCONFIRMED",
            "tests": int(total[1]) if total else None,
            "seconds": float(total[2]) if total else None,
            "log": behavior_log.relative_to(ROOT).as_posix(),
            "log_sha256": hashlib.sha256(behavior_log.read_bytes()).hexdigest(),
            "scope": "synthetic text, scripted model and local graph; "
            "no real model quality or visual acceptance",
        }
    output = ROOT / "docs/工程质量/架构核对结果.json"
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "OK",
                "symbols": len(symbols),
                "call_sites": len(checked),
                "report": str(output),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
