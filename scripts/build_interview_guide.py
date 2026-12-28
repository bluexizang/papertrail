"""把本机已核验的学习证据嵌入离线手册，按需输出 PDF 与版面检查结果。"""

from __future__ import annotations

import argparse
import ast
import base64
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "docs/求职学习"
BOOK = BASE / "PaperTrail面试图解.html"
PUBLIC = "https://papertrail-study-atlas.xiznagblue.chatgpt.site/"
EXPECTED = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
META = {
    "entry": (
        "runtime",
        "run_question",
        "previous = store.acquire",
        "执行权到手后，再检查恢复目标。",
    ),
    "route": (
        "graph",
        "route",
        'if state["status"]',
        "草稿优先送审，待执行工具和预算上限决定其余路径。",
    ),
    "client": (
        "mcp_client",
        "call",
        "self.session.call_tool",
        "请求跨进程，返回值还需要本地结构检查。",
    ),
    "model": (
        "graph",
        "model_node",
        "reserve_request",
        "查询一次模型之前，先把预计用量记到账本。",
    ),
    "verify": (
        "graph",
        "verify_node",
        "if not valid:",
        "错误细节回给模型，草稿暂不交付。",
    ),
    "cite": (
        "citations",
        "validate_answer",
        "if passage is None:",
        "先查证据和范围，再核对摘录。",
    ),
    "conflict": (
        "fact_conflicts",
        "detect_fact_conflict",
        "original =",
        "核对单段完整引文中的训练轮数、排除条件及准确率归属。缺少一侧分数时提示补证。",
    ),
    "respond": (
        "responses",
        "render_response",
        "checked = validate_answer",
        "事实走引用校验，推断和假设另核依据编号。",
    ),
    "prepare": (
        "tools",
        "prepare",
        "paper_ids",
        "工具参数进入执行层后仍然受本轮论文范围约束。",
    ),
    "context": (
        "context",
        "build_context",
        "def pack(",
        "窗口里的可见消息和存储中的完整记录分开。",
    ),
    "rank": (
        "evidence_ranking",
        "rank",
        "scores",
        "单篇候选排序与整套问答成功率需要分别评估。",
    ),
    "matrix": (
        "project_matrix_auto",
        "extract_fields",
        "",
        "检查抽取入口的参数，把缺项与冲突分开。",
    ),
    "note": (
        "project_memory",
        "note_prompt",
        "rows = _candidates",
        "把候选转为可预览内容，候选为空时不自动提醒。",
    ),
    "access": (
        "request_scope",
        "input_scope",
        "command, body = split_turn_command(question)",
        "当轮限制优先，明确的终端命令可减少语言歧义。",
    ),
    "guard": (
        "project_visibility",
        "check_turn_access",
        "",
        "从已使用的版本重新检查发送与交付条件。",
    ),
    "recall": (
        "project_recall",
        "_rank_notes",
        "if automatic:",
        "自动提醒先检查本轮历史权限。显式挑选仍受项目与来源权限约束。",
    ),
    "save": (
        "sessions",
        "save",
        "CASE WHEN ? THEN 0 WHEN lease_until",
        "未被接管时仍可保存结果，过期租约不会延长。接管后旧身份写入回滚。",
    ),
    "dispatch": (
        "graph",
        "begin_dispatch",
        "def check_access",
        "先拿会话写锁，按需锁定项目和资料。计数提交即本地派发，随后释放来源锁。",
    ),
    "lock": (
        "sessions",
        "save",
        "self._check_execution",
        "取得写锁后检查持有人、租约期限和本次依赖，失败时不提交派发次数。",
    ),
    "unsent": (
        "graph",
        "model_node",
        "elif dispatched:",
        "完整用量已记录时沿用结算。未派发可释放，否则用量不明时保留占用。",
    ),
    "notify": (
        "graph",
        "step",
        "for value in self._receipts",
        "先保存节点结果，再发完成通知。中途流式增量另行发布。",
    ),
    "archive": (
        "session_archive",
        "verified_response_index",
        "",
        "可供将来回读的已交付结果需要单独建立索引。",
    ),
    "lease": (
        "sessions",
        "acquire",
        "BEGIN IMMEDIATE",
        "短事务修改租约，执行模型时不长期占用数据库写锁。",
    ),
    "reserve": (
        "sessions",
        "reserve_request",
        "BEGIN IMMEDIATE",
        "核对持有人和期限、计算占用、判限和预留共用连接与事务。",
    ),
    "settle": (
        "sessions",
        "settle_request",
        "unknown",
        "未得到用量时保留预留，按请求编号核对后结算。",
    ),
    "batch": (
        "graph",
        "_read_batch",
        "for call in pending",
        "只合批连续的本地只读请求，顺序屏障不可跳过。",
    ),
    "parallel": (
        "graph",
        "_parallel_reads",
        "asyncio.gather",
        "并行拿结果，收集回执时检查每个调用。",
    ),
    "pending": (
        "graph",
        "pending_calls",
        "answered =",
        "用工具回执 ID 对应原请求，识别还缺哪些动作。",
    ),
    "jobs": (
        "jobs",
        "start",
        "self.store.pending",
        "重启只重排未开始的任务，运行中的任务留下中断记录。",
    ),
    "retry": (
        "jobs",
        "retry_once",
        "BEGIN IMMEDIATE",
        "同一失败任务只允许一个直接后继。",
    ),
    "role": (
        "review_agents",
        "_verify",
        "",
        "角色只能使用自己实际见过的候选，反查可独立失败。",
    ),
    "reconcile": (
        "graph",
        "run_graph",
        "snapshot = await graph.aget_state",
        "有图快照时从已提交会话重新对齐，没有时以会话状态启动。",
    ),
    "stream": (
        "web",
        "events",
        "status = initial",
        "每次先看任务状态，再读取事件。已看到终态时，尾事件一定已经提交。",
    ),
    "persistence": (
        "jobs",
        "_persist_status",
        "attempts = 1 if status",
        "领取不明时不执行，终态最多补写一次，不能重新执行外部动作。",
    ),
    "grant": (
        "terminal",
        "chat_loop",
        "state = store.adjust_budget",
        "只把额度更新时的原轮次交给自动恢复入口，取得租约后再次比对。",
    ),
    "capture": (
        "project_visibility",
        "capture_inputs",
        "sources = _turn_sources",
        "复查可能影响当轮回答的手记和授权批次，不能据此判定模型采信了什么。",
    ),
    "freeze": (
        "projects",
        "save_snapshot",
        "INSERT INTO snapshot_access",
        "首版快照、输入版本和授权标记随同一项目写事务提交。",
    ),
    "pair": (
        "experiment_compare",
        "compare_runs",
        "key = (run.dataset",
        "按数据集、版本、划分和轮数分组，再对齐种子。两侧版本均未知时允许配对并警告。",
    ),
    "repair": (
        "experiment_plan",
        "repair_plan",
        "by_condition:",
        "只规划已有记录所缺的对照，按轮数计算预算，不执行训练。",
    ),
}


def excerpt(module: str, symbol: str, focus: str, note: str) -> dict[str, Any]:
    """按语法树定位函数，从工作区抽取有明确行号的原始短片段。

    Returns
    -------
    dict
        文件、函数、代码摘录及起始行，不携带本机绝对路径。
    """
    path = ROOT / "papertrail" / f"{module}.py"
    source = path.read_text(encoding="utf-8-sig")
    lines = source.splitlines()
    matches = [
        n
        for n in ast.walk(ast.parse(source))
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == symbol
    ]
    if not matches:
        raise ValueError(f"函数缺失 {module}.{symbol}")
    for node in matches:
        end = node.end_lineno or node.lineno
        for pos in range(node.lineno - 1, end):
            if focus in lines[pos]:
                start = max(node.lineno - 1, pos - 1)
                return dict(
                    file=path.name,
                    symbol=symbol,
                    line=node.lineno,
                    start=start + 1,
                    note=note,
                    code="\n".join(lines[start : min(end, start + 16)]),
                )
    raise ValueError(f"定位失效 {module}.{symbol} {focus}")


def evidence(revision: str) -> dict[str, Any]:
    """仅导入指定的合成摘要与已脱敏成绩，不读取运行配置或个人记录。"""
    docs = {
        "flow": "一次真实执行",
        "before": "引文反例",
        "after": "引文反例复测",
        "b0": "后端并发实验",
        "b1": "预算修复复测",
        "oral": "口述训练",
    }
    result = {
        key: json.loads((BASE / f"{name}.json").read_text(encoding="utf-8"))
        for key, name in docs.items()
    }
    report = ROOT / "docs/工程质量/跨主题记忆保留组_20261228.json"
    stats = json.loads(report.read_text(encoding="utf-8"))["汇总"]
    keys = ("正例", "正例完全正确", "负例", "误报", "实际完成语义推理次数")
    result["transfer"] = {k: {v: row[v] for v in keys} for k, row in stats.items()}
    result["version"] = subprocess.check_output(
        [
            "git",
            "rev-parse",
            "--short",
            "--verify",
            "--end-of-options",
            revision + "^{commit}",
        ],
        cwd=ROOT,
        text=True,
    ).strip()
    result["sources"] = {k: excerpt(*v) for k, v in META.items()}
    changed = set()
    for name in sorted({row["file"] for row in result["sources"].values()}):
        path = ROOT / "papertrail" / name
        current = path.read_text(encoding="utf-8-sig").splitlines()
        baseline = (
            subprocess.check_output(
                ["git", "show", f"{result['version']}:papertrail/{name}"], cwd=ROOT
            )
            .decode("utf-8-sig")
            .splitlines()
        )
        for row in result["sources"].values():
            if row["file"] != name:
                continue
            start = row["start"] - 1
            snippet = row["code"].splitlines()
            end = start + len(snippet)
            if current[start:end] != snippet:
                raise ValueError(f"摘录与本机源码不符 {name} {start + 1}")
            if baseline[start:end] != snippet:
                changed.add(name)
    result["changed"] = sorted(changed)
    print("摘录数", len(META), "相对基线的行号或片段差异", result["changed"])
    result["site"] = PUBLIC
    result["qr"] = base64.b64encode((BASE / "手机扫码.png").read_bytes()).decode(
        "ascii"
    )
    return result


def embed(revision: str) -> None:
    """原位更新一处内嵌数据块，脚本、样式和手写说明均保留。"""
    html = BOOK.read_text(encoding="utf-8")
    payload = json.dumps(evidence(revision), ensure_ascii=False, indent=1)
    payload = payload.replace("<", r"\u003c").replace(">", r"\u003e")
    pattern = r'(<script id="evidence" type="application/json">).*?(</script>)'
    output, n = re.subn(pattern, lambda m: m[1] + payload + m[2], html, flags=re.DOTALL)
    if n != 1:
        raise ValueError("内嵌数据块需要且只能有一处")
    if html != output:
        BOOK.write_text(output, encoding="utf-8", newline="\n")


def verify(pdf: bool, qa_dir: Path | None) -> None:
    """在无网络浏览器检查页面、交互、题卡、链接与打印分页。"""
    from playwright.sync_api import sync_playwright

    errors: list[str] = []
    if qa_dir:
        qa_dir.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as engine:
        options: dict[str, Any] = {}
        if not Path(engine.chromium.executable_path).is_file():
            options["channel"] = "msedge"
        browser = engine.chromium.launch(headless=True, **options)
        tab = browser.new_page(offline=True, viewport={"width": 1440, "height": 960})
        tab.on("pageerror", lambda exc: errors.append(str(exc)))
        tab.goto(BOOK.as_uri())
        if errors:
            raise RuntimeError(errors)
        ids = tab.evaluate("topics.map(x=>x[0])")
        assert len(ids) == 13
        for width in [1440, 1024, 768, 390, 320]:
            tab.set_viewport_size({"width": width, "height": 940})
            for key in ids:
                tab.evaluate("(id)=>{history.replaceState(null,'','#'+id);draw()}", key)
                if tab.evaluate(
                    "()=>document.documentElement.scrollWidth>innerWidth+1"
                ):
                    errors.append(f"{key} 宽度溢出 {width}")
                hrefs = tab.locator("main a").evaluate_all(
                    "els=>els.map(x=>x.getAttribute('href'))"
                )
                for href in hrefs:
                    if href.startswith("#"):
                        assert href[1:] in ids
                    elif (
                        href != PUBLIC
                        and not (BASE / href.split("#")[0]).resolve().is_file()
                    ):
                        errors.append(href)
                if (
                    qa_dir
                    and width in (1440, 390)
                    and key
                    in (
                        "start",
                        "trace",
                        "map",
                        "proof",
                        "memory",
                        "budget",
                        "eval",
                        "oral",
                    )
                ):
                    tab.screenshot(path=qa_dir / f"{key}-{width}.png", full_page=True)
        tab.set_viewport_size({"width": 1440, "height": 960})
        tab.set_default_timeout(4000)

        def go(key: str) -> None:
            tab.locator(f'nav a[href="#{key}"]').click()
            tab.wait_for_function("key=>current()===key", arg=key)

        def click(action: str, value: int | str | None = None) -> None:
            target = f'main button[data-do="{action}"]'
            if value is not None:
                target += f'[data-v="{value}"]'
            tab.locator(target).first.click()

        go("trace")
        for i in range(12):
            tab.locator(f'#track button[data-v="{i}"]').click()
            assert tab.evaluate("frame") == i
        assert "已落库" in tab.locator("#live").inner_text()
        tab.keyboard.press("ArrowLeft")
        assert tab.evaluate("frame") == 10
        go("proof")
        for i in range(5):
            click("example", i)
            assert tab.evaluate("example") == i
        assert "outside_scope" in tab.locator("#proofLive").inner_text()
        go("memory")
        click("scope", 2)
        assert "禁止新取证" in tab.locator("#accessLive").inner_text()
        go("budget")
        click("lease", 3)
        assert "不会续租" in tab.locator("#leaseLive").inner_text()
        click("lease", 4)
        click("ledger", 4)
        assert "310" in tab.locator("#moneyLive").inner_text()
        go("eval")
        click("eval", 1)
        click("eval", 2)
        assert "928" in tab.locator("#evalLive").inner_text()
        go("oral")
        click("filter", "后端")
        click("oral", 11)
        click("timer")
        click("follow")
        click("answer")
        click("mark")
        assert "BEGIN IMMEDIATE" in tab.locator("#oralContent").inner_text()
        go("test")
        assert "不会续租" in tab.locator("fieldset").last.inner_text()
        for i, answer in enumerate(tab.evaluate("qs.map(x=>x[2])")):
            tab.locator(f'input[name="q{i}"][value="{answer}"]').check()
        tab.reload()
        assert "答对 10" in tab.locator("#quizScore").inner_text()
        assert tab.evaluate("progress.marked.includes(11)")
        click("mistakes")
        assert "没有已作答" in tab.locator("#quizFields").inner_text()
        click("clearquiz")
        assert tab.locator("fieldset").count() == 10
        go("start")
        tab.emulate_media(media="print")
        tab.evaluate("document.fonts.ready")
        gaps = tab.evaluate("""Array.from(document.querySelectorAll('.page'),p=>
            Math.round(p.querySelector('.pfoot').getBoundingClientRect().top-
            p.querySelector('.bodycopy').getBoundingClientRect().bottom))""")
        print("页脚净空 px", gaps)
        if not gaps or min(gaps) < 4:
            errors.append("打印版正文越界或没有页面")
        if pdf and not errors:
            content = tab.pdf(
                print_background=True,
                prefer_css_page_size=True,
                outline=True,
                tagged=True,
            )
            from io import BytesIO

            from pypdf import PdfReader

            document = PdfReader(BytesIO(content))
            if len(document.pages) != len(gaps):
                raise ValueError("PDF 页数与版面不一致")
            for page in document.pages:
                if len(page.extract_text()) < 90:
                    raise ValueError("打印正文缺失")
            BOOK.with_suffix(".pdf").write_bytes(content)
        browser.close()
    if errors:
        raise RuntimeError(errors)
    print("13 章、5 种屏宽、交互、离线链接与打印布局均通过。")


def main() -> None:
    """命令行可仅更新内容，或检查后生成同一版本的全册 PDF。"""
    if Path(sys.executable).resolve() != EXPECTED.resolve():
        raise RuntimeError(f"请使用项目指定解释器 {EXPECTED}")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--pdf", action="store_true")
    parser.add_argument("--qa-dir", type=Path)
    args = parser.parse_args()
    if args.qa_dir and not args.qa_dir.resolve().is_relative_to(ROOT / ".runtime"):
        raise ValueError("验收截图存放到 .runtime 子目录")
    os.environ["PYTHONUTF8"] = "1"
    embed(args.revision)
    if args.pdf or args.qa_dir:
        verify(args.pdf, args.qa_dir)


if __name__ == "__main__":
    main()
