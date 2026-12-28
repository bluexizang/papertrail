"""在隔离页面验证图册与手机布局，生成不带本机信息的可打印大图。"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from io import BytesIO
from pathlib import Path

from playwright.sync_api import Page, sync_playwright
from pypdf import PdfReader, PdfWriter
from pypdf.annotations import Link

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "docs/求职学习/全景课堂"
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
MAPS = (
    "overview",
    "product",
    "case",
    "code",
    "agent",
    "retrieval",
    "context",
    "memory",
    "lineage",
    "schema",
    "parallel",
    "recovery",
    "dispatch",
    "delivery",
    "metrics",
    "roles",
    "handoff",
    "scope",
    "matrix",
    "triage",
    "access",
    "impact",
    "answers",
    "landscape",
    "scorecard",
    "resume",
    "board",
    "boundary",
    "picknotes",
    "checkcell",
    "flow",
    "packet",
    "seven",
    "runs",
    "review",
    "panorama",
)
VIEWS = MAPS + (
    "gallery",
    "lab-trace",
    "lab-case",
    "lab-evidence",
    "lab-privacy",
    "lab-budget",
    "lab-dispatch",
    "lab-delivery",
    "lab-lineage",
    "lab-roles",
    "lab-matrix",
    "lab-access",
    "lab-impact",
    "lab-answers",
    "lab-compare",
    "lab-resume",
    "lab-picknotes",
    "lab-checkcell",
    "lab-archive",
    "lab-review",
    "drill",
    "quiz",
)
FILES = {
    "index.html",
    "atlas.css",
    "study.js",
    "practice.js",
    "maps.js",
    "mark.svg",
    "PaperTrail-Atlas.pdf",
    "PaperTrail-Whiteboard.pdf",
    "whiteboard.html",
}


def check_case_snapshot() -> None:
    """只读本机合成案例，校验公开课所用的算例与复现实测一致。"""
    report = json.loads((BOOK.parent / "研究判断案例.json").read_text("utf8"))
    before = report["initial"]
    assert before["raw_gain"] == 2 and before["pairs"] == 0
    pair = report["paired"]
    assert pair["seeds"] == [7, 8, 9] and pair["epochs"] == 50
    assert pair["base"] == [80, 79, 81] and pair["trial"] == [81, 79, 80]
    assert pair["mean"] == 0 and pair["sample_sd"] == 1
    after = report["correction"]
    assert after["new"] == 83 and after["mean"] == 1
    assert after["pending_preview"] == 0 and after["pending"] == 2
    assert after["active"] == 5 and not after["control_pending"]


def check_whiteboard(tab: Page) -> None:
    """核对双岗白板、公开跳转和遮答模式，禁止本机路径混入 PDF。

    Parameters
    ----------
    tab : Page
        已停在项目总图的离线浏览器页。
    """
    routes = [
        "panorama",
        "lab-trace/7",
        "lab-archive/1",
        "flow",
        "runs",
        "lab-review/1",
    ]
    public = "https://papertrail-study-atlas.xiznagblue.chatgpt.site/#"
    name = "PaperTrail-Whiteboard.pdf"
    doc = PdfReader(BOOK / name)
    assert len(doc.pages) == len(doc.outline) == 2
    links = []
    for page in doc.pages:
        for annotation in page.get("/Annots", []):
            action = annotation.get_object()["/A"]
            assert action["/S"] == "/URI"
            links.append(str(action["/URI"]))
    assert links == [public + route for route in routes]

    assert tab.locator('.pathPicker a[href="whiteboard.html"]').count() == 1
    sheet = tab.context.new_page()
    try:
        sheet.goto((BOOK / "whiteboard.html").as_uri())
        anchors = sheet.locator(".links a").evaluate_all(
            "els=>els.map(a=>a.getAttribute('href'))"
        )
        assert anchors == ["index.html#" + route for route in routes]
        assert sheet.locator(f'a[download="{name}"]').count() == 1
        assert sheet.locator(".step").count() == 10
        assert sheet.locator(".matrix tbody tr").count() == 3
        for width in (320, 390, 768, 900, 1024, 1366, 1440, 1620):
            sheet.set_viewport_size({"width": width, "height": 940})
            for hidden in (17, 0):
                sheet.get_by_role("button").click()
                assert sheet.locator('.answer[aria-hidden="true"]').count() == hidden
                assert sheet.evaluate(
                    "document.documentElement.scrollWidth<=innerWidth"
                )
    finally:
        sheet.close()


def link_atlas(tab: Page, content: bytes) -> bytes:
    r"""在总图与专题之间添加页内跳转，标注坐标取自实际印刷版。

    Parameters
    ----------
    tab : Page
        使用打印样式、已生成总图与各专题的页面。
    content : bytes
        浏览器直接打印的 PDF。

    Returns
    -------
    bytes
        添加本地目录和双向页内链接后保存的图册。

    Notes
    -----
    浏览器以左上角为原点，PDF 以左下角为原点。用当前纸张的相对
    坐标换算，若纸张宽高为 \(W,H\)，则有 \(x'=Wx,\ y'=H(1-y)\)。
    """
    boxes = tab.evaluate("""()=>{
      if(!document.querySelector('#booklet')) makeBook();
      const pages=[...document.querySelectorAll('#booklet .paper')];
      const box=(el,i)=>{
        const r=el.getBoundingClientRect(), p=pages[i].getBoundingClientRect();
        return [(r.left-p.left)/p.width,(p.bottom-r.bottom)/p.height,
                (r.right-p.left)/p.width,(p.bottom-r.top)/p.height];
      };
      return [
        ...[...pages[0].querySelectorAll('[data-node] rect.hit')].map((el,i)=>{
          const target=byId.panorama.nodes[i].target;
          return [0,order.indexOf(target)+1,box(el,0),byId[target].short];
        }),
        ...pages.slice(1).map((page,i)=>[i+1,0,box(page.querySelector('.backIndex'),i+1),'返回总图'])
      ];
    }""")
    original = PdfReader(BytesIO(content))
    writer = PdfWriter(clone_from=original)
    writer.add_metadata({"/Title": "PaperTrail · 项目总图与双岗专题"})
    assert len(boxes) == 2 * (len(MAPS) - 1)
    assert {b[1] for b in boxes if b[0] == 0} == set(range(1, len(MAPS)))
    writer.add_outline_item("项目总图", 0)
    for page_index, target, bounds, label in sorted(boxes):
        x0, y0, x1, y1 = bounds
        assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
        paper = writer.pages[page_index].mediabox
        w, h = float(paper.width), float(paper.height)
        rect = (w * x0, h * y0, w * x1, h * y1)
        writer.add_annotation(page_index, Link(rect=rect, target_page_index=target))
        if not page_index:
            writer.add_outline_item(f"{target:02d}　{label}", target)
    buffer = BytesIO()
    writer.write(buffer)
    result = buffer.getvalue()
    checked = PdfReader(BytesIO(result))
    ids = [page.indirect_reference.idnum for page in checked.pages]
    assert len(checked.outline) == len(MAPS)
    for i, page in enumerate(checked.pages):
        annotations = [item.get_object() for item in page.get("/Annots", [])]
        assert all(a["/Subtype"] == "/Link" and "/A" not in a for a in annotations)
        targets = [ids.index(a["/Dest"][0].idnum) for a in annotations]
        assert sorted(targets) == ([0] if i else list(range(1, len(MAPS))))
    return result


def build(output: Path) -> None:
    """检查独立图谱入口、交互逻辑、屏宽和 PDF 分页。

    Parameters
    ----------
    output : Path
        仅存放版面诊断与印刷渲染的工作目录。
    """
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise RuntimeError("需要项目指定的解释器")
    if not output.resolve().is_relative_to(ROOT / ".runtime"):
        raise ValueError("请把校验结果写入 .runtime 子目录")
    check_case_snapshot()
    output.mkdir(parents=True, exist_ok=True)
    actual_files = {x.name for x in BOOK.iterdir()}
    if actual_files | {"PaperTrail-Atlas.pdf"} != FILES:
        raise ValueError(f"请复核公开清单 {actual_files ^ FILES}")
    for path in BOOK.iterdir():
        if path.suffix in {".js", ".css", ".html", ".svg"}:
            text = path.read_text("utf8")
            if re.search(
                r"(?i)(?:[cd]:[/\\]|\.env\b|\.sqlite3\b|https?://(?!www\.w3\.org/)"
                r"|api[_-]?key|\.codex|projectsgit|access_token|localhost|127\.0\.0\.1|file://)",
                text,
            ):
                raise ValueError("需复核公开文件 " + path.name)
    errors: list[str] = []
    with sync_playwright() as p:
        kwargs = (
            {} if Path(p.chromium.executable_path).is_file() else {"channel": "msedge"}
        )
        browser = p.chromium.launch(headless=True, **kwargs)
        context = browser.new_context(
            offline=True, viewport={"width": 1440, "height": 1000}
        )
        tab = context.new_page()
        tab.on("pageerror", lambda e: errors.append(str(e)))
        tab.set_default_timeout(3500)
        tab.goto((BOOK / "index.html").as_uri())
        if errors:
            raise ValueError(errors)
        assert tab.evaluate("order") == list(MAPS)
        assert set(tab.evaluate("Object.keys(byId)")) == set(MAPS)
        assert tab.evaluate("current==='panorama'")
        check_whiteboard(tab)
        assert tab.evaluate(
            """byId.panorama.nodes.map(n=>n.target).sort().join('|')===
              order.filter(id=>id!=='panorama').sort().join('|')"""
        )
        assert tab.evaluate(
            """groups.flatMap(([,a,b])=>order.slice(a,b)).join('|')===order.join('|')
            && maps.every(page=>page.nodes.every(node=>!node.target||
                order.includes(node.target)||(node.target.startsWith('lab-')&&
                Object.hasOwn(experiments,node.target.slice(4)))))"""
        )
        assert tab.evaluate(
            """[oral,quiz].every(group=>group.length===18 &&
               group.filter(x=>x.role==='Agent').length===9 &&
               group.filter(x=>x.role==='后端').length===9 &&
               group.every(x=>order.includes(x.map)))"""
        )
        for w in (1440, 1024, 768, 651, 390, 320):
            tab.set_viewport_size({"width": w, "height": 960})
            for view in VIEWS + tuple(f"lesson/{i}" for i in range(1, 15)):
                tab.evaluate(
                    "(id)=>{history.replaceState(null,'','#'+id);navigate()}", view
                )
                if tab.evaluate("document.documentElement.scrollWidth>innerWidth+1"):
                    errors.append(f"横向溢出 {view} {w}")
                if view in MAPS:
                    assert tab.locator(".drawing [data-node]").count() >= 4
                    if not tab.evaluate("""()=>{
                        const m=document.querySelector('.menuItems');
                        const a=m.querySelector('.active').getBoundingClientRect();
                        const b=m.getBoundingClientRect();
                        return a.left>=b.left-1&&a.right<=b.right+1&&
                        a.top>=b.top-1&&a.bottom<=b.bottom+1;
                    }"""):
                        errors.append(f"目录未定位到当前图 {view} {w}")
                    if w == 1440:
                        overflow = tab.evaluate("""Array.from(
                            document.querySelectorAll('.drawing [data-node]')
                        ).flatMap(g=>{
                        const r=g.querySelector('rect.hit').getBBox();
                        return Array.from(g.querySelectorAll('text')).filter(t=>{
                        const b=t.getBBox();return b.x+b.width>r.x+r.width-4
                        }).map(t=>t.textContent)})""")
                        if overflow:
                            errors.append(f"图中文字越界 {view} {overflow}")
                        if tab.evaluate("""[...document.querySelectorAll(
                            '.drawing text')].some(t=>{
                              const b=t.getBBox();
                              return b.x<0 || b.y<0 || b.x+b.width>1120 ||
                                  b.y+b.height>byId[current].height})"""):
                            errors.append(f"画布外文字 {view}")
                if w in (1440, 390) and view in (
                    "gallery",
                    "overview",
                    "code",
                    "context",
                    "parallel",
                    "dispatch",
                    "product",
                    "case",
                    "delivery",
                    "lineage",
                    "roles",
                    "quiz",
                    "lab-trace",
                    "lab-dispatch",
                    "handoff",
                    "scope",
                    "matrix",
                    "triage",
                    "lab-matrix",
                    "access",
                    "impact",
                    "answers",
                    "landscape",
                    "scorecard",
                    "resume",
                    "board",
                    "lab-compare",
                    "lab-resume",
                    "boundary",
                    "picknotes",
                    "checkcell",
                    "flow",
                    "packet",
                    "seven",
                    "runs",
                    "review",
                    "lab-review",
                    "panorama",
                    "lab-picknotes",
                    "lab-checkcell",
                    "lab-archive",
                    "lab-access",
                    "lab-impact",
                    "lab-answers",
                ):
                    tab.screenshot(path=output / f"{view}-{w}.png", full_page=True)
        tab.set_viewport_size({"width": 390, "height": 850})
        tab.locator("#help").click()
        assert tab.locator(".lessonLinks a").count() == 14
        tab.locator("#modalBody .cta").first.click()
        for index, topic in enumerate(tab.evaluate("lessons.map(x=>x.id)"), 1):
            tab.wait_for_function("id=>current===id", arg=topic)
            assert tab.locator(".lessonNo").inner_text() == f"{index} / 14"
            if topic in MAPS:
                assert tab.evaluate("activeNode===-1")
            if index == 6:
                tab.reload()
                assert tab.locator(".lessonNo").inner_text() == "6 / 14"
                tab.locator("#help").click()
                assert tab.locator('#dialog .regular[href="#lesson/6"]').count() == 1
                tab.keyboard.press("Escape")
            if index < 14:
                tab.locator(".lessonHead .cta").click()
        tab.locator(".lessonHead .cta").click()
        tab.wait_for_function(
            "current==='board' && !document.querySelector('.lessonHead')"
        )
        tab.screenshot(path=output / "board-return.png", full_page=True)
        tab.evaluate("history.replaceState(null,'','#gallery');navigate()")
        assert tab.locator(".plate").count() == len(MAPS)
        tab.locator('.quickLesson a[href="#panorama"]').click()
        tab.wait_for_function("current==='panorama'")
        rows = tab.locator("#pathSelect option").count()
        assert rows == 7 and 5 * rows == len(MAPS) - 1
        for row in range(rows):
            tab.locator("#pathSelect").select_option(str(row))
            assert tab.locator("#pathList a").count() == 5
            tab.locator('[data-a="startPath"]').click()
            assert tab.evaluate("activeNode") == row * 5
            tab.locator(".walkRow button").last.click()
            target = tab.evaluate("byId.panorama.nodes[activeNode].target")
            tab.locator("#insight .deeper").click()
            tab.wait_for_function("id=>current===id", arg=target)
            tab.locator(".mapTrail a").click()
            tab.wait_for_function("current==='panorama'")
            assert tab.evaluate("activeNode") == row * 5 + 1
            assert tab.locator("#pathSelect").input_value() == str(row)
        tab.locator('nav [data-tab="gallery"]').click()
        tab.wait_for_function("current==='gallery'")
        assert tab.locator(".plate [tabindex]").count() == 0
        assert set(tab.evaluate("Object.keys(experiments)")) == {
            view[4:] for view in VIEWS if view.startswith("lab-")
        }
        query = tab.locator("#main .finder input")
        query.fill("判断版本")
        tab.locator('.results a[href="#landscape/6"]').click()
        tab.wait_for_function("current==='landscape' && activeNode===5")
        assert "/project impact" in tab.locator("#insight").inner_text()
        tab.reload()
        tab.wait_for_function("current==='landscape' && activeNode===5")
        tab.locator(".mobileCatalog").click()
        tab.locator("#dialog .query input").fill("先读依赖方向")
        tab.locator("#dialog .query input").press("Enter")
        tab.wait_for_function("current==='lab-impact' && step===0")
        tab.locator(".steps button").nth(1).click()
        assert tab.locator(".tagGrid .check").count() == 5
        tab.screenshot(path=output / "impact-case-390.png", full_page=True)
        tab.locator('nav [data-tab="gallery"]').click()
        tab.wait_for_function("current==='gallery'")
        query.fill("<script> </script>")
        assert tab.locator("#main .results a").count() == 0
        tab.locator('#main [data-a="resetSearch"]').click()
        assert query.input_value() == ""
        query.fill("范围实测")
        tab.screenshot(path=output / "find-390.png")
        query.press("Escape")
        assert query.input_value() == ""
        for view, index, target in (
            ("handoff", 2, "retrieval"),
            ("scope", 3, "lab-privacy"),
            ("matrix", 0, "lab-matrix"),
            ("triage", 4, "lab-delivery"),
            ("access", 1, "lab-access"),
            ("impact", 6, "lab-impact"),
            ("answers", 2, "lab-answers"),
            ("landscape", 5, "impact"),
            ("scorecard", 1, "lab-compare"),
            ("resume", 4, "lab-resume"),
            ("board", 6, "lab-answers"),
            ("boundary", 2, "picknotes"),
            ("picknotes", 7, "lab-picknotes"),
            ("checkcell", 1, "lab-checkcell"),
            ("panorama", 29, "landscape"),
            ("panorama", 30, "flow"),
            ("flow", 6, "packet"),
            ("packet", 4, "parallel"),
            ("seven", 4, "runs"),
            ("runs", 6, "review"),
            ("review", 3, "lab-review"),
        ):
            shelf = tab.evaluate(
                "(id)=>groups.findIndex(([,a,b])=>order.slice(a,b).includes(id))", view
            )
            assert shelf >= 0
            tab.locator(f'[data-a="jump"][data-v="{shelf}"]').click()
            assert tab.evaluate("document.activeElement.id") == f"shelf{shelf}"
            tab.locator(f'.plate[href="#{view}"]').click()
            tab.wait_for_function(f"current==='{view}'")
            tab.locator(f'.drawing [data-node="{index}"]').press("Enter")
            tab.locator("#insight .deeper").click()
            tab.wait_for_function(f"current==='{target}'")
            tab.locator('nav [data-tab="gallery"]').click()
            tab.wait_for_function("current==='gallery'")
        tab.locator('[data-a="jump"][data-v="2"]').click()
        assert tab.evaluate("document.activeElement.id") == "shelf2"
        tab.locator('.plate[href="#dispatch"]').click()
        tab.wait_for_function("current==='dispatch'")
        tab.locator('[data-a="walk"]').click()
        assert tab.evaluate("zoom > 2 && activeNode===0")
        tab.locator('.walkRow [data-a="walk"]').last.click()
        assert tab.evaluate("activeNode===1")
        tab.locator('.walkRow [data-a="walk"]').last.press("Enter")
        assert tab.evaluate(
            "activeNode===2 && document.activeElement.dataset.a==='walk'"
        )
        tab.screenshot(path=output / "walk-390.png", full_page=True)
        tab.locator('.pageFoot a[href="#lab-dispatch"]').click()
        tab.wait_for_function("current==='lab-dispatch'")
        assert "修复前" in tab.locator(".demoField").inner_text()
        tab.evaluate("history.replaceState(null,'','#overview');navigate()")
        tab.locator(".mobileCatalog").click()
        assert tab.locator(".catalogRow").count() == len(MAPS)
        tab.locator('.catalogRow[href="#case"]').click()
        tab.wait_for_function(
            "current==='case' && !document.querySelector('dialog').open"
        )
        tab.locator('.pageFoot a[href="#lab-case"]').click()
        tab.wait_for_function("current==='lab-case'")
        tab.locator(".steps button").last.click()
        assert tab.locator("#mean").inner_text() == "+1 个百分点"
        tab.locator('[data-a="seed"][data-v="80"]').click()
        assert tab.locator("#mean").inner_text() == "0 个百分点"
        tab.locator("#seed").press("ArrowLeft")
        assert tab.evaluate("step") == 5
        assert tab.locator("#mean").inner_text() == "−0.33 个百分点"
        tab.locator('[data-a="seed"][data-v="83"]').click()
        tab.screenshot(path=output / "lab-case-390.png", full_page=True)
        tab.evaluate("history.replaceState(null,'','#overview');navigate()")
        tab.locator('[data-a="plus"]').click()
        assert tab.locator(".scaleTools .num").inner_text() == "135%"
        tab.locator('[data-a="full"]').click()
        tab.locator('[data-a="list"]').click()
        tab.locator('[data-a="locate"]').nth(3).click()
        assert "状态路由" in tab.locator("#insight").inner_text()
        tab.keyboard.press("Escape")
        assert tab.locator(".panel.full").count() == 0
        tab.locator('[data-a="read"]').click()
        tab.reload()
        assert "已学完" in tab.locator("#mark").inner_text()
        for exp, n in (
            ("trace", 12),
            ("case", 6),
            ("evidence", 5),
            ("privacy", 5),
            ("budget", 5),
            ("dispatch", 5),
            ("delivery", 5),
            ("lineage", 5),
            ("matrix", 6),
            ("roles", 5),
            ("access", 6),
            ("impact", 6),
            ("answers", 5),
            ("compare", 5),
            ("resume", 5),
            ("picknotes", 5),
            ("archive", 5),
            ("review", 5),
            ("checkcell", 5),
        ):
            tab.evaluate(
                "(id)=>{history.replaceState(null,'','#lab-'+id);navigate()}", exp
            )
            assert tab.locator(".steps button").count() == n
            for j in range(n):
                tab.locator(".steps button").nth(j).click()
                assert tab.evaluate("step") == j
                if exp == "impact":
                    pending = (0, 5, 4, 3, 0, 6)[j]
                    assert tab.locator(".tagGrid .check").count() == pending
                if exp == "access" and j == 2:
                    assert "7 / 24" in tab.locator(".demoField").inner_text()
                if exp == "answers" and j == 2:
                    assert "6 / 9" in tab.locator(".demoField").inner_text()
                if exp == "trace" and j in {3, 4}:
                    detail = tab.locator(".demoField blockquote").inner_text()
                    assert ("12" in detail) == (j == 4)
                if exp == "matrix" and j == 5:
                    last = tab.locator(".demoField").inner_text()
                    assert "40 轮" in last and "16 格" in last
                if exp == "picknotes" and j == 0:
                    pick = tab.locator('.picking input[name="note"]')
                    confirm = tab.locator('[data-a="checkPicks"]')
                    result = tab.locator("#pickResult")
                    assert confirm.is_disabled()
                    pick.nth(0).check()
                    confirm.click()
                    assert "遗漏了露天" in result.inner_text()
                    pick.nth(0).uncheck()
                    pick.nth(2).check()
                    pick.nth(0).check()
                    confirm.click()
                    assert (
                        "3,1" in result.inner_text() and "齐了" in result.inner_text()
                    )
                    pick.nth(1).check()
                    confirm.click()
                    assert "可以省去" in result.inner_text()
                    tab.locator("#changed").check()
                    confirm.click()
                    assert "整批拦截" in result.inner_text()
                    tab.locator('[data-a="clearPicks"]').click()
                    assert confirm.is_disabled() and not result.inner_text()
                if exp == "review" and j == 0:
                    options = tab.locator('input[name="reviewCase"]')
                    assert options.count() == 3
                    verdict = tab.locator("#reviewResult")
                    for index, answer in enumerate(("no", "yes", "yes")):
                        options.nth(index).check()
                        assert not verdict.inner_text()
                        for value in ("yes", "no"):
                            tab.locator(
                                f'[data-a="predictReview"][data-v="{value}"]'
                            ).click()
                            body = verdict.inner_text()
                            assert ("判断正确" in body) == (value == answer)
                            assert ("0 条" if answer == "no" else "1 条") in body
                    tab.screenshot(path=output / "review-guess.png", full_page=True)
                if exp == "archive" and j == 0:
                    complete = tab.locator("#archivedTurn")
                    changed = tab.locator("#changedSource")
                    decision = tab.locator("#archiveResult")
                    assert "允许回读" in decision.inner_text()
                    changed.check()
                    assert "来源已失效" in decision.inner_text()
                    complete.uncheck()
                    assert "无法核验完整来源" in decision.inner_text()
                    changed.uncheck()
                    assert "无法核验完整来源" in decision.inner_text()
                    complete.check()
                    assert "允许回读" in decision.inner_text()
                if exp == "checkcell" and j == 0:
                    cues = tab.locator('[data-a="chooseCue"]')
                    cues.first.press("Enter")
                    assert "模型 A 取 7" in tab.locator("#cueResult").inner_text()
                    cues.last.press("Space")
                    assert "模型 B 取 42" in tab.locator("#cueResult").inner_text()
                if tab.evaluate("document.documentElement.scrollWidth>innerWidth+1"):
                    errors.append(f"案例文字越界 {exp} 第 {j + 1} 步")
        tab.keyboard.press("ArrowLeft")
        assert tab.evaluate(
            "step===3 && document.activeElement.matches('.stage .tileTitle')"
        )
        switch = tab.locator("#labSelect")
        assert switch.is_visible() and switch.locator("option").count() == 19
        switch.select_option("picknotes")
        tab.wait_for_function("current==='lab-picknotes' && step===0")
        assert tab.locator('[data-a="checkPicks"]').is_disabled()
        assert tab.locator(".picking").bounding_box()["y"] < 830
        tab.locator('[name="note"]').last.check()
        tab.locator('[name="note"]').first.check()
        tab.keyboard.press("Tab")
        tab.locator(".steps button").nth(3).click()
        assert "3,1" in tab.locator(".choicePreview").inner_text()
        tab.locator("#changed").check()
        tab.locator('[data-a="checkPicks"]').click()
        assert "整批拦截" in tab.locator("#pickResult").inner_text()
        tab.reload()
        assert tab.locator('[data-a="checkPicks"]').is_disabled()
        tab.evaluate("history.replaceState(null,'','#drill');navigate()")
        tab.locator('[data-a="startTimer"]').click()
        tab.locator('[data-a="markOral"]').click()
        assert "已练习" in tab.locator('[data-a="markOral"]').inner_text()
        tab.locator('.picker [data-v="17"]').click()
        tab.reload()
        assert tab.evaluate("state.oralId") == 17
        tab.locator('.deck [data-a="pick"]').first.press("Enter")
        assert tab.evaluate("document.activeElement.matches('.deck .tileTitle')")
        tab.evaluate("history.replaceState(null,'','#quiz');navigate()")
        answers = tab.evaluate("quiz.map(q=>q.answer)")
        assert len(answers) == 18
        for i, answer in enumerate(answers):
            tab.locator(f'.picker [data-v="{i}"]').click()
            tab.locator(".choices button").nth(answer).click()
            assert "答对了" in tab.locator(".feedback").inner_text()
        tab.reload()
        assert tab.evaluate("state.quizId") == 17
        assert "答对 18" in tab.locator(".deck aside").inner_text()
        tab.locator('[data-a="clearAsk"]').click()
        tab.locator('[data-a="clearYes"]').click()
        assert "已答 0" in tab.locator(".deck aside").inner_text()
        tab.evaluate("history.replaceState(null,'','#overview');navigate()")
        tab.emulate_media(media="print")
        tab.evaluate("makeBook()")
        tab.evaluate("document.fonts.ready")
        tab.evaluate("document.title='PaperTrail · 项目总图与双岗专题'")
        content = tab.pdf(print_background=True, prefer_css_page_size=True, tagged=True)
        content = link_atlas(tab, content)
        pdf = PdfReader(BytesIO(content))
        if len(pdf.pages) != len(MAPS):
            errors.append(f"实际页数 {len(pdf.pages)}")
        cover = pdf.pages[0].extract_text().replace(" ", "")
        assert "七条主线" in cover and "材料去向" in cover
        for index, title in enumerate(
            ("数据全程", "模型输入", "七类记忆", "实验更正", "复核对照"), start=31
        ):
            assert title in pdf.pages[index].extract_text().replace(" ", "")
        for page in pdf.pages:
            text = page.extract_text()
            if "PaperTrail" not in text or len(text) < 80:
                errors.append("PDF 正文缺失")
        destination = output / "render.pdf"
        destination.write_bytes(content)
        browser.close()
    subprocess.run(
        [
            "pdftoppm",
            "-scale-to",
            "980",
            "-png",
            str(destination),
            str(output / "page"),
        ],
        check=True,
    )
    if errors:
        raise RuntimeError(errors)
    (BOOK / "PaperTrail-Atlas.pdf").write_bytes(content)
    count = len(MAPS)
    labs = sum(view.startswith("lab-") for view in VIEWS)
    print(
        f"{count} 张图、图墙、{labs} 组回放、双组各 18 题、"
        f"6 种屏宽、{count} 页打印版通过。"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa-dir", type=Path, default=ROOT / ".runtime/atlas-qa")
    build(parser.parse_args().qa_dir)
