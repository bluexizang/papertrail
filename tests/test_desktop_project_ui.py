"""在临时项目中通过 Chromium 验证桌面页面，不启动服务或访问外网。"""

from __future__ import annotations

import hashlib
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

from starlette.testclient import TestClient

from papertrail.config import ROOT, Settings
from papertrail.project_commands import project_command
from papertrail.projects import ProjectStore
from papertrail.web import create_app
from tests.helpers import write_fixture_pdf

try:
    from playwright.sync_api import Route, sync_playwright
except ImportError:
    sync_playwright = None


@unittest.skipUnless(sync_playwright, "需要本机 Playwright")
class DesktopProjectPageTests(unittest.TestCase):
    """使用真实静态资源和临时本地请求，隔离个人数据。"""

    def test_open_refresh_page_and_switch(self) -> None:
        """验证按需读取、纯文本、窄屏分页和切换会话清空。"""
        temp = tempfile.TemporaryDirectory(dir=ROOT / ".runtime")
        self.addCleanup(temp.cleanup)
        settings = Settings(data_dir=Path(temp.name))
        client = TestClient(create_app(settings))
        self.addCleanup(client.close)
        store = ProjectStore(settings.data_dir / "projects.sqlite3")
        project_command(store, "alpha", "create 测试项目")
        for index in range(41):
            project_command(store, "alpha", f"add 问题 研究问题 {index}")
        requests: list[str] = []

        def offline(route: Route) -> None:
            """仅将本机页面请求交给测试应用。"""
            url = urlsplit(route.request.url)
            marking = (
                url.path.endswith("/project/learning")
                and route.request.method == "POST"
            )
            if url.netloc != "testserver" or (
                route.request.method != "GET" and not marking
            ):
                route.abort()
                return
            if url.path.endswith("/project"):
                requests.append(route.request.url)
            response = client.request(
                route.request.method,
                route.request.url,
                headers=route.request.headers,
                content=route.request.post_data_buffer,
            )
            route.fulfill(
                status=response.status_code,
                body=response.content,
                content_type=response.headers.get("content-type", "text/plain"),
            )

        with sync_playwright() as playwright:
            if not Path(playwright.chromium.executable_path).exists():
                self.skipTest("本机未安装 Chromium")
            browser = playwright.chromium.launch()
            page = browser.new_page()
            page.route("**/*", offline)
            page.set_default_timeout(4000)
            page.goto("http://testserver/", wait_until="networkidle")
            self.assertFalse(requests)
            page.evaluate("state.thread = 'alpha'")
            button = page.locator("#project-open")
            button.click()
            panel = page.locator("#project-panel")
            panel.get_by_text("研究问题 40", exact=True).first.wait_for()
            self.assertEqual(panel.locator("details").count(), 40)
            panel.get_by_text("下一页").click()
            panel.get_by_text("研究问题 0", exact=True).first.wait_for()
            self.assertEqual(panel.locator("details").count(), 1)
            project_command(store, "alpha", "add 发现 <img src=x> " + "A" * 200)
            panel.get_by_text("上一页").click()
            panel.locator("summary").first.click()
            self.assertIn("<img src=x>", panel.locator("pre").first.inner_text())
            self.assertFalse(panel.locator("img").count())
            self.assertIn("/project history", panel.locator("code").first.inner_text())
            page.set_viewport_size({"width": 360, "height": 640})
            self.assertTrue(
                panel.locator("section").evaluate("e => e.scrollWidth <= e.clientWidth")
            )
            panel.get_by_role("button", name="学习路线").click()
            panel.get_by_text("自评已掌握 0 / 42").wait_for()
            self.assertEqual(panel.locator("article").count(), 10)
            first = panel.locator("article").first
            first.locator("summary").click()
            first.get_by_role("button", name="已掌握").click()
            panel.get_by_text("自评已掌握 1 / 42").wait_for()
            self.assertIn("自评已掌握 1/42", project_command(store, "alpha", "learn"))
            self.assertTrue(
                panel.locator("section").evaluate("e => e.scrollWidth <= e.clientWidth")
            )
            panel.get_by_role("button", name="返回记录").click()
            panel.get_by_text("研究问题 40", exact=True).first.wait_for()
            page.evaluate("state.thread = 'beta'")
            panel.wait_for(state="hidden")
            page.wait_for_function(
                "!document.querySelector('#project-panel').childElementCount"
            )
            page.set_viewport_size({"width": 1280, "height": 780})
            button.click()
            panel.get_by_text("当前会话未绑定项目", exact=False).wait_for()
            project_command(store, "beta", "create 新项目")
            panel.get_by_role("button", name="刷新").click()
            panel.get_by_text("新项目", exact=True).wait_for()
            self.assertNotIn("研究问题 40", panel.inner_text())
            project = store.current("beta")
            assert project is not None
            folder = settings.data_dir / "papers"
            folder.mkdir(exist_ok=True)
            fixture = settings.data_dir / "fixture.pdf"
            write_fixture_pdf(fixture, ["Equation (1): y = x + 1", "Figure 2"])
            paper = hashlib.sha256(fixture.read_bytes()).hexdigest()
            pdf = folder / f"{paper}.pdf"
            pdf.write_bytes(fixture.read_bytes())
            with closing(sqlite3.connect(settings.data_dir / "library.sqlite3")) as db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS papers("
                    "paper_id, title, filename, page_count, parser_version)"
                )
                db.execute(
                    "INSERT INTO papers VALUES (?, 'fixture', ?, 2, 'test')",
                    (paper, pdf.name),
                )
                db.commit()
            saved = store.save_snapshot(
                project["id"],
                "beta",
                "finding",
                "待核验发现",
                {
                    "scope_id": "s",
                    "payload": {"example": True},
                    "turn_id": "t",
                    "tool_call_id": "c",
                    "index": 1,
                    "evidence": [
                        {
                            "paper_id": "paper",
                            "chunk_id": "c1",
                            "text": "<svg>原文",
                            "sha256": hashlib.sha256("<svg>原文".encode()).hexdigest(),
                        },
                        {
                            "chunk_id": "figure",
                            "paper_id": paper,
                            "locator_only": True,
                            "page": 2,
                            "region": [0.6, 0.4, 0.9, 0.7],
                        },
                    ],
                },
            )
            panel.get_by_role("button", name="刷新").click()
            panel.locator("summary").first.click()
            self.assertFalse(any("source=" in url for url in requests))
            panel.get_by_text("查看首版摘录").click()
            panel.get_by_text("<svg>原文", exact=True).wait_for()
            self.assertFalse(panel.locator("svg").count())
            self.assertFalse(any("compare=" in url for url in requests))
            with closing(sqlite3.connect(settings.data_dir / "library.sqlite3")) as db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS passages(chunk_id,paper_id,page,text)"
                )
                db.execute(
                    "INSERT INTO passages(chunk_id,paper_id,page,text) "
                    "VALUES ('c1','paper',8,'<svg>新文')"
                )
                db.commit()
                panel.get_by_text("对照本机段落").click()
                panel.get_by_text("索引文字已变化", exact=False).wait_for()
                self.assertEqual(
                    panel.locator("mark").all_text_contents(), ["原", "新"]
                )
                self.assertFalse(panel.locator("svg").count())
                db.execute("UPDATE passages SET text='<svg>原文' WHERE chunk_id='c1'")
                db.commit()
                panel.get_by_text("重新核对").click()
                panel.get_by_text("索引文字一致", exact=False).wait_for()
                self.assertFalse(panel.locator("mark").count())
            self.assertFalse(any("preview=" in url for url in requests))
            url = f"/api/sessions/alpha/project?source={saved['id']}&preview=1"
            headers = {"X-PaperTrail-Client": "1"}
            self.assertEqual(client.get(url, headers=headers).status_code, 404)
            self.assertEqual(client.get(url.replace("alpha", "beta")).status_code, 403)
            preview = panel.get_by_text("查看 PDF 第 2 页")
            preview.click()
            sheet = panel.locator(".project-sheet img")
            sheet.wait_for()
            self.assertEqual(sheet.evaluate("e => e.naturalHeight"), 2000)
            panel.get_by_text("放大", exact=True).click()
            self.assertEqual(panel.locator("output").inner_text(), "150%")
            panel.get_by_text("定位选区").click()
            self.assertGreater(
                panel.locator(".project-scroll").evaluate("e => e.scrollLeft"), 0
            )
            panel.get_by_role("button", name="适宽").click()
            self.assertEqual(panel.locator("output").inner_text(), "100%")
            panel.get_by_text("框选放大").click()
            panel.locator(".project-scroll").scroll_into_view_if_needed()
            bounds = panel.locator(".project-scroll").bounding_box()
            assert bounds is not None
            x, y = bounds["x"], bounds["y"]
            page.mouse.move(x + 200, y + 110)
            page.mouse.down()
            page.mouse.move(x + 90, y + 40, steps=5)
            page.mouse.up()
            panel.get_by_text("临时选区", exact=False).wait_for()
            self.assertEqual(panel.locator("output").inner_text(), "400%")
            panel.get_by_role("button", name="适宽").click()
            self.assertEqual(
                panel.locator(".project-scroll").evaluate("e => e.scrollTop"), 0
            )
            panel.get_by_text("框选放大").click()
            panel.get_by_text("取消框选").click()
            self.assertEqual(sum("preview=" in url for url in requests), 1)
            panel.get_by_text("收起原页").click()
            self.assertFalse(sheet.count())
            pdf.write_bytes(b"changed")
            preview.click()
            panel.get_by_text("PDF 与入库文件不符", exact=False).wait_for()
            self.assertFalse(sheet.count())
            panel.get_by_text("收起摘录").click()
            self.assertNotIn("<svg>原文", panel.inner_text())
            page.keyboard.press("Escape")
            panel.wait_for(state="hidden")
            browser.close()
