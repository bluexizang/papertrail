"""在 Windows 原生窗口中运行工作台，提供本地文件夹选择能力。"""

from __future__ import annotations

import threading
import time
from typing import Any

import httpx

from papertrail.config import ROOT, Settings


class DesktopApi:
    """仅向本地应用提供系统文件夹选择器，不暴露任意文件读写。"""

    def __init__(self) -> None:
        self._window: Any = None

    def choose_folder(self) -> str | None:
        """打开原生选择器，返回用户选定的文件夹或取消。"""
        import webview

        selected = self._window.create_file_dialog(webview.FileDialog.FOLDER)
        return str(selected[0]) if selected else None

    def choose_files(self) -> list[str]:
        """通过原生选择器多选最多 50 份 PDF、Markdown 或 TXT。

        Returns
        -------
        list[str]
            已验证的文件路径；取消时返回空列表。
        """
        import webview

        from papertrail.uploads import validated_files

        selected = self._window.create_file_dialog(
            webview.FileDialog.OPEN,
            allow_multiple=True,
            file_types=("论文与笔记 (*.pdf;*.md;*.txt)",),
        )
        if not selected:
            return []
        return [str(path) for path in validated_files(list(selected))]


def launch_desktop(settings: Settings, port: int = 8765) -> None:
    """启动独立原生窗口与本地服务，关闭时清理自身拥有的服务。

    Parameters
    ----------
    settings : Settings
        与网页和 CLI 共用的本地库及云端配置。
    port : int
        只监听回环地址的服务端口。
    """
    import uvicorn
    import webview

    from papertrail.web import create_app

    if not 1024 <= port <= 65535:
        raise ValueError("端口必须为 1024 到 65535。")
    url = f"http://127.0.0.1:{port}"
    server = None
    worker = None
    try:
        response = httpx.get(url + "/api/health", timeout=1)
        healthy = (
            response.status_code == 200 and response.json().get("app") == "papertrail"
        )
    except (httpx.HTTPError, ValueError):
        healthy = False
    if not healthy:
        server = uvicorn.Server(
            uvicorn.Config(
                create_app(settings), host="127.0.0.1", port=port, log_level="warning"
            )
        )
        worker = threading.Thread(target=server.run, daemon=True)
        worker.start()
        for _ in range(200):
            if server.started:
                break
            if not worker.is_alive():
                raise RuntimeError("本地服务未能启动，请检查端口是否已被占用。")
            time.sleep(0.1)
        else:
            server.should_exit = True
            raise RuntimeError("本地服务启动超时。")
    bridge = DesktopApi()
    webview.settings["ALLOW_DOWNLOADS"] = True
    webview.settings["ALLOW_FILE_URLS"] = False
    bridge._window = webview.create_window(
        "PaperTrail｜证据驱动的科研文献研究助手",
        url,
        js_api=bridge,
        width=1440,
        height=960,
        min_size=(980, 680),
        background_color="#f5f6f2",
        text_select=True,
        zoomable=True,
    )
    try:
        webview.start(
            gui="edgechromium",
            debug=False,
            storage_path=str(ROOT / ".runtime" / "desktop-profile"),
        )
    finally:
        if server:
            server.should_exit = True
            if worker:
                worker.join(timeout=120)
