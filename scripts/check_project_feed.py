"""在临时项目和本地 HTTP 服务中检查两期合成 Atom 摘要与重启去重。"""

from __future__ import annotations

import http.client
import json
import site
import socket
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
site.addsitedir(str(ROOT / ".runtime" / "site-packages"))

from papertrail import project_feed as feed  # noqa: E402
from papertrail.project_commands import project_command  # noqa: E402
from papertrail.project_lookup import lookup  # noqa: E402
from papertrail.projects import ProjectStore  # noqa: E402

THREAD = "PT_PRIVATE_THREAD"
TOPIC = "spectral masking"
PHRASE = "reduces accuracy"
MATCH = "Spectral masking reduces accuracy on held-out scenes."


def atom(second: bool = True) -> bytes:
    """生成两期合成源，首期包含分句干扰、错误来源与错误分类。"""

    def entry(
        n: int, abstract: str, category: str = "cs.LG", host: str = "arxiv.org"
    ) -> str:
        return (
            f"<entry><id>http://{host}/abs/2401.1234{n}v1</id>"
            f'<category term="{category}"/><title>Example {n}</title>'
            f"<summary>{abstract}</summary></entry>"
        )

    entries = (
        entry(1, "Unrelated paper.")
        + entry(2, "Spectral masking is popular. Noise reduces accuracy.")
        + entry(3, MATCH, "cs.CV")
        + entry(4, MATCH, host="example.invalid")
    )
    if second:
        entries += entry(5, MATCH) * 2
    return ('<feed xmlns="http://www.w3.org/2005/Atom">' + entries + "</feed>").encode()


@dataclass
class Source:
    """记录收到的请求，用事件闸门控制响应时间。"""

    now: float = 10000
    status: int = 200
    body: bytes = field(default_factory=atom)
    requests: list[dict[str, Any]] = field(default_factory=list)
    entered: Event = field(default_factory=Event)
    release: Event = field(default_factory=Event)

    def __post_init__(self) -> None:
        self.release.set()


@contextmanager
def loopback() -> Iterator[Source]:
    """只放行本次监听的 IPv4 回环地址，真实收发 HTTP 报文。"""
    source = Source()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            source.requests.append(
                dict(time=source.now, path=self.path, headers=dict(self.headers))
            )
            source.entered.set()
            if not source.release.wait(8):
                self.send_error(500)
                return
            self.send_response(source.status)
            self.send_header("Content-Type", "application/atom+xml")
            self.send_header("Content-Length", str(len(source.body)))
            if source.status == 302:
                self.send_header("Location", "/never")
            self.end_headers()
            self.wfile.write(source.body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        host, port = server.server_address
        connect = socket.create_connection

        def guarded(
            address: tuple[str, int], *args: Any, **kwargs: Any
        ) -> socket.socket:
            if address != (host, port):
                raise AssertionError("意外连接目的地")
            return connect(address, *args, **kwargs)

        worker = Thread(target=server.serve_forever, args=(0.03,), daemon=True)
        worker.start()
        try:
            with (
                TemporaryDirectory() as rate,
                patch.object(feed, "_rate_directory", lambda: Path(rate)),
                patch.object(socket, "create_connection", guarded),
                patch.object(
                    feed,
                    "_connection",
                    lambda: http.client.HTTPConnection(host, port, timeout=5),
                ),
                patch.object(feed, "_now", lambda: source.now),
            ):
                yield source
        finally:
            source.release.set()
            server.shutdown()
            worker.join()


def prepare(store: ProjectStore, budget: int = 3) -> tuple[str, str, str, str]:
    """经正式项目命令生成一次性预览，不启动检查。"""
    project = store.create("PT_PRIVATE_PROJECT", thread_id=THREAD)["id"]
    q = store.add(project, "question", "PT_PRIVATE_QUESTION", THREAD)["id"]
    claim = store.add(project, "decision", "PT_PRIVATE_CLAIM", THREAD)["id"]
    lookup(store, THREAD, f"watch {q} 方法 {TOPIC}", None)
    preview = project_command(
        store, THREAD, f'feed {q} {claim} cs.LG 60 {budget} "{PHRASE}"'
    )
    assert "未联网" not in preview and "问题正文、判断和匹配词不发送" in preview
    return project, q, claim, preview.splitlines()[-1].removeprefix("/project ")


def check() -> dict[str, Any]:
    """验证两期摘要、重启后重复、授权次数与回环请求内容。"""
    with TemporaryDirectory() as root, loopback() as src:

        class ClockStop(Event):
            def wait(self, timeout: float | None = None) -> bool:
                assert timeout is not None
                src.now += timeout
                return self.is_set()

        path = Path(root) / "projects.sqlite3"
        store = ProjectStore(path)
        project, q, claim, save = prepare(store)
        assert "已授权，未联网" in project_command(store, THREAD, save)
        assert not src.requests
        src.body = atom(False)
        stream = feed.run_feed(store, THREAD, q, ClockStop())
        first = next(stream)
        assert "新增提醒 0" in first
        src.body = atom()
        second = next(stream)
        assert "新增提醒 1" in second and MATCH in second and "2401.12345v1" in second
        stream.close()
        reopened = ProjectStore(path)
        last = list(feed.run_feed(reopened, THREAD, q, ClockStop()))
        assert len(last) == 2 and "新增提醒 0" in last[0] and "用尽" in last[1]
        status = project_command(reopened, THREAD, "feed-status " + q)
        assert "3/3" in status and status.count(MATCH) == 1
        with reopened._transaction() as db:
            assert ProjectStore._latest(db, project, claim)["version"] == 1
        assert [r["time"] for r in src.requests] == [10000, 10060, 10120]
        assert all(
            r["path"] == "/api/query?search_query=cat%3Acs.LG&max_results=50"
            "&sortBy=submittedDate&sortOrder=descending"
            for r in src.requests
        )
        wire = json.dumps(src.requests).lower()
        assert not any(
            x.lower() in wire for x in ("PT_PRIVATE", project, q, claim, PHRASE, TOPIC)
        )
        project_command(reopened, THREAD, "feed-stop " + q)
        try:
            next(feed.run_feed(reopened, THREAD, q, Event()))
        except ValueError:
            pass
        else:
            raise AssertionError("停订后仍可检查")
        assert len(src.requests) == 3
        return dict(
            source="synthetic IPv4 loopback HTTP",
            clock="controlled",
            requests=src.requests,
            results=[first, second, *last],
            status=status,
            stop_rejected=True,
            private_terms_sent=False,
        )


if __name__ == "__main__":
    result = check()
    output = ROOT / ".runtime" / "project_feed_20261227.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(output)
