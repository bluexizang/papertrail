"""验证独立科研进程共享限流与单连接，不发起外网请求。"""

from __future__ import annotations

import asyncio
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from papertrail.config import PYTHON, ROOT, Settings
from papertrail.scholarly import ScholarlySearch


class SharedScholarlyRateTests(unittest.IsolatedAsyncioTestCase):
    """测试真实SQLite锁，论文缓存仍各自隔离。"""

    async def test_different_libraries_share_one_provider_connection(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as temporary:
            root = Path(temporary)
            with patch.dict(
                os.environ, {"PAPERTRAIL_SCHOLARLY_RATE_DIR": str(root / "rate")}
            ):
                first = ScholarlySearch(Settings(data_dir=root / "first"))
                second = ScholarlySearch(Settings(data_dir=root / "second"))
            active, maximum = 0, 0

            async def request(searcher: ScholarlySearch) -> None:
                nonlocal active, maximum
                async with searcher._provider_slot("arxiv", 0.05):
                    active += 1
                    maximum = max(maximum, active)
                    await asyncio.sleep(0.03)
                    active -= 1

            await asyncio.gather(request(first), request(second), request(first))
            self.assertEqual(maximum, 1)
            self.assertNotEqual(first.database, second.database)
            self.assertEqual(first.rate_database, second.rate_database)

    async def test_cancellation_releases_shared_connection(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as temporary:
            root = Path(temporary)
            with patch.dict(
                os.environ, {"PAPERTRAIL_SCHOLARLY_RATE_DIR": str(root / "rate")}
            ):
                searcher = ScholarlySearch(Settings(data_dir=root / "first"))
            entered = asyncio.Event()

            async def cancelled_request() -> None:
                async with searcher._provider_slot("arxiv", 0.01):
                    entered.set()
                    await asyncio.sleep(100)

            task = asyncio.create_task(cancelled_request())
            await entered.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

            async def next_request() -> None:
                async with searcher._provider_slot("arxiv", 0.01):
                    pass

            await asyncio.wait_for(next_request(), timeout=1)

    async def test_actual_processes_do_not_overlap_provider_slots(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as temporary:
            root = Path(temporary)
            environment = {
                **os.environ,
                "PAPERTRAIL_SCHOLARLY_RATE_DIR": str(root / "rate"),
            }
            code = (
                "import asyncio,os,site,sys;from pathlib import Path;"
                "site.addsitedir(str(Path.cwd()/'.runtime/site-packages'));"
                "from papertrail.scholarly import ScholarlySearch;"
                "from papertrail.config import Settings;"
                "exec('async def main():\\n "
                "s=ScholarlySearch(Settings("
                "data_dir=Path(sys.argv[1])/str(os.getpid())))\\n "
                "async with s._provider_slot(\"arxiv\",0.05):\\n "
                " await asyncio.sleep(0.03)');"
                "asyncio.run(main())"
            )
            processes = [
                await asyncio.create_subprocess_exec(
                    str(PYTHON),
                    "-c",
                    code,
                    str(root),
                    cwd=str(ROOT),
                    env=environment,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                for _ in range(3)
            ]
            for process in processes:
                _, errors = await process.communicate()
                self.assertEqual(process.returncode, 0, errors.decode(errors="replace"))
            with closing(sqlite3.connect(root / "rate/clock.sqlite3")) as connection:
                rows = connection.execute(
                    "SELECT pid,started,finished FROM request_slots ORDER BY started"
                ).fetchall()
            self.assertEqual(len({row[0] for row in rows}), 3)
            for previous, current in zip(rows, rows[1:]):
                self.assertLessEqual(previous[2], current[1])
                self.assertGreaterEqual(current[1] - previous[1], 0.045)
