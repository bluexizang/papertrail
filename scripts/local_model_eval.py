"""仅在 Windows 本机运行指定已安装模型，供可复核的离线短答实验使用。"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import tempfile
import time
from http.client import HTTPConnection
from pathlib import Path
from typing import Any

MODEL = "deepseek-v4-9b-heretic:q4_k_m"
MANIFEST = "40e613414bdb4bffeb7bdccd5d348e81ed08a3a96e17c9d0e0c866d04db7f01d"
OPTIONS = {"num_ctx": 4096, "temperature": 0.0, "seed": 20261227}
HOST = "127.0.0.1"
Row = dict[str, Any]


def installed(root: Path) -> Row:
    """校验安装清单及全部本地文件，拒绝缺失、替换或云端模型。"""
    manifest = root / "manifests/registry.ollama.ai/library" / MODEL.replace(":", "/")
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("本机清单已变更，停止实验。")
    data = json.loads(raw)
    for layer in data["layers"] + [data["config"]]:
        path = root / "blobs" / layer["digest"].replace(":", "-")
        if path.stat().st_size != layer["size"]:
            raise ValueError("本地模型文件大小不符。")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(block)
        if "sha256:" + digest.hexdigest() != layer["digest"]:
            raise ValueError("本地模型文件校验失败。")
    return json.loads(path.read_bytes())


def _process(executable: Path, root: Path, home: Path, port: int) -> tuple[Any, int]:
    """先挂起并纳入专属作业对象，再恢复本机服务，确保子进程随句柄释放。"""
    import win32job as job
    import win32process as proc

    allowed = {
        "SYSTEMROOT",
        "PATH",
        "TEMP",
        "TMP",
        "WINDIR",
        "SYSTEMDRIVE",
        "LOCALAPPDATA",
        "PROGRAMDATA",
        "COMSPEC",
        "PATHEXT",
        "PROGRAMFILES",
    }
    env = {k: v for k, v in os.environ.items() if k.upper() in allowed}
    env.update(
        HOME=str(home),
        USERPROFILE=str(home),
        OLLAMA_HOST=f"{HOST}:{port}",
        OLLAMA_MODELS=str(root),
        OLLAMA_NO_CLOUD="1",
        OLLAMA_NOPRUNE="1",
        OLLAMA_NUM_PARALLEL="1",
        OLLAMA_MAX_LOADED_MODELS="1",
        OLLAMA_CONTEXT_LENGTH=str(OPTIONS["num_ctx"]),
        OLLAMA_KEEP_ALIVE="90s",
        NO_PROXY="127.0.0.1,localhost",
    )
    handle = job.CreateJobObject(None, f"pt-eval-{os.getpid()}-{port}")
    try:
        config = job.QueryInformationJobObject(
            handle, job.JobObjectExtendedLimitInformation
        )
        config["BasicLimitInformation"]["LimitFlags"] |= (
            job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )
        job.SetInformationJobObject(
            handle, job.JobObjectExtendedLimitInformation, config
        )
        process, thread, pid, _ = proc.CreateProcess(
            str(executable),
            subprocess.list2cmdline([str(executable), "serve"]),
            None,
            None,
            False,
            proc.CREATE_NO_WINDOW
            | proc.CREATE_SUSPENDED
            | proc.CREATE_UNICODE_ENVIRONMENT,
            env,
            str(home),
            proc.STARTUPINFO(),
        )
        try:
            job.AssignProcessToJobObject(handle, process)
            proc.ResumeThread(thread)
        except BaseException:
            proc.TerminateProcess(process, 1)
            raise
        finally:
            thread.Close()
            process.Close()
        return handle, pid
    except BaseException:
        handle.Close()
        raise


class LocalModel:
    """在仅对本机开放的新进程中串行生成短答，不复用用户的服务。"""

    def __init__(self) -> None:
        self.identity: Row = {}
        self._handle: Any = None
        self._home: tempfile.TemporaryDirectory[str] | None = None
        self._port = 0
        self._pid = 0

    def _request(self, path: str, body: Row | None = None) -> Row:
        """不经过代理或重定向，且只与本次启动的进程通信。"""
        import psutil

        listeners = psutil.Process(self._pid).net_connections(kind="tcp")
        if not any(
            c.laddr == (HOST, self._port) and c.status == psutil.CONN_LISTEN
            for c in listeners
        ):
            raise ConnectionRefusedError("本地进程尚未监听指定端口。")
        conn = HTTPConnection(HOST, self._port, timeout=240 if body else 20)
        try:
            encoded = json.dumps(body, ensure_ascii=False).encode() if body else None
            conn.request(
                "POST" if body else "GET",
                "/api/" + path,
                encoded,
                {"Content-Type": "application/json"},
            )
            response = conn.getresponse()
            raw = response.read(2_000_001)
            if response.status != 200 or len(raw) > 2_000_000:
                raise RuntimeError(
                    f"本机接口 {path} 异常 {response.status}，{raw[:250]!r}"
                )
            row = json.loads(raw)
            if not isinstance(row, dict) or "error" in row:
                raise ValueError("服务返回错误或非对象。")
            return row
        finally:
            conn.close()

    def __enter__(self) -> LocalModel:
        """校验权重，在随机回环端口启动，固定模型和调用参数。"""
        if self._handle is not None:
            raise RuntimeError("模型会话已启动。")
        root = Path(
            os.environ.get("OLLAMA_MODELS", Path.home() / ".ollama/models")
        ).resolve()
        config = installed(root)
        exe = Path(os.environ["LOCALAPPDATA"]) / "Programs/Ollama/ollama.exe"
        with socket.socket() as listener:
            listener.bind((HOST, 0))
            self._port = listener.getsockname()[1]
        self._home = tempfile.TemporaryDirectory(prefix="pt-ollama-")
        try:
            self._handle, self._pid = _process(
                exe, root, Path(self._home.name), self._port
            )
            deadline = time.monotonic() + 30
            while True:
                try:
                    version = self._request("version")["version"]
                    break
                except (ConnectionError, TimeoutError):
                    if time.monotonic() > deadline:
                        raise TimeoutError("本机服务未能及时启动。") from None
                    time.sleep(0.2)
            if not any(
                m.get("name") == MODEL and m.get("digest") == MANIFEST
                for m in self._request("tags")["models"]
            ):
                raise ValueError("服务未报告相同的本地权重。")
            self.identity = dict(
                model=MODEL,
                manifest_sha256=MANIFEST,
                config=config,
                runtime="Ollama",
                version=version,
                template="installed /api/chat",
                think=False,
                stream=False,
                options=OPTIONS.copy(),
                parallel=1,
                output="JSON schema",
                truncate=False,
                protocol=1,
            )
            return self
        except BaseException:
            self.close()
            raise

    def generate(self, messages: list[Row], *, schema: Row, max_tokens: int) -> Row:
        """单次生成，保留模型原文与计数，禁止超出本机短答预算。"""
        if self._handle is None:
            raise RuntimeError("请先进入模型会话。")
        if type(max_tokens) is not int or not 1 <= max_tokens <= 256:
            raise ValueError("无效短答预算。")
        if not messages or any(
            set(m) != {"role", "content"}
            or m["role"] not in ("system", "user", "assistant")
            or not isinstance(m["content"], str)
            for m in messages
        ):
            raise ValueError("只接受纯文本消息。")
        if (
            sum(len(m["content"].encode()) + 16 for m in messages) + max_tokens + 64
            > OPTIONS["num_ctx"]
        ):
            raise ValueError("字节上界超过窗口，拒绝隐式截断。")
        start = time.perf_counter()
        result = self._request(
            "chat",
            dict(
                model=MODEL,
                messages=messages,
                format=schema,
                stream=False,
                think=False,
                options=dict(OPTIONS, num_predict=max_tokens),
                truncate=False,
            ),
        )
        elapsed = (time.perf_counter() - start) * 1000
        if result.get("model") != MODEL or result.get("done") is not True:
            raise ValueError("响应不完整或模型不符。")
        prompt, output = result["prompt_eval_count"], result["eval_count"]
        if (
            not 0 < prompt <= OPTIONS["num_ctx"] - max_tokens
            or not 0 <= output <= max_tokens
        ):
            raise ValueError("实际上下文或回答超出预算。")
        return dict(
            content=result["message"]["content"],
            input_tokens=prompt,
            output_tokens=output,
            elapsed_ms=round(elapsed, 3),
            done_reason=result["done_reason"],
        )

    def close(self) -> None:
        """释放本次启动的进程树和临时用户目录。"""
        if self._handle is not None:
            import win32job

            win32job.TerminateJobObject(self._handle, 0)
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                state = win32job.QueryInformationJobObject(
                    self._handle, win32job.JobObjectBasicAccountingInformation
                )
                if not state["ActiveProcesses"]:
                    break
                time.sleep(0.05)
            self._handle.Close()
            self._handle = None
        if self._home is not None:
            self._home.cleanup()
            self._home = None

    def __exit__(self, *args: Any) -> None:
        self.close()
