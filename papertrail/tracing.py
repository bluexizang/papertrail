"""持久化可审计的研究执行记录，不依赖额外观测服务。"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import sqlite3
import subprocess
import time
import traceback
import uuid
from dataclasses import fields
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from papertrail.config import ROOT, Settings
from papertrail.errors import error_summary


def utc_now() -> str:
    """返回带时区的 UTC 时间。"""
    return datetime.now(timezone.utc).isoformat()


def replace_snapshot(temporary: Path, target: Path) -> None:
    """短暂重试 Windows 共享占用；持续权限错误仍明确上报。"""
    for attempt in range(5):
        try:
            temporary.replace(target)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in {5, 32, 33} or attempt == 4:
                raise
            time.sleep(0.025 * (attempt + 1))


def corpus_snapshot(settings: Settings, paper_ids: list[str] | None) -> dict[str, Any]:
    """只读记录当前范围的文献元数据和原文哈希，不复制整个库。

    Returns
    -------
    dict
        可核对文献版本、片段数量和语料内容的范围快照。
    """
    path = settings.data_dir / "library.sqlite3"
    if not path.is_file():
        return {"papers": [], "paper_count": 0}
    connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        papers = [
            dict(row)
            for row in connection.execute("SELECT * FROM papers ORDER BY paper_id")
            if paper_ids is None or row["paper_id"] in paper_ids
        ]
        for paper in papers:
            digest = hashlib.sha256()
            count = 0
            characters = 0
            for row in connection.execute(
                "SELECT chunk_id, page, text FROM passages "
                "WHERE paper_id=? ORDER BY chunk_id",
                (paper["paper_id"],),
            ):
                digest.update(json.dumps(list(row), ensure_ascii=False).encode("utf-8"))
                count += 1
                characters += len(row["text"])
            paper.update(
                chunk_count=count,
                text_characters=characters,
                passages_sha256=digest.hexdigest(),
            )
        return {
            "papers": papers,
            "paper_count": len(papers),
            "requested_paper_ids": paper_ids,
        }
    finally:
        connection.close()


def summarize_prompt_cache(responses: list[dict[str, Any]]) -> dict[str, Any]:
    """汇总模型服务明确返回的缓存用量；字段缺失时记为未知而非未命中。

    Parameters
    ----------
    responses : list[dict[str, Any]]
        trace 中成功完成的模型响应事件。

    Returns
    -------
    dict[str, Any]
        逐请求用量明细与按输入 Token 加权的缓存命中统计。
    """

    def token_count(value: Any) -> int | None:
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
        return None

    hit_total = 0
    miss_total = 0
    known_responses = 0
    unknown_responses = 0
    inferred_miss_responses = 0
    request_metrics: list[dict[str, Any]] = []

    for event in responses:
        request = {
            "span_id": event.get("span_id"),
            "input_tokens": None,
            "cache_hit_tokens": None,
            "cache_miss_tokens": None,
            "cache_hit_rate": None,
            "usage_status": "unknown",
        }
        response = event.get("response") or {}
        usage = response.get("usage_metadata") or {}
        details = usage.get("input_token_details") or {}
        metadata = response.get("response_metadata") or {}
        raw_usage = metadata.get("token_usage") or metadata.get("usage") or {}
        raw_details = (
            raw_usage.get("prompt_tokens_details")
            or raw_usage.get("input_tokens_details")
            or {}
        )

        input_tokens = token_count(usage.get("input_tokens"))
        if input_tokens is None:
            input_tokens = token_count(raw_usage.get("prompt_tokens"))
        if input_tokens is None:
            input_tokens = token_count(raw_usage.get("input_tokens"))
        request["input_tokens"] = input_tokens

        hit_tokens = token_count(details.get("cache_read"))
        if hit_tokens is None:
            hit_tokens = token_count(details.get("cached_tokens"))
        if hit_tokens is None:
            hit_tokens = token_count(raw_usage.get("prompt_cache_hit_tokens"))
        if hit_tokens is None:
            hit_tokens = token_count(raw_details.get("cached_tokens"))

        miss_tokens = token_count(details.get("cache_miss"))
        if miss_tokens is None:
            miss_tokens = token_count(raw_usage.get("prompt_cache_miss_tokens"))

        if miss_tokens is None and hit_tokens is not None and input_tokens is not None:
            if hit_tokens <= input_tokens:
                miss_tokens = input_tokens - hit_tokens
                inferred_miss_responses += 1
        if hit_tokens is None and miss_tokens is not None and input_tokens is not None:
            if miss_tokens <= input_tokens:
                hit_tokens = input_tokens - miss_tokens

        request["cache_hit_tokens"] = hit_tokens
        request["cache_miss_tokens"] = miss_tokens
        if hit_tokens is None or miss_tokens is None:
            unknown_responses += 1
            request_metrics.append(request)
            continue
        if input_tokens is not None and hit_tokens + miss_tokens != input_tokens:
            unknown_responses += 1
            request["usage_status"] = "inconsistent"
            request["issue"] = "cache_tokens_do_not_match_input_tokens"
            request_metrics.append(request)
            continue

        request_total = hit_tokens + miss_tokens
        request["usage_status"] = "measured"
        request["cache_hit_rate"] = (
            round(hit_tokens / request_total, 6) if request_total else None
        )
        request_metrics.append(request)
        hit_total += hit_tokens
        miss_total += miss_tokens
        known_responses += 1

    measured_tokens = hit_total + miss_total
    return {
        "responses_with_cache_usage": known_responses,
        "responses_without_cache_usage": unknown_responses,
        "cache_hit_tokens": hit_total if known_responses else None,
        "cache_miss_tokens": miss_total if known_responses else None,
        "cache_hit_rate": (
            round(hit_total / measured_tokens, 6) if measured_tokens else None
        ),
        "cache_hit_rate_basis": "weighted_input_tokens",
        "responses_with_inferred_miss_tokens": inferred_miss_responses,
        "requests": request_metrics,
    }


class RunTrace:
    """按运行隔离保存会话执行事件与状态快照。

    Parameters
    ----------
    root : pathlib.Path
        运行产物根目录。
    settings : Settings
        用于记录非密钥配置及脱敏已配置的密钥。
    thread_id : str
        已验证的会话标识。
    request : dict
        用户原始请求，恢复运行可不包含问题文本。
    """

    def __init__(
        self, root: Path, settings: Settings, thread_id: str, request: dict[str, Any]
    ) -> None:
        self.secrets = tuple(
            value
            for value in (
                settings.deepseek_api_key,
                settings.embedding_api_key,
                settings.tavily_api_key,
            )
            if value
        )
        self.started = time.perf_counter()
        self.spans: dict[str, float] = {}
        latest_path = root / "outputs" / thread_id / "trace.json"
        previous_run = None
        if latest_path.is_file():
            try:
                previous_run = json.loads(latest_path.read_text(encoding="utf-8")).get(
                    "run_id"
                )
            except (ValueError, OSError):
                pass
        run_id = uuid.uuid4().hex
        self.directory = root / "outputs" / thread_id / "runs" / run_id
        self.directory.mkdir(parents=True, exist_ok=False)
        self.latest = root / "outputs" / thread_id / "trace.json"
        self.data: dict[str, Any] = {
            "schema_version": "3.0",
            "run_id": run_id,
            "previous_run_id": previous_run,
            "thread_id": thread_id,
            "status": "running",
            "started_at": utc_now(),
            "request": request,
            "timeline": [],
            "provenance": self.provenance(),
            "configuration": {
                field.name: getattr(settings, field.name)
                for field in fields(settings)
                if "key" not in field.name
            },
            "model_parameters": {
                "adapter": "langchain-deepseek",
                "temperature": None if settings.deepseek_thinking else 0,
                "thinking": "enabled" if settings.deepseek_thinking else "disabled",
                "max_tokens": settings.max_output_tokens,
                "sdk_max_retries": 1,
                "response_format": "conversation_and_tools",
            },
            "observability_limits": [
                "记录实际消息与服务返回的 reasoning_content，"
                "不含服务未返回的内部推理。",
                "SDK 内部 HTTP 重试和未返回 usage 的请求无法精确计数。",
                "日志包含本地问题与文献原文，分享前应审阅内容。",
            ],
        }
        self.record("run.started", request=request)
        self.save()

    def prior_input_scope(self, turn_id: str) -> str | None:
        """仅为没有范围字段的旧轮次，沿本会话运行链找原始范围。

        Notes
        -----
        创建恢复记录时最新日志已被替换。以运行目录、会话和轮次交叉核对，
        略过未取得租约的尝试。只返回范围，不把旧执行内容写入新记录。
        """
        previous = self.data.get("previous_run_id")
        thread = self.data["thread_id"]
        directory = self.directory.parent.resolve()
        seen = set()
        while (
            isinstance(previous, str)
            and re.fullmatch("[a-f0-9]{32}", previous)
            and previous not in seen
            and len(seen) < 16
        ):
            seen.add(previous)
            try:
                path = directory / previous / "trace.json"
                if path.resolve() != path:
                    return None
                record = json.loads(path.read_bytes())
                if (
                    record.get("run_id") != previous
                    or record.get("thread_id") != thread
                ):
                    return None
                graph = record.get("graph", {}).get("checkpoint_thread_id")
                saved = record.get("last_state", {}).get("turn_id")
                if graph is not None or saved is not None:
                    if graph is not None and graph != f"{thread}:{turn_id}":
                        return None
                    if saved is not None and saved != turn_id:
                        return None
                    return record.get("input_scope")
                previous = record.get("previous_run_id")
            except (OSError, ValueError, AttributeError, RecursionError, RuntimeError):
                return None
        return None

    def clean(self, value: Any) -> Any:
        """序列化应用对象，递归移除凭据字段并替换已知密钥。"""
        if hasattr(value, "model_dump"):
            value = value.model_dump(mode="json")
        if isinstance(value, dict):
            return {
                str(key): (
                    "[REDACTED]"
                    if re.search(
                        r"api[_-]?key|authorization|password|secret|access_token",
                        str(key),
                        re.I,
                    )
                    else self.clean(item)
                )
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [self.clean(item) for item in value]
        if isinstance(value, (str, Path, BaseException)):
            text = str(value)
            if text.startswith("data:image/") and ";base64," in text:
                return (
                    "[IMAGE DATA sha256="
                    + hashlib.sha256(text.encode()).hexdigest()
                    + "]"
                )
            for secret in self.secrets:
                text = text.replace(secret, "[REDACTED]")
            text = re.sub(r"(?i)Bearer\s+[^\s\"']+", "Bearer [REDACTED]", text)
            return text
        if value is None or isinstance(value, (int, float, bool)):
            return value
        return self.clean(str(value))

    def provenance(self) -> dict[str, Any]:
        """记录实际工作区哈希与依赖，避免仅凭提交号判断版本。"""
        source_hashes = {
            path.relative_to(ROOT).as_posix(): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in [ROOT / "run.py", *sorted((ROOT / "papertrail").glob("*.py"))]
        }
        versions = {}
        for name in (
            "langchain",
            "langgraph",
            "langgraph-checkpoint-sqlite",
            "langchain-core",
            "langchain-openai",
            "langchain-deepseek",
            "jsonschema",
            "mcp",
            "qdrant-client",
        ):
            try:
                versions[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                versions[name] = None
        try:
            head = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=ROOT,
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            head = None
        return {
            "git_head": head,
            "source_sha256": source_hashes,
            "python": platform.python_version(),
            "dependencies": versions,
        }

    def record(self, kind: str, **payload: Any) -> str:
        """立即追加完整事件；进程中断后仍可读取已提交的 JSONL 行。"""
        identifier = uuid.uuid4().hex
        event = self.clean(
            {
                "event_id": identifier,
                "sequence": len(self.data["timeline"]) + 1,
                "timestamp": utc_now(),
                "elapsed_ms": (time.perf_counter() - self.started) * 1000,
                "kind": kind,
                **payload,
            }
        )
        with (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
        self.data["timeline"].append(event)
        return identifier

    def begin(self, kind: str, **payload: Any) -> str:
        """开始一个模型、工具或节点执行区间。"""
        identifier = self.record(kind + ".started", **payload)
        self.spans[identifier] = time.perf_counter()
        return identifier

    def end(self, kind: str, span_id: str, **payload: Any) -> None:
        """结束区间并记录真实耗时和关联标识。"""
        started = self.spans.pop(span_id)
        self.record(
            kind + ".finished",
            span_id=span_id,
            duration_ms=(time.perf_counter() - started) * 1000,
            **payload,
        )

    def _limit_snapshot(self) -> None:
        """仅保留受限轮的执行计数，避免复制含历史数据的图状态。"""
        if self.data.get("input_scope") not in {"NO_MEMORY", "MESSAGE_ONLY"}:
            return
        if "last_state" in self.data:
            state = self.data["last_state"]
            self.data["last_state"] = {
                key: state[key]
                for key in (
                    "turn_id",
                    "status",
                    "model_rounds",
                    "tool_calls",
                    "search_calls",
                    "token_usage",
                )
                if key in state
            }

    def save(self) -> None:
        """原子替换运行快照和会话最新快照，避免写出半份 JSON。"""
        self._limit_snapshot()
        content = json.dumps(
            self.clean(self.data), ensure_ascii=False, indent=2, allow_nan=False
        )
        for path in (self.directory / "trace.json", self.latest):
            temporary = path.with_suffix("." + self.data["run_id"] + ".tmp")
            temporary.write_text(content, encoding="utf-8")
            replace_snapshot(temporary, path)

    def finish(
        self,
        status: str,
        output: dict[str, Any] | None = None,
        error: BaseException | None = None,
    ) -> None:
        """保存成功、失败或取消结果，保留同会话的所有历史运行。"""
        if output:
            self.data.update(output)
        self.data.update(
            status=status,
            finished_at=utc_now(),
            duration_ms=(time.perf_counter() - self.started) * 1000,
        )
        if error is not None:
            self.data["error"] = {
                "type": type(error).__name__,
                "message": error_summary(error, self.secrets),
                "traceback": "".join(
                    traceback.format_exception(type(error), error, error.__traceback__)
                ),
            }
        self._limit_snapshot()
        evidence = self.data.get("last_state", {}).get("evidence", {})
        corpus = {
            paper["paper_id"] for paper in self.data.get("corpus", {}).get("papers", [])
        }
        active = {item["paper_id"] for item in evidence.values()}
        observed: set[str] = set()

        def collect_sources(value: Any) -> None:
            if isinstance(value, dict):
                identifier = value.get("paper_id") or value.get("source_id")
                if isinstance(identifier, str):
                    observed.add(identifier)
                for item in value.values():
                    collect_sources(item)
            elif isinstance(value, list):
                for item in value:
                    collect_sources(item)

        for event in self.data["timeline"]:
            if event["kind"] == "tool.finished" and event.get("status") == "ok":
                collect_sources(event.get("response", {}))
        cited = {
            item["paper_id"]
            for item in self.data.get("result", {}).get("references", [])
        }
        self.data["coverage"] = {
            "corpus_paper_count": len(corpus),
            "active_evidence_paper_ids": sorted(active),
            "observed_source_ids_this_run": sorted(observed),
            "cited_paper_ids": sorted(cited),
            "corpus_without_observation_this_run": sorted(corpus - observed),
            "interpretation": (
                "active 仅为有界工作集；observed 包含目录或工具返回的来源，"
                "不代表阅读全文；以上都不代表全会话历史覆盖。"
            ),
        }
        if self.data.get("input_scope") == "NO_MEMORY":
            self.data["coverage"].update(
                active_evidence_paper_ids=None,
                active_evidence_status="unknown",
                interpretation=(
                    "不读取混有历史资料的工作集，当前有效证据未知。"
                    "observed 仅含此次执行成功的工具回执来源，不代表阅读全文。"
                ),
            )
        elif self.data.get("input_scope") == "MESSAGE_ONLY":
            self.data["coverage"].update(
                active_evidence_status="message_only",
                interpretation="仅使用本条消息，未生成论文目录快照。",
            )
        responses = [
            event
            for event in self.data["timeline"]
            if event["kind"] == "model.finished" and event.get("status") == "ok"
        ]
        self.data["attempt_usage"] = {
            "model_responses": len(responses),
            "responses_without_usage": sum(
                not event.get("usage_reported") for event in responses
            ),
            "reported_tokens": {
                key: sum(
                    (event.get("response", {}).get("usage_metadata") or {}).get(key, 0)
                    for event in responses
                )
                for key in ("input_tokens", "output_tokens", "total_tokens")
            },
            "prompt_cache": summarize_prompt_cache(responses),
        }
        self.record("run.finished", status=status, error=self.data.get("error"))
        self.save()
