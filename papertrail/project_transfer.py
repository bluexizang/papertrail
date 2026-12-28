"""从带有本地原文的发现派生可验证的迁移假设。"""

import hashlib
import json
import shlex
from typing import Any

from papertrail.finding_review import check_active, read_finding, transfer_review
from papertrail.project_review import current_digests
from papertrail.projects import ProjectStore
from papertrail.responses import Hypothesis

_USAGE = (
    "用法：/project transfer 发现ID 问题ID 迁移设想 迁移前提 最小实验 失败条件"
    "（含空格的字段用英文双引号包围）"
)


def _evidence(
    store: ProjectStore, source: dict[str, Any], allowed: list[str] | None
) -> list[dict[str, Any]]:
    """逐项校验范围、冻结正文和当前索引，不回退到其他资料库。"""
    rows = source["evidence"]
    if not rows or len(rows) > 12:
        raise ValueError("迁移需要 1–12 处本地原文依据。")
    for row in rows:
        if allowed is not None and row.get("paper_id") not in allowed:
            raise ValueError("来源论文不在当前选篇范围。")
        if (
            not row.get("paper_id")
            or not row.get("chunk_id")
            or not row.get("text", "").strip()
            or row.get("source_url")
            or row.get("locator_only")
        ):
            raise ValueError("请使用具备本地原文快照的发现。")
    current = current_digests(store.path.with_name("library.sqlite3"), rows)
    for row in rows:
        digest = hashlib.sha256(row["text"].encode()).hexdigest()
        key = (row["paper_id"], row["chunk_id"])
        if digest != row.get("sha256") or digest != current.get(key):
            raise ValueError("来源已变化或缺失，请重新核对并收录原文。")
    return rows


def transfer_command(
    store: ProjectStore,
    project: str,
    thread: str,
    args: list[str],
    allowed: list[str] | None,
) -> str:
    """预览迁移条件并按确认码冻结首版假设，重复确认不覆盖修订。"""
    save = args[0] == "transfer-save"
    if len(args) != (8 if save else 7):
        raise ValueError(_USAGE)
    values = [v.strip() for v in args[-6:]]
    if any(not v or len(v) > 2000 or len(v.splitlines()) > 1 for v in values):
        raise ValueError("请填写单行非空字段，每项不超过 2000 字符。")
    origin, target, idea, premise, experiment, failure = values
    with store._transaction() as db:
        finding, source, hidden = read_finding(db, store, project, thread, origin)
        question = store._latest(db, project, target)
        if (target, question["version"]) in hidden:
            raise ValueError("当前项目中没有该条目。")
        if question["kind"] != "question":
            raise ValueError(_USAGE)
        check_active(db, question)
        rows = _evidence(store, source, allowed)
        seq, opinion = transfer_review(db, store, project, finding, source, hidden)
    hypothesis = Hypothesis(
        idea=idea,
        basis=list(dict.fromkeys(row["chunk_id"] for row in rows)),
        experiment=experiment,
        failure_condition=failure,
    )
    versions = {origin: finding["version"], target: question["version"]}
    context = {
        "finding": origin,
        "question": target,
        "versions": versions,
        "method": finding["text"],
        "problem": question["text"],
        "premise": premise,
        "origin_turn": source["turn_id"],
    }
    body = "\n".join(
        [
            "方法迁移 · 待验证假设",
            f"来源发现 [{origin} v{versions[origin]}] · {finding['text']}",
            f"目标问题 [{target} v{versions[target]}] · {question['text']}",
            f"迁移设想 · {idea}",
            f"迁移前提 · {premise}",
            f"最小实验 · {experiment}",
            f"失败条件 · {failure}",
            "首版依据 · " + "、".join(hypothesis.basis),
        ]
    )
    if len(body) > 16000:
        raise ValueError("迁移记录超过 16000 字符，请缩短源条目或输入。")
    frozen = {
        "scope_id": source["scope_id"],
        "tool_call_id": "manual-transfer",
        "index": 1,
        "evidence": rows,
        "payload": hypothesis.model_dump(),
        "transfer": context,
    }
    data = json.dumps([project, frozen], ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha256(data.encode()).hexdigest()
    frozen["turn_id"] = "local-transfer:" + digest
    # 人工意见更新使预览失效，但不改变同一迁移假设的去重标识。
    frozen["transfer"]["review_seq"] = seq
    token = hashlib.sha256(f"{thread}:{digest}:{seq}".encode()).hexdigest()[:16]
    if not save:
        excerpts = [
            f"[{r['paper_id']} · {r['chunk_id']}] {r['text'][:240]}" for r in rows
        ]
        confirm = shlex.join(["transfer-save", token, *values])
        return "\n".join(
            [
                body,
                opinion,
                f"/project reviews {origin}",
                "以下为首版原文片段开头，需人工核对发现与迁移前提。",
                *excerpts,
                "确认后保存为项目假设，不执行实验。",
                "/project " + confirm,
            ]
        )
    if args[1] != token:
        raise ValueError("条目、人工复核、会话或输入已变化，请重新预览迁移。")
    saved = store.save_snapshot(
        project,
        thread,
        "hypothesis",
        body,
        frozen,
        expected_versions=versions,
        expected_review=(origin, seq),
    )
    return (
        f"迁移假设 {saved['id']} v{saved['version']} · 重复确认保留现有版本。"
        f"\n/project source {saved['id']}"
    )
