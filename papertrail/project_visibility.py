"""只在构造模型输入时核对手记授权，不覆盖本地历史。"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from typing import Any

from papertrail.budgets import is_initial_budget_pause
from papertrail.project_grants import hold_grants, sensitive_inputs
from papertrail.project_lineage import legacy_guard
from papertrail.project_memory import NOTE_HEADER, NOTE_PREFIX
from papertrail.projects import NOTE_KINDS, register_snapshot_access
from papertrail.request_scope import InputScope, input_scope, instruction_text
from papertrail.user_memory import profile_snapshot

_PIN = NOTE_PREFIX + "关联版本 "
# 沿用归档的来源前缀，使旧库索引、压缩和按消息回读共用同一入口。
_PROFILE_PIN = NOTE_PREFIX + "资料授权 "


def profile_request(data_dir: Path, thread: str) -> tuple[dict[str, str], list[str]]:
    """返回同一次授权快照的模型字段与仅供本地追踪的来源。"""
    fields, identities = profile_snapshot(data_dir, thread)
    return fields, [_PROFILE_PIN + key for key in identities]


def _current(
    db: sqlite3.Connection, thread: str, question: str, pending: frozenset[str]
) -> bool:
    """所有手记必须仍属本项目，且编号、版本、类型、正文与有效记录一致。"""
    if question.startswith(_PIN):
        key, _, version = question.removeprefix(_PIN).partition("@")
        if not key or key in pending or not re.fullmatch(r"[1-9][0-9]{0,18}", version):
            return False
        return (
            db.execute(
                "SELECT 1 FROM project_threads t "
                "JOIN item_revisions r USING(project_id) "
                "WHERE t.thread_id=? AND r.id=? AND r.version=? "
                "AND NOT EXISTS(SELECT 1 FROM item_revisions v "
                "WHERE v.id=r.id AND v.version>r.version) "
                "AND NOT EXISTS(SELECT 1 FROM retired_notes n "
                "WHERE n.item_id=r.id AND n.version=r.version)",
                (thread, key, int(version)),
            ).fetchone()
            is not None
        )
    block, separator, _ = question.partition("\n本次问题：")
    header, *lines = block.split("\n")
    if header != NOTE_HEADER or not separator or not 1 <= len(lines) <= 3:
        return False
    for line in lines:
        item = json.loads(line)
        if (
            not isinstance(item, dict)
            or type(item.get("版本")) is not int
            or not isinstance(item.get("条目"), str)
            or item["条目"] in pending
            or not isinstance(item.get("正文"), str)
        ):
            return False
        row = db.execute(
            "SELECT i.kind FROM project_threads t "
            "JOIN research_items i USING(project_id) "
            "JOIN item_revisions r USING(project_id,id) "
            "WHERE t.thread_id=? AND i.id=? AND r.version=? AND r.text=? "
            "AND r.version=(SELECT MAX(version) FROM item_revisions WHERE id=i.id) "
            "AND NOT EXISTS(SELECT 1 FROM retired_notes n "
            "WHERE n.item_id=i.id AND n.version=r.version) "
            "AND NOT EXISTS(SELECT 1 FROM item_snapshots s WHERE s.item_id=i.id)",
            (thread, item["条目"], item["版本"], item["正文"]),
        ).fetchone()
        if not row or row[0] not in NOTE_KINDS or item["类型"] != NOTE_KINDS[row[0]]:
            return False
    return True


def _blocked(path: Path, thread: str, questions: set[str]) -> set[str]:
    """分别复核个人授权和项目版本，任一库不可用时只阻断对应来源。"""
    profiles = {key for key in questions if key.startswith(_PROFILE_PIN)}
    blocked = set()
    if profiles:
        blocked = profiles.difference(profile_request(path.parent, thread)[1])
        questions = questions - profiles
    if not questions:
        return blocked
    try:
        uri = path.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=1)) as db:
            # 旧库尚无快照复制索引，避免把递归查询的临时索引写入磁盘。
            db.execute("PRAGMA temp_store=MEMORY")
            register_snapshot_access(db, path.parent, thread)
            db.execute("BEGIN")
            legacy_guard(db)
            # 同一只读事务内只展开一次来源链。仅保留绑定项目的编号，
            # 不跨请求、会话或授权变更复用，也不复制快照正文。
            pending = frozenset(
                row[0]
                for row in db.execute(
                    "SELECT p.id FROM pending_claims p JOIN project_threads t "
                    "ON t.project_id=p.project_id WHERE t.thread_id=?",
                    (thread,),
                )
            )
            for question in questions:
                try:
                    if not _current(db, thread, question, pending):
                        blocked.add(question)
                except (
                    KeyError,
                    ValueError,
                    OverflowError,
                    RecursionError,
                    sqlite3.ProgrammingError,
                ):
                    blocked.add(question)
    except (OSError, sqlite3.Error):
        return blocked | questions
    return blocked


def _references(messages: list[dict[str, Any]]) -> set[str]:
    """识别原始手记及对话检索工具完整返回的手记，拒绝截断或旧版格式。"""
    refs = set()
    for message in messages:
        data = message["data"]
        if message["type"] in {"human", "tool", "ai"}:
            refs.update(data.get("response_metadata", {}).get("note_sources", []))
        content = data.get("content")
        if not isinstance(content, str) or NOTE_PREFIX not in content:
            continue
        if message["type"] == "human" and content.startswith(NOTE_PREFIX):
            refs.add(content)
        elif message["type"] == "tool" and data.get("name") == "recall_conversation":
            try:
                refs.update(
                    row["question"]
                    for row in json.loads(content)["turns"]
                    if row["question"].startswith(NOTE_PREFIX)
                )
            except (KeyError, TypeError, ValueError, AttributeError, RecursionError):
                refs.add(NOTE_PREFIX)
    return refs


def note_dependencies(
    messages: list[dict[str, Any]],
    history: list[dict[str, Any]],
    inherited: list[str],
) -> list[str]:
    """工作笔记按整份追踪来源，只保存项目条目编号和版本，不复制正文。"""
    keys = set(inherited)
    for item in history:
        keys.update(item.get("note_sources", []))
    refs = _references(messages)
    refs.update(
        item["question"] for item in history if item["question"].startswith(NOTE_PREFIX)
    )
    for prompt in refs:
        if prompt.startswith((_PIN, _PROFILE_PIN)):
            keys.add(prompt)
            continue
        for line in prompt.partition("\n本次问题：")[0].split("\n")[1:]:
            item = json.loads(line)
            keys.add(f"{_PIN}{item['条目']}@{item['版本']}")
    return sorted(keys)


def archived_sources(raw: str) -> list[str]:
    """读取一轮存档的手记版本，不把旧正文附加到摘要。"""
    if NOTE_PREFIX not in raw:
        return []
    return note_dependencies(json.loads(raw), [], [])


_INDEPENDENT = re.compile(
    r"普通问题|独立问题|换个话题|另一个话题|无关的问题|排版|页边距|字号|字体|"
    r"行距|页眉|页脚|如何添加页码|\b(?:font size|line spacing|page margins)\b",
    re.I,
)
_FOLLOW_UP = re.compile(
    r"刚才|上次|上面|前面|上[一轮条]|前述|上述|这些|这个|接着|继续|据此|"
    r"之前|手记|本项目|本课题|\b(?:that|previous|earlier|continue)\b",
    re.I,
)


def turn_scope(messages: list[dict[str, Any]]) -> InputScope:
    """只信任当前发起问题，不把手记正文或工具回执当成用户授权指令。"""
    current = next(m for m in reversed(messages) if m["type"] == "human")
    question = str(current["data"]["content"])
    if question.startswith(NOTE_PREFIX):
        # 手记内容以单行 JSON 编码。显式本地检索仍可预览，但冲突时不发给模型。
        _, _, prompt = question.partition("\n本次问题：")
        if input_scope(prompt) is not InputScope.NORMAL:
            raise ValueError("本次问题限制了资料使用，请取消挂载手记后重新提问。")
        return InputScope.NORMAL
    return input_scope(question)


def _saved_scope(value: object) -> InputScope:
    """仅接受应用记录的三个枚举名，未知值不能降级为普通请求。"""
    if not isinstance(value, str) or value not in InputScope.__members__:
        raise ValueError("无法核实原轮的资料范围，请重新提问并明确可用资料。")
    return InputScope[value]


def active_scope(state: dict[str, Any]) -> InputScope:
    """模型、工具和引用校验共用已经核实的本轮范围。"""
    if "input_scope" in state:
        return _saved_scope(state["input_scope"])
    return turn_scope(state["messages"])


def resume_scope(state: dict[str, Any], archived: str | None) -> InputScope:
    """恢复前复算问题范围，不能放宽原限制或重放越界的旧观察。

    Parameters
    ----------
    state
        持有会话租约后读取的业务状态。只使用当前轮的最后一条用户消息。
    archived
        旧版缺少业务字段时，从同一会话和轮次的运行记录核实的范围。

    Raises
    ------
    ValueError
        无法核实旧范围，或收窄后无法证明已有模型文字和工具回执可用。
    """
    messages = state["messages"]
    last = next(
        (i for i in range(len(messages) - 1, -1, -1) if messages[i]["type"] == "human"),
        None,
    )
    if last is None or messages[last]["data"]["content"] != state.get("question"):
        raise ValueError("原轮问题与存档不一致，请重新提问。")
    inferred = turn_scope(messages)
    saved = _saved_scope(state.get("input_scope", archived))
    if inferred.value <= saved.value:
        if saved is not InputScope.NORMAL and state["question"].startswith(NOTE_PREFIX):
            raise ValueError("原轮限制了资料使用，请取消挂载手记后重新提问。")
        return saved
    # 旧权限更宽。模型即使未逐字引用历史，也可能已将其改写进草稿或参数。
    has_result = state.get("result") and not is_initial_budget_pause(state)
    if (
        last + 1 < len(messages)
        or has_result
        or any(
            state.get(key)
            for key in (
                "answer_draft",
                "partial_response",
                "verification",
                "plan",
                "tool_calls",
                "search_calls",
                "pending_note_sources",
            )
        )
    ):
        raise ValueError(
            "本轮可用资料范围已收窄，旧回复或工具结果可能包含受限材料。"
            "已停止恢复，请用 /only 或 /fresh 重新提问。"
        )
    return inferred


def independent_request(messages: list[dict[str, Any]]) -> bool:
    """显式跳过项目记忆或独立排版问题，先隔离历史再发送请求。"""
    current = next(m for m in reversed(messages) if m["type"] == "human")
    question = str(current["data"]["content"])
    if question.startswith(NOTE_PREFIX):
        return False
    instructions = instruction_text(question)
    return turn_scope(messages) is not InputScope.NORMAL or bool(
        _INDEPENDENT.search(instructions) and not _FOLLOW_UP.search(instructions)
    )


def independent_inputs(
    messages: list[dict[str, Any]],
    history: list[dict[str, Any]],
    *,
    current_only: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """独立提问保留普通对话，整轮移除带项目来源的历史与摘要。

    Notes
    -----
    用户资料有单独的授权。明确要求忽略历史时只传当前轮，避免旧记录中
    未标注的改写泄漏。原始归档、笔记与尚在执行的工具配对均不变。
    """
    groups: list[list[dict[str, Any]]] = []
    for message in messages:
        if not groups or message["type"] == "human":
            groups.append([])
        groups[-1].append(message)
    current = groups.pop()
    if current_only or turn_scope(current) is not InputScope.NORMAL:
        return current, []

    def linked(sources: set[str] | list[str]) -> bool:
        return any(not key.startswith(_PROFILE_PIN) for key in sources)

    return (
        [msg for group in groups if not linked(_references(group)) for msg in group]
        + current,
        [
            row
            for row in history
            if not row["question"].startswith(NOTE_PREFIX)
            and not linked(row.get("note_sources", []))
        ],
    )


def check_dependencies(data_dir: Path, thread: str, sources: list[str]) -> None:
    """请求和工具调用前重验来源，已撤回的记录不能靠恢复流程继续使用。"""
    if not sources:
        return
    invalid = _blocked(data_dir / "projects.sqlite3", thread, set(sources))
    if any(key.startswith(_PROFILE_PIN) for key in invalid):
        raise ValueError("本轮用户资料授权已变化或无法核验，请重新提问。")
    if invalid:
        raise ValueError("本轮项目手记已变更或无法核验。请重新提问并确认要使用的手记。")


def _turn_sources(state: dict[str, Any]) -> set[str]:
    """提取本轮直接输入与已标记的派生来源，不混入无关历史。"""
    messages = state.get("messages", [])
    start = next(
        (i for i in range(len(messages) - 1, -1, -1) if messages[i]["type"] == "human"),
        0,
    )
    sources = _references(messages[start:])
    question = state.get("question", "")
    if isinstance(question, str) and question.startswith(NOTE_PREFIX):
        sources.add(question)
    return sources


def _source_versions(sources: set[str]) -> tuple[dict[str, int], list[str]]:
    """解析本轮原始手记、派生版本标识和资料授权标识。"""
    notes: dict[str, int] = {}
    grants = []
    for ref in sources:
        if ref.startswith(_PROFILE_PIN):
            grants.append(ref.removeprefix(_PROFILE_PIN))
        elif ref.startswith(_PIN):
            key, _, version = ref.removeprefix(_PIN).partition("@")
            notes[key] = int(version)
        else:
            for line in ref.partition("\n本次问题：")[0].split("\n")[1:]:
                item = json.loads(line)
                notes[item["条目"]] = item["版本"]
    return notes, sorted(grants)


def capture_inputs(
    data_dir: Path, thread: str, state: dict[str, Any]
) -> tuple[dict[str, int], list[str]]:
    """复核本轮并返回条目版本及授权批次摘要，不把原始问题写进项目库。"""
    sources = _turn_sources(state)
    check_dependencies(data_dir, thread, sorted(sources))
    return _source_versions(sources)


@contextmanager
def hold_dispatch_access(
    data_dir: Path,
    thread: str,
    state: dict[str, Any],
    model_sources: list[str] | None,
) -> Iterator[None]:
    """在派发事务内固定所需来源，直到会话计数提交或回滚。

    Parameters
    ----------
    data_dir, thread
        本地工作区和当前会话标识。
    state, model_sources
        本轮直接来源及本次模型输入实际依赖的历史版本和授权批次。

    Notes
    -----
    会话、项目、资料依次申请写锁。项目和资料连接只预留写锁，不写数据。
    调用方必须在会话写事务结束后、任何外部调用之前退出本上下文。
    """
    sources = _turn_sources(state).union(model_sources or ())
    with ExitStack() as guards:
        try:
            notes, grants = _source_versions(sources)
            needs_profile = bool(grants)
            if notes:
                uri = (data_dir / "projects.sqlite3").resolve().as_uri() + "?mode=rw"
                db = guards.enter_context(
                    closing(sqlite3.connect(uri, uri=True, timeout=1))
                )
                db.execute("PRAGMA temp_store=MEMORY")
                db.execute("BEGIN IMMEDIATE")
                legacy_guard(db)
                # 旧库没有授权表。下方 check_dependencies 仍会通过 legacy_guard
                # 阻断来源不明的快照及其下游，独立手记无需升级数据库。
                if (
                    not needs_profile
                    and db.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' "
                        "AND name='snapshot_access'"
                    ).fetchone()
                ):
                    needs_profile = sensitive_inputs(db, notes.items())
        except (
            OSError,
            sqlite3.Error,
            KeyError,
            TypeError,
            ValueError,
            RecursionError,
        ) as exc:
            raise ValueError("本轮项目手记暂时无法核验，请重新提问。") from exc
        if needs_profile:
            guards.enter_context(hold_grants(data_dir))
        # 所有依赖库均已固定，再用新连接核对正文、当前版本和授权批次。
        check_dependencies(data_dir, thread, sorted(sources))
        yield


def check_turn_access(data_dir: Path, thread: str, state: dict[str, Any]) -> None:
    """在恢复、执行及交付边界只复核当前轮使用过的授权。

    Parameters
    ----------
    data_dir, thread
        可信会话所属的工作区与会话标识。
    state
        业务状态。核对当前人类请求、显式手记原文、版本标识和工具依赖，
        不能因先前无关轮次的来源失效而永久阻止新问题。
    """
    check_dependencies(data_dir, thread, sorted(_turn_sources(state)))


def visible_notes(path: Path, thread: str, state: dict[str, Any]) -> dict[str, Any]:
    """整份笔记任意上游手记失效时，停止模型直接使用，保留本机原记录。"""
    notes = state.get("notes", {})
    if not notes:
        return {}
    sources = state.get("note_sources")
    if sources is None:
        # 旧版工作笔记没有来源标识。即使消息已压缩，仍查同范围存档。
        refs = _references(state.get("messages", []))
        archive = path.with_name("sessions.sqlite3")
        if archive.is_file():
            try:
                uri = archive.resolve().as_uri() + "?mode=ro"
                with closing(sqlite3.connect(uri, uri=True, timeout=1)) as db:
                    refs.update(
                        row[0]
                        for row in db.execute(
                            "SELECT question FROM turns WHERE session_id=? AND scope=? "
                            "AND instr(question,?)=1",
                            (thread, state["scope_id"], NOTE_PREFIX),
                        )
                    )
            except (OSError, sqlite3.Error):
                return {}
        sources = refs
    return {} if _blocked(path, thread, set(sources)) else notes


def visible_messages(
    path: Path, thread: str, messages: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """按整轮投影历史，保持请求与工具响应配对，禁止续发失效的当前轮。

    Parameters
    ----------
    path : Path
        当前工作区的项目数据库，按需以只读方式打开。
    thread : str
        当前会话的绑定标识。
    messages : list of dict
        LangChain 的完整序列化消息。

    Returns
    -------
    list of dict
        可交给模型的消息，不修改原始检查点。
    """
    invalid = _blocked(path, thread, _references(messages))
    if not invalid:
        return messages
    groups: list[list[dict[str, Any]]] = []
    for message in messages:
        if not groups or message["type"] == "human":
            groups.append([])
        groups[-1].append(message)
    current = _references(groups[-1]) & invalid
    if any(key.startswith(_PROFILE_PIN) for key in current):
        raise ValueError("本轮用户资料授权已变化或无法核验，请重新提问。")
    if current:
        raise ValueError("本轮项目手记已变更或无法核验。请重新提问并确认要使用的手记。")
    return [m for group in groups if not (_references(group) & invalid) for m in group]


def visible_history(
    path: Path, thread: str, rows: list[sqlite3.Row]
) -> list[sqlite3.Row]:
    """历史摘要与对话回读共用同一规则，包括曾经回读过手记的轮次。"""
    refs = []
    for row in rows:
        question = row["question"]
        linked = {question} if question.startswith(NOTE_PREFIX) else set()
        raw = row["messages"]
        if raw and NOTE_PREFIX in raw:
            linked.update(_references(json.loads(raw)))
        refs.append(linked)
    invalid = _blocked(path, thread, set().union(*refs))
    return [row for row, linked in zip(rows, refs, strict=True) if not linked & invalid]
