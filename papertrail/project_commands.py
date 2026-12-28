"""终端研究项目命令，仅操作本地人工记录。"""

from __future__ import annotations

import shlex
from textwrap import indent
from typing import Any

from papertrail.finding_review import review_command
from papertrail.project_branches import fork, merge, resolve
from papertrail.project_brief import brief_command
from papertrail.project_capture import capture_answer
from papertrail.project_claims import claim_command, review_entries
from papertrail.project_experiment_audit import experiment_audit_command
from papertrail.project_learning import learn_command
from papertrail.project_matrix import research_matrix
from papertrail.project_memory import memory_command, note_prompt, project_overview
from papertrail.project_review import review_source
from papertrail.project_visibility import check_turn_access
from papertrail.projects import NOTE_KINDS, ProjectStore
from papertrail.sessions import SessionStore

_KINDS = {**NOTE_KINDS, "hypothesis": "假设", "finding": "发现"}
_ALIASES = {label: key for key, label in _KINDS.items()}
_NOTICE = "项目记录未经核实，不会自动发送给模型。"
_HELP = (
    "用法：/project create 名称 | list | use 项目ID | status | export\n"
    "      /project learn [页码] | learn mark 条目ID 版本 待学习|待复习|已掌握\n"
    "      /project brief meeting|defense 条目ID [更多条目ID] 预览组会或答辩提纲\n"
    "      /project candidates | save 假设或发现 序号 | source 条目ID\n"
    "      /project check 条目ID 核对本地索引\n"
    "      /project review 发现ID 版本 支持|反驳|证据不足 理由 | reviews 发现ID\n"
    "      /project check all | timeline | at 修订序号\n"
    "      /project matrix [栏目名 ...] 查看带证据的论文对照表\n"
    "      /project gaps [栏目名 ...] | cell 论文ID 栏目名\n"
    "      /project find 论文ID 栏目 关键词 | accept 按预览确认原文\n"
    "      /project audit-source 来源ID|all 核查已关联来源及下游影响，确认后停用\n"
    '      /project record-run "日志路径" 行号 [数据版本] 登记实验行\n'
    '      /project show-run 条目ID | audit-run "日志路径" 核查已登记实验\n'
    "      /project transfer 发现ID 问题ID 迁移设想 迁移前提 最小实验 失败条件\n"
    "      /project frontier 问题ID 概念1 概念2 [概念3] [概念4]，同义词用 | 连接\n"
    "      /project read 论文ID 起始片段序号（从 1 开始）\n"
    "      /project study 论文ID 片段序号 目的 [起:止或选中文字] 按目的精读\n"
    "      /project challenge 主张 寻找反例、异名机制和竞争解释\n"
    "      /project sandbox 论文ID 片段序号 [起:止] 从原文构造合成实验\n"
    "      /project design-gaps 数据集 机制 [监督] [成本] [鲁棒性]\n"
    "      /project evidence 论文ID 问题 返回前五个候选原段和精读定位码\n"
    "      /project tutor [条目ID 论文ID 片段序号 主题] 练习或恢复\n"
    "      /project tutor-answer 题码 数值 | tutor-retest 题号 重新测试\n"
    "      /project analogy 排除领域 研究问题 找外领域机制与验证条件\n"
    "      /project matrix-auto [栏目 ...] 自动取证，用 --help 查看修订命令\n"
    "      /project matrix-cell 论文ID 栏目 回查逐格证据与人工历史\n"
    "      /project weekly [YYYY-MM-DD] 自动生成该周组会提纲与实验对照\n"
    "      /project defense [条目ID ...] 开始或恢复训练 | defense-answer 题码 作答\n"
    "      /project asof YYYY-MM-DD[THH:MM:SS] [--diff] 按北京时间核对历史资料\n"
    "      /project read 论文ID sections [标题关键词]\n"
    "      /project watch 问题ID 栏目 关键词 | watches | unwatch 问题ID\n"
    "      /project scan 问题ID [all] 增量检查或重看全部匹配\n"
    "      /project feed 问题ID 判断ID 分类 间隔秒 次数 影响短语 预览订阅\n"
    "      /project feed-status 问题ID | feed-stop 问题ID 查看或停订\n"
    "      /project alias 原栏目 目标栏目 | unalias 原栏目 | aliases\n"
    "      /project fork 父项目ID 序号 分支名 | merge 分支ID [确认码]\n"
    "      /project materials 查看已登记的论文、实验和判断关系\n"
    "      /project resolve 分支条目ID 分支版本 父版本 合成正文\n"
    "      /project link 判断ID 当前版本 支持|反驳|限定|移除 来源ID 来源版本 理由\n"
    "      /project basis 判断ID [版本] | impact 来源ID | pending 查看待复核判断\n"
    "      /project explain 条目ID 查看本会话引用权限、失效路径和处理建议\n"
    "      /project overview 查看项目概览 | constraints 全部有效约束\n"
    "      /project recall 问题 按目标预览相关手记，不自动发送\n"
    "      /project choose 问题 本机挑选手记 | more 展开 | peek 1,3 对照全文\n"
    "      /project pick 1,3 预览所选 | send 确认发送\n"
    "      /project retire 条目ID 版本 原因 | retired 查看停用版本\n"
    "      /project ask 条目ID 问题 预览将发送的手记，下一行确认\n"
    "      /project add 类型 正文 | revise 条目ID 预期版本 正文 | history 条目ID\n"
    "类型："
    + "、".join(f"{label}({key})" for key, label in _KINDS.items())
    + "\n切换项目请先用 /new 新建会话。"
)


def prepare_question(store: ProjectStore, thread_id: str, argument: str) -> str:
    """只将用户选中的单条有效手记作为未核实背景。

    Parameters
    ----------
    store : ProjectStore
        当前研究项目库。
    thread_id : str
        发起提问的会话。
    argument : str
        条目 ID 和研究者本次问题。

    Returns
    -------
    str
        尚未发送的完整用户消息。禁止自动附带其他记录和资料快照。
    """
    current = store.current(thread_id)
    fields = argument.split(maxsplit=1)
    if not current or len(fields) != 2:
        raise ValueError("请先绑定项目，再输入 /project ask 条目ID 问题。")
    return note_prompt(store, thread_id, fields[1], key=fields[0])


def _entry(item: dict[str, Any]) -> str:
    """显示一条记录及修订所需的条目 ID 和版本。"""
    labels = item.get("labels", "")
    return (
        f"{labels + ' ' if labels else ''}[{_KINDS[item['kind']]}] "
        f"{item['id']} v{item['version']} "
        f"（会话 {item['thread_id']}）\n{item['text']}"
    )


def _history_entry(item: dict[str, Any]) -> str:
    """区分当前与历史修订，保留该版本的停用原因和依据入口。"""
    key, version = item["id"], item["version"]
    state = "当前版本" if item["current_version"] else "历史版本"
    lines = [f"{item['created_at']} UTC  [{state}] {_entry(item)}"]
    if item["retired_reason"]:
        lines.append(f"停用原因：{item['retired_reason']}")
    if item["has_basis"]:
        lines.append(f"查看该版登记：/project basis {key} {version}")
    return "\n".join(lines)


def _export(project: dict[str, str], items: list[dict[str, Any]]) -> str:
    """按研究类型输出最新版 Markdown，正文缩进保留原始文本。"""
    title = " ".join(project["name"].splitlines())
    blocks = [f"# {title}", f"项目 ID：{project['id']}", f"> {_NOTICE}"]
    if not items:
        blocks.append("暂无记录。")
    for kind, label in _KINDS.items():
        group = [item for item in items if item["kind"] == kind]
        if not group:
            continue
        blocks.append(f"## {label}")
        for item in group:
            labels = item.get("labels", "")
            blocks.append(
                f"- 条目 {item['id']} · 修订 v{item['version']} · "
                f"来源会话 {item['thread_id']}" + (f" · {labels}" if labels else "")
            )
            blocks.append(indent(item["text"], "      "))
    return "\n\n".join(blocks)


def _from_answer(
    store: ProjectStore, sessions: SessionStore, thread_id: str, selection: str
) -> str:
    """列出最近交付的候选项，仅按指定序号调取被裁剪的原始依据。"""
    state = sessions.get(thread_id) or {}
    result = state.get("result") or {}
    if (
        state.get("status") != "ready"
        or (state.get("verification") or {}).get("status") != "delivered"
        or not result.get("valid")
        or result.get("kind") != "answer"
    ):
        raise ValueError("当前会话没有可保存的已校验结构化回答。")
    if not selection:
        check_turn_access(store.path.parent, thread_id, state)
        rows = [
            f"{label} {number}  {entry[key]}"
            for label, field, key in (
                ("假设", "hypotheses", "idea"),
                ("发现", "claims", "text"),
            )
            for number, entry in enumerate(result.get(field, []), 1)
        ]
        return "\n".join(rows or ["最近回答没有结构化假设或发现。"])
    parts = selection.split()
    if len(parts) != 2 or not parts[1].isdecimal():
        raise ValueError(_HELP)
    kind = _ALIASES.get(parts[0], parts[0].lower())
    index = int(parts[1])
    hypotheses = result.get("hypotheses", [])
    if kind == "hypothesis" and 1 <= index <= len(hypotheses):
        evidence = state.setdefault("evidence", {})
        for key in hypotheses[index - 1]["basis"]:
            if key not in evidence:
                archived = sessions.get_evidence(thread_id, state["scope_id"], key)
                if archived:
                    evidence[key] = archived
    item = capture_answer(store, thread_id, state, kind, index)
    return f"已收录，重复保存沿用原条目。{_NOTICE}\n{_entry(item)}"


def project_command(
    store: ProjectStore,
    thread_id: str,
    argument: str,
    sessions: SessionStore | None = None,
) -> str:
    """解析并执行一条本地项目命令。

    Parameters
    ----------
    store : ProjectStore
        项目与条目版本存储。
    thread_id : str
        当前会话标识。
    argument : str
        去掉 /project 前缀后的输入，留空时查看当前项目。
    sessions : SessionStore, optional
        只在查询和保存最近交付的候选条目时使用。

    Returns
    -------
    str
        适合终端直接显示的纯文本。

    Raises
    ------
    ValueError
        参数错误或会话绑定状态不允许此操作。
    """
    parts = argument.strip().split(maxsplit=1)
    action = parts[0].lower() if parts else "status"
    rest = parts[1] if len(parts) == 2 else ""
    current = store.current(thread_id)
    if action in {"defense", "defense-answer"}:
        from papertrail.project_defense import defense_command

        return defense_command(store, thread_id, action, rest)
    if action in {"feed", "feed-save", "feed-stop", "feed-status"}:
        from papertrail.project_feed import feed_command

        return feed_command(store, thread_id, [action, *shlex.split(rest)])
    if action in {"weekly", "weekly-save"}:
        from papertrail.project_weekly import weekly_command

        return weekly_command(store, thread_id, action, rest)
    if action in {
        "record-run",
        "record-run-save",
        "show-run",
        "audit-run",
        "audit-run-save",
    }:
        return experiment_audit_command(store, thread_id, action, rest)
    if action in {"link", "basis", "impact", "pending", "explain"}:
        return claim_command(store, thread_id, action, rest)
    if action in {"recall", "retired", "retire"}:
        return memory_command(store, thread_id, action, rest)
    if action == "learn":
        if not current:
            raise ValueError("请先绑定研究项目。")
        return learn_command(store, current["id"], thread_id, rest)
    if action in {"brief", "brief-save"}:
        if not current:
            raise ValueError("请先绑定研究项目。")
        return brief_command(store, current, thread_id, action, rest)
    if action in {"review", "review-save", "reviews"}:
        if not current:
            raise ValueError("请先绑定研究项目。")
        return review_command(store, current["id"], thread_id, action, rest)
    if action == "fork":
        fields = rest.split(maxsplit=2)
        if current or len(fields) != 3 or not fields[1].isdecimal():
            raise ValueError("请用 /new 后输入 /project fork 父项目ID 序号 分支名")
        branch = fork(store, thread_id, fields[0], int(fields[1]), fields[2])
        return f"已绑定分支 {branch['name']}（{branch['id']}），父项目未改变。"
    if action == "resolve":
        fields = rest.split(maxsplit=3)
        if len(fields) != 4 or not all(x.isdecimal() for x in fields[1:3]):
            raise ValueError(_HELP)
        resolve(store, thread_id, fields[0], int(fields[1]), int(fields[2]), fields[3])
        return "已写入分支，请在父项目重新预览合并。"
    if action == "materials" and not rest:
        from papertrail.project_branch_materials import materials_command

        return materials_command(store, thread_id)
    if action == "merge":
        args = rest.split()
        if len(args) not in (1, 2):
            raise ValueError(_HELP)
        plan = merge(store, thread_id, *args)
        if plan["applied"]:
            notice = (
                f"已合并 {len(plan['changes'])} 条，分支和父项目历史均保留。"
                "跨分支的依据需用 /project pending 核对。"
            )
            return "\n".join([notice, *plan.get("mapped", [])])
        lines = [f"分支 {plan['branch']} → {plan['parent']}，派生于 #{plan['through']}"]
        for group, label in (("changes", "待合并"), ("conflicts", "冲突")):
            for change in plan[group]:
                target = change["target"]
                entry = change["entry"]
                if change.get("source_kind") == "paper":
                    hidden = "论文摘录已隐藏，请回原项目按授权范围核对。"
                    entry = dict(entry, text=hidden)
                    if target:
                        target = dict(target, text=hidden)
                if target:
                    lines.append(f"父项目（基线 v{change['base']}） · {_entry(target)}")
                lines.append(f"{label} · {_entry(entry)}")
                lines.append(
                    f"来源轮次 {change['turn'] or '手记'} · 首版依据 "
                    + ("、".join(change["evidence"]) or "无")
                )
        lines.extend(plan.get("materials", []))
        if plan["conflicts"]:
            lines.append("整批暂停。请在分支用 /project resolve 手动解决冲突。")
        elif plan["changes"]:
            lines.append(f"确认全部合并：/project merge {args[0]} {plan['token']}")
        else:
            lines.append("暂无待合并的变化。")
        return "\n".join(lines)
    if action == "list" and not rest:
        rows = []
        for project in store.list_projects():
            mark = "（当前）" if current and current["id"] == project["id"] else ""
            rows.append(f"{project['id']}  {project['name']}{mark}")
        return "\n".join(rows or ["暂无研究项目。", _HELP])
    if action == "create" and rest:
        if current:
            raise ValueError("当前会话已绑定项目，请先用 /new 新建会话。")
        project = store.create(rest, thread_id=thread_id)
        return f"已创建并绑定项目 {project['name']}（{project['id']}）\n{_NOTICE}"
    if action == "use" and len(rest.split()) == 1:
        if current and current["id"] != rest:
            raise ValueError("当前会话已绑定其他项目，请先用 /new 新建会话。")
        store.bind(thread_id, rest)
        return f"当前会话已绑定项目 {rest}。\n" + project_overview(store, thread_id)
    if action in {"overview", "constraints"} and not rest:
        if not current:
            raise ValueError("请先绑定研究项目。")
        return project_overview(
            store, thread_id, constraints_only=action == "constraints"
        )
    if action == "status" and not rest:
        if current is None:
            return f"当前会话尚未绑定研究项目。\n{_NOTICE}\n{_HELP}"
        entries = review_entries(store, current["id"], thread_id)
        body = "\n".join(_entry(row) for row in entries) or "暂无记录。"
        return f"{current['name']}（{current['id']}）\n{_NOTICE}\n{body}\n{_HELP}"
    if action in {"save", "candidates"}:
        if sessions is None or bool(rest) != (action == "save"):
            raise ValueError(_HELP)
        return _from_answer(store, sessions, thread_id, rest)
    if action in {"matrix", "gaps", "cell", "alias", "unalias", "aliases"}:
        if current is None:
            raise ValueError("请先绑定研究项目。")
        project_id = current["id"]
        args = shlex.split(rest) if '"' in rest else rest.split()
        if any(not field.strip() for field in args):
            raise ValueError(_HELP)
        if action == "aliases" and not args:
            aliases = store.column_aliases(project_id)
            return (
                "\n".join(f"{k} → {v}" for k, v in aliases.items()) or "暂无栏目映射。"
            )
        if action in {"alias", "unalias"}:
            if len(args) != (2 if action == "alias" else 1):
                raise ValueError(_HELP)
            target = args[1] if action == "alias" else None
            store.set_column_alias(project_id, thread_id, args[0], target)
            return "已更新当前项目的栏目映射，原始记录未改动。"
        if action == "cell" and len(args) == 2:
            return research_matrix(
                store, project_id, args[1:], thread=thread_id, paper_id=args[0]
            )
        if action in {"matrix", "gaps"}:
            return research_matrix(
                store, project_id, args, thread=thread_id, gaps=action == "gaps"
            )
        raise ValueError(_HELP)
    if action == "export":
        if rest:
            raise ValueError(_HELP)
    elif action == "timeline":
        if rest:
            raise ValueError(_HELP)
    elif (
        action not in {"add", "revise", "history", "source", "check", "at"} or not rest
    ):
        raise ValueError(_HELP)
    if current is None:
        raise ValueError("请先用 /project create 名称 或 /project use ID 绑定。")
    project_id = current["id"]
    if action in {"timeline", "at"}:
        if action == "at" and not rest.isdecimal():
            raise ValueError(_HELP)
        events = store.timeline(
            project_id, int(rest) if rest else None, thread_id=thread_id
        )
        lines = [
            f"#{row['sequence']} · {row['created_at']} UTC · {_entry(row)}"
            for row in events
        ]
        return _NOTICE + "\n" + ("\n".join(lines) or "暂无记录。")
    if action == "check":
        if rest == "all":
            snapshot = {
                "evidence": store.evidence_index(project_id, thread_id=thread_id)
            }
        else:
            snapshot = store.snapshot(project_id, rest, thread_id=thread_id)
        rows = review_source(store.path.with_name("library.sqlite3"), snapshot)
        return "\n".join(["仅核对首版与本机索引，不判断结论是否成立。", *rows])
    if action == "source":
        source = store.snapshot(project_id, rest, thread_id=thread_id)
        rows = [
            f"首版依据 · 轮次 {source['turn_id']} · 范围 {source['scope_id']}",
            "首版快照不代表修订后仍适用。",
        ]
        if transfer := source.get("transfer"):
            rows.append(f"原始发现轮次 · {transfer['origin_turn']}")
            for key, label, field in (
                ("finding", "来源发现", "method"),
                ("question", "目标问题", "problem"),
            ):
                item_id = transfer[key]
                version = transfer["versions"][item_id]
                try:
                    latest = store.history(project_id, item_id)[-1]["version"]
                except ValueError:
                    status = "当前项目仅有历史快照"
                else:
                    status = "版本一致" if latest == version else f"已修订至 v{latest}"
                rows.append(
                    f"{label} [{item_id} v{version}] · {status} · {transfer[field]}"
                )
            rows.append(f"迁移前提 · {transfer['premise']}")
            if "review_seq" in transfer:
                seq = transfer["review_seq"]
                rows.append(f"迁移时人工复核 #{seq}" if seq else "迁移时尚无人工复核。")
                latest = store.latest_review(project_id, transfer["finding"])
                if latest and latest["seq"] != seq:
                    rows.append("迁移后人工复核已更新，请重新核对。")
                if latest:
                    rows.append(f"/project reviews {transfer['finding']}")
        for entry in source["evidence"]:
            rows.append(
                f"{entry.get('title', '')} · {entry['chunk_id']} · "
                f"页 {entry.get('page') or '未知'}\n"
                f"{entry.get('text') or '仅保留定位信息'}\n"
                f"SHA256 {entry.get('sha256') or '无文本'}"
            )
        if not source["evidence"]:
            rows.append("尚无文献依据。")
        return "\n".join(rows)
    if action == "export":
        return _export(current, review_entries(store, project_id, thread_id))
    if action == "history" and len(rest.split()) == 1:
        history = review_entries(store, project_id, thread_id, rest)
        body = "\n".join(_history_entry(item) for item in history)
        return f"{_NOTICE}\n{body}"
    if action == "add":
        fields = rest.split(maxsplit=1)
        kind = _ALIASES.get(fields[0], fields[0].lower())
        if len(fields) != 2 or kind not in _KINDS:
            raise ValueError(_HELP)
        item = store.add(project_id, kind, fields[1], thread_id)
        return f"已添加。{_NOTICE}\n{_entry(item)}"
    if action == "revise":
        fields = rest.split(maxsplit=2)
        if len(fields) != 3 or not fields[1].isdecimal() or int(fields[1]) < 1:
            raise ValueError("预期版本应为正整数。\n" + _HELP)
        item = store.revise(project_id, fields[0], int(fields[1]), fields[2], thread_id)
        impact = claim_command(store, thread_id, "impact", item["id"])
        suffix = f"\n{impact}" if "待复核" in impact else ""
        return f"已修订。{_NOTICE}\n{_entry(item)}{suffix}"
    raise ValueError(_HELP)
