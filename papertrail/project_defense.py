"""本机答辩训练。项目库只记录当前题目、材料版本和上次检查项。"""

from __future__ import annotations

import json
import re
import secrets
import sqlite3
from decimal import Decimal, InvalidOperation
from typing import Any

from papertrail.experiment_log import _NUMBER
from papertrail.finding_review import _hash
from papertrail.project_experiment_audit import _snapshot
from papertrail.projects import ProjectStore, register_snapshot_access

_HELP = (
    "用法：/project defense 条目ID [材料ID ...]，最多 6 条，含至多两条登记实验。\n"
    "/project defense 恢复当前题，/project defense-answer 题码 完整作答。"
)
_SCHEMA = """CREATE TABLE IF NOT EXISTS defense_practice (
    thread_id TEXT PRIMARY KEY REFERENCES project_threads(thread_id),
    project_id TEXT NOT NULL REFERENCES projects(id),
    selection TEXT NOT NULL, digest TEXT NOT NULL, token TEXT NOT NULL,
    attempts INTEGER NOT NULL, gaps TEXT NOT NULL
)"""
_FIELDS = (
    ("dataset", "数据集", "数据集|数据域", "在同一数据集重跑双方"),
    ("dataset_version", "数据版本", "数据版本|版本", "锁定同一数据版本"),
    ("split", "划分", "划分|拆分|测试集|验证集", "共享训练和评估划分"),
    ("metric", "指标", "指标|度量", "用同一指标重新评分"),
    ("epochs", "训练轮数", "轮数|轮次|预算|训练时长|轮|epoch", "固定相同训练轮数"),
    ("seed", "种子", "种子|seed", "用相同随机种子配对"),
)
_QUESTIONS = {
    "因果越界": "材料能排除哪些替代解释？请把观察与因果判断分开。",
    "过度推广": "哪个数据集或失败样例还没有覆盖？请缩小结论范围。",
    "数值不符": "逐项核对所引实验行，指标原值各是多少？",
    "引用缺口": "哪条材料支持哪一句观察？请在观察旁标出对应编号。",
    "对照缺口": "除了方法，两组还改变了什么？怎样补齐公平对照？",
    "结论边界": "请说出材料能够直接支持的观察和目前不能确定的部分。",
    "补实验": "下一次只改变哪个因素？请写出固定条件和对照组。",
    "可证伪性": "假如补实验没有复现差异，你会如何修订判断？请给出撤回条件。",
    "稳健性": "改用另一批随机种子或独立数据时，怎样判断结果是否稳定？",
}
Row = dict[str, Any]


def _materials(
    db: sqlite3.Connection, project: str, ids: list[str]
) -> tuple[list[str], dict[int, Row], str]:
    """逐项在同一事务内核对显式选择的项目手记，不读取论文或源日志。"""
    if not 1 <= len(ids) <= 6 or len(set(ids)) != len(ids):
        raise ValueError(_HELP)
    lines = []
    runs = {}
    versions = []
    for i, key in enumerate(ids, 1):
        if not re.fullmatch("[a-f0-9]{12}", key):
            raise ValueError(_HELP)
        item = ProjectStore._latest(db, project, key)
        version = item["version"]
        ProjectStore._check_snapshot(db, key)
        if db.execute(
            """SELECT 1 FROM retired_notes WHERE item_id=? AND version=?
               UNION ALL SELECT 1 FROM pending_claims WHERE project_id=? AND id=?""",
            (key, version, project, key),
        ).fetchone():
            raise ValueError("材料已停用或依据待复核，请重新选择。")
        if db.execute(
            "SELECT 1 FROM item_snapshots WHERE item_id=?", (key,)
        ).fetchone():
            raise ValueError("本地答辩不展开论文快照，请选择独立手记或登记实验。")
        row = db.execute(
            "SELECT * FROM experiment_snapshots WHERE item_id=? AND project_id=?",
            (key, project),
        ).fetchone()
        label = f"[{i}] {key} v{version}"
        if row:
            if row["version"] != version or len(runs) == 2:
                raise ValueError("请选至多两条未修订的登记实验。")
            data = _snapshot(row)
            run = dict(data["fields"])
            if data["manual_version"]:
                run["dataset_version"] = data["manual_version"]
            runs[i] = run
            origin = "（版本人工补录）" if data["manual_version"] else ""
            lines.append(
                f"{label} · {run['method']} · {run['dataset']} "
                f"{run['dataset_version'] or '未知版本'}{origin} · {run['split']} · "
                f"{run['epochs']} 轮 · 种子 {run['seed']} · {run['metric']} "
                f"{run['value']} · 第 {row['line']} 行 · /project show-run {key}"
            )
        else:
            text = " ".join(item["text"].split())
            lines.append(
                f"{label} · 手记 · {text[:280]}" + ("…" if len(text) > 280 else "")
            )
        versions.append((item, row["source_json"] if row else None))
    return lines, runs, _hash(versions)


def _control(runs: dict[int, Row]) -> tuple[list[str], list[str], list[str]]:
    """两行按登记字段逐项对照，不推断未登记的实施条件。"""
    facts, patterns, remedies = [], [], []
    if len(runs) == 2:
        (a, left), (b, right) = runs.items()
        for field, title, pattern, remedy in _FIELDS:
            x, y = left[field], right[field]
            if x == y and x != "":
                continue
            facts.append(
                f"{title} [{a}] {x if x != '' else '未知'} / "
                f"[{b}] {y if y != '' else '未知'}"
            )
            patterns.append(pattern)
            remedies.append(remedy)
        if left["method"] == right["method"]:
            facts.append("两行方法相同，不能据此比较不同方法")
            patterns.append("同一方法|方法相同|缺少基线")
            remedies.append("补入独立基线方法")
    else:
        facts.append("未选齐两条登记实验，无法自动核对对照条件")
    return facts, patterns, remedies


def _citations(answer: str, count: int, runs: dict[int, Row]) -> list[str]:
    """将显式引用映射到本题编号，登记指标按十进制原值核对。"""
    cited = set()
    gaps = []
    for ref in re.finditer(r"\[(\d{1,6})\](?:\s*[=＝]\s*([^\s\[]*))?", answer):
        index = int(ref[1])
        if index not in range(1, count + 1):
            gaps.append("引用缺口")
            continue
        if index in runs:
            number = _NUMBER.match(ref[2] or "")
            try:
                if (
                    not number
                    or re.match(r"[.\dEe%％+\-*/×÷=]", ref[2][number.end() :])
                    or (Decimal(number[0]) != Decimal(runs[index]["value"]))
                ):
                    gaps.append("数值不符")
                    continue
            except InvalidOperation:
                gaps.append("数值不符")
                continue
        cited.add(index)
    if not cited or not set(runs).issubset(cited):
        gaps.append("引用缺口")
    return gaps


def _diagnose(answer: str, count: int, runs: dict[int, Row]) -> list[str]:
    """对本次完整回答重新检查。否定语只作用于邻近短语，避免掩盖后续断言。"""
    text = re.sub(r"\s+", "", answer.lower())
    denial = (
        r"(?:不能|不可|不应|未能|并非|不是|尚未|不|无法|难以|不足以|没有证据)"
        r"(?:直接|单独|据此|完全|简单|就|将其|把提升|将提升|把增益|将增益)*"
    )
    cause = (
        r"(?:证明|说明|表明|归因|归功于|导致|造成|源自|带来|得益于|"
        r"存在因果|有因果|因为|必然|一定是)"
    )
    unguarded = re.sub(denial + r"(?:证明|说明|表明)[^，。；,;但]{0,28}", "", text)
    unguarded = re.sub(denial + cause, "", unguarded)
    gaps = []
    if re.search(
        r"归因于|归功于|导致|造成|源自|带来|得益于|存在因果|有因果|"
        r"必然|一定是|证明.{0,14}(?:提升|改善|有效|优于|因果|更好)|"
        r"(?:提升|改善|增益).{0,6}因为",
        unguarded,
    ):
        gaps.append("因果越界")
    if re.search(
        r"(?:所有|全部|任何|任意)数据集.{0,8}(?:有效|最优|提升|领先)|总是有效|普遍最优",
        re.sub(denial + r"(?:所有|全部|任何|任意)数据集", "", unguarded),
    ):
        gaps.append("过度推广")
    gaps.extend(_citations(answer, count, runs))
    _, patterns, _ = _control(runs)
    contrast = (
        r"不同|不等|不一致|不匹配|不公平|混杂|差异|未知|缺少|未控制|"
        r"无法比较|未对齐|不相同|不一样|不能比较|无法核对|缺失|方法相同|同一方法"
    )
    clauses = re.split(r"[，。；,;]", text)
    if any(
        not any(re.search(p, c) and re.search(contrast, c) for c in clauses)
        for p in patterns
    ):
        gaps.append("对照缺口")
    if not re.search(
        denial
        + cause
        + r"|仅(?:能|限|说明|观察|看到|是)|只(?:能|说明|观察|看到)"
        + r"|相关性|待验证|证据不足|暂不归因|不代表|不能确定|尚不清楚",
        text,
    ):
        gaps.append("结论边界")
    if not re.search(
        r"补跑|重跑|复现|复测|重测|配对|对照|消融|固定|保持|控制|补做|复验|补齐|重新评估|重新训练",
        text,
    ):
        gaps.append("补实验")
    if not re.search(
        r"(?:如果|假如|若|一旦|当).{1,70}(?:撤回|放弃|推翻|收回|否定|修订|撤销|下调|不再|拒绝)",
        text,
    ):
        gaps.append("可证伪性")
    if not re.search(
        r"多(?:个|组)?(?:随机)?种子|不同(?:随机)?种子|跨种子|独立数据|重复实验|置信区间|方差|标准差",
        text,
    ):
        gaps.append("稳健性")
    return list(dict.fromkeys(gaps))


def _render(
    lines: list[str], runs: dict[int, Row], token: str, attempts: int, gaps: list[str]
) -> str:
    """展示可回查依据、当前反馈和下一问，不把手记标记为已经核实。"""
    blocks = [
        f"本机答辩 · 已作答 {attempts} 次 · 规则提示，未核实语义或实验执行。",
        *lines,
    ]
    if not attempts:
        blocks.append(
            "初问：围绕 [1]，哪些观察有依据？能否据此归因？如何检验其他解释？"
        )
    else:
        facts, _, remedies = _control(runs)
        if gaps:
            blocks.append("待补：" + "、".join(gaps))
        elif len(runs) < 2:
            blocks.append("尚缺成对登记实验，不能核对对照和指标。")
        else:
            blocks.append("本轮清单已覆盖，仍需人工核对。")
        blocks.append(
            "对照核查："
            + ("；".join(facts) or "登记条件未见差异，仍须核查代码、配置和选模。")
        )
        if len(runs) < 2:
            remedies.append("补登基线和候选的同条件实验行，再以两条编号开题")
        if not remedies:
            remedies.append("保持训练设置一致，只替换待检验模块，做消融")
        if "稳健性" in gaps:
            remedies.append("预先固定多个种子，报告逐对差异和波动")
        blocks.append("补实验建议：" + "，".join(remedies) + "。")
        blocks.append(
            "追问："
            + (
                _QUESTIONS[gaps[0]]
                if gaps
                else "请从反方提出一个仍未排除的解释，再选新材料开题。"
            )
        )
    blocks.append("每轮提交完整修订稿，手记引用用 [1]，登记实验用 [编号]=指标原值。")
    blocks.append(f"/project defense-answer {token} 完整作答")
    return "\n".join(blocks)


def defense_command(store: ProjectStore, thread_id: str, action: str, rest: str) -> str:
    """开题、恢复或提交一次本地答辩。写事务保证同一题码最多接受一次。

    Parameters
    ----------
    store, thread_id
        研究项目库及当前绑定会话。
    action, rest
        defense 后给出所选条目或留空恢复；defense-answer 接题码和完整回答。
    """
    if action not in {"defense", "defense-answer"}:
        raise ValueError(_HELP)
    answer = action == "defense-answer"
    args = rest.split(maxsplit=1) if answer else rest.split()
    if answer and (len(args) != 2 or not 1 <= len(args[1].strip()) <= 4000):
        raise ValueError("请提交题码和 1–4000 字的完整回答。")
    with store._transaction(write=True) as db:
        bound = db.execute(
            "SELECT project_id FROM project_threads WHERE thread_id=?", (thread_id,)
        ).fetchone()
        if not bound:
            raise ValueError("请先绑定研究项目。")
        project = bound[0]
        register_snapshot_access(db, store.path.parent, thread_id)
        db.execute(_SCHEMA)
        attempts, gaps = 0, []
        progress = ""
        if answer or not args:
            state = db.execute(
                "SELECT * FROM defense_practice WHERE project_id=? AND thread_id=?",
                (project, thread_id),
            ).fetchone()
            if not state:
                raise ValueError(_HELP)
            if answer and args[0] != state["token"]:
                raise ValueError("题码已失效，请用 /project defense 恢复。")
            ids = state["selection"].split()
            lines, runs, digest = _materials(db, project, ids)
            if digest != state["digest"]:
                raise ValueError("材料版本已变，请重新开题。")
            attempts = state["attempts"]
            gaps = json.loads(state["gaps"])
            if not answer:
                return _render(lines, runs, state["token"], attempts, gaps)
            current = _diagnose(args[1], len(ids), runs)
            cleared = [label for label in gaps if label not in current]
            if cleared:
                progress = "本次未再触发：" + "、".join(cleared) + "\n"
            attempts += 1
            gaps = current
        else:
            ids = args
            lines, runs, digest = _materials(db, project, ids)
        token = secrets.token_hex(8)
        db.execute(
            """INSERT INTO defense_practice VALUES(?,?,?,?,?,?,?)
               ON CONFLICT(thread_id) DO UPDATE SET project_id=excluded.project_id,
               selection=excluded.selection, digest=excluded.digest,
               token=excluded.token,
               attempts=excluded.attempts, gaps=excluded.gaps""",
            (
                thread_id,
                project,
                " ".join(ids),
                digest,
                token,
                attempts,
                json.dumps(gaps),
            ),
        )
        return progress + _render(lines, runs, token, attempts, gaps)
