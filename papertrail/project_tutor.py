"""从授权片段选取概念路线，按本会话的客观题实答安排补习和重测。"""

from __future__ import annotations

import json
import re
import secrets
import sqlite3
from dataclasses import dataclass
from fractions import Fraction

from papertrail.finding_review import _hash
from papertrail.project_reading import _hash as _reading_hash
from papertrail.project_reading import reading_passages, selection_command
from papertrail.projects import ProjectStore

_HELP = (
    "用法：/project tutor 条目ID 论文ID 片段序号 [分类指标|对照实验|损失权重]\n"
    "/project tutor 恢复，/project tutor-answer 题码 数值，"
    "/project tutor-retest [已通过的主概念序号] 重测。"
)
_SCHEMA = """CREATE TABLE IF NOT EXISTS tutor_progress(
    thread_id TEXT NOT NULL, project_id TEXT NOT NULL, digest TEXT NOT NULL,
    item_id TEXT NOT NULL, paper_id TEXT NOT NULL, position INTEGER NOT NULL,
    topic TEXT NOT NULL, token TEXT, scores TEXT NOT NULL,
    PRIMARY KEY(thread_id,digest),
    FOREIGN KEY(project_id,thread_id) REFERENCES project_threads(project_id,thread_id),
    FOREIGN KEY(project_id,item_id) REFERENCES research_items(project_id,id)
)"""
_TOPICS = {
    "分类指标": (
        r"查准率|查全率|召回率|精确率|分类指标|\b(?:precision|recall)\b|"
        r"(?<![A-Za-z0-9])F[-_ ]?1(?!\d)"
    ),
    "对照实验": (
        r"基线|消融|对照实验|训练轮数|随机种子|"
        r"\b(?:baseline|ablation|epochs?|seeds?)\b"
    ),
    "损失权重": r"损失|加权目标|λ\s*L|\bloss(?:es)?\b",
}
# 两个前置概念都通过，才进入最后一个综合概念。后三项是逐项对应的补习。
_NODES = {
    "分类指标": ("查准率", "查全率", "F1", "预测阳性数", "真实阳性数", "错例总数"),
    "对照实验": (
        "同条件配对",
        "有向差值",
        "配对均差",
        "预算核对",
        "差值方向",
        "有效配对数",
    ),
    "损失权重": ("加权分量", "局部导数", "总梯度", "分数乘法", "线性系数", "梯度相加"),
}
_STALE = "条目、片段或题目已变化，请用完整的 /project tutor 命令重开。"


@dataclass(frozen=True)
class _Problem:
    """现场生成的练习及本轮计算依据，不把数值当成论文报告。"""

    prompt: str
    expected: Fraction | int
    why: str


def _problem(topic: str, node: int, attempt: int) -> _Problem:
    r"""同一节点用不同参数出题，前后两次改变输入和目标值。

    Notes
    -----
    .. math::
       P=\frac{TP}{TP+FP},\ R=\frac{TP}{TP+FN},\
       F_1=\frac{2TP}{2TP+FP+FN},\
       \bar d=\frac{\sum_{s\in S}(B_s-A_s)}{|S|},\
       \frac{d(A+\lambda B)}{dx}=A'+\lambda B'.
    """
    k = attempt % 7
    if topic == "分类指标":
        tp, fp, fn = 6 + k, 2, 4
        context = f"TP={tp}，FP={fp}，FN={fn}。"
        return (
            _Problem(
                context + "查准率是多少？",
                Fraction(tp, tp + fp),
                "分母是预测阳性数，P=TP/(TP+FP)",
            ),
            _Problem(
                context + "查全率是多少？",
                Fraction(tp, tp + fn),
                "分母是真实阳性数，R=TP/(TP+FN)",
            ),
            _Problem(
                context + "正类 F1 是多少？",
                Fraction(2 * tp, 2 * tp + fp + fn),
                "F1=2TP/(2TP+FP+FN)",
            ),
            _Problem(context + "预测阳性共有几个？", tp + fp, "预测阳性数等于 TP+FP"),
            _Problem(context + "真实阳性共有几个？", tp + fn, "真实阳性数等于 TP+FN"),
            _Problem(
                f"FP={2 + k}，FN=4。错例总数是多少？", 6 + k, "错例总数等于 FP+FN"
            ),
        )[node]
    if topic == "损失权重":
        n = 2 + k
        return (
            _Problem(f"λ=1/{n}，L=3。λL 是多少？", Fraction(3, n), "权重乘以损失"),
            _Problem(f"T={n}L，L 是变量。dT/dL 是多少？", n, "对 L 求导，保留常数系数"),
            _Problem(
                f"T=A+{n}B，dA/dx=3，dB/dx=-2。dT/dx 是多少？",
                3 - 2 * n,
                "dT/dx=dA/dx+λ·dB/dx",
            ),
            _Problem(
                f"把 5 等分成 {n} 份，每份是多少？", Fraction(5, n), "总量除以份数"
            ),
            _Problem(
                f"y={n}x，x 增加 1 时 y 增加多少？", n, "增量等于系数乘以输入增量"
            ),
            _Problem(
                f"两个分量对 x 的导数为 {n} 和 -1，和的导数是多少？",
                n - 1,
                "保留符号相加",
            ),
        )[node]
    candidates = [(50, 7), (100, 7), (50, 8)]
    shift = attempt % 3
    candidates = candidates[shift:] + candidates[:shift]
    choices = "、".join(f"{i}号 {a}轮种子{b}" for i, (a, b) in enumerate(candidates, 1))
    n = 2 + k
    return (
        _Problem(
            f"基线 50轮种子7。{choices}。其余条件一致，可配对的是几号？",
            candidates.index((50, 7)) + 1,
            "训练轮数和种子都要一致",
        ),
        _Problem(
            f"同一条件下 A=80，B={78 - k}。B 减 A 是多少？",
            -n,
            "按指定顺序相减，保留负号",
        ),
        _Problem(
            f"同条件种子1的 A/B 为 80/{82 + k}，种子2 为 70/69，种子3仅有 B=99。"
            "有效配对的 B 减 A 的平均值是多少？",
            Fraction(k + 1, 2),
            "排除缺侧的种子3，再平均两个差值",
        ),
        _Problem(
            f"A 训练 50 轮，B 训练 {50 + n} 轮。B 多训练几轮？", n, "候选轮数减基线轮数"
        ),
        _Problem(f"A={n}，B=0。B 减 A 是多少？", -n, "B 在前，A 在后"),
        _Problem(
            f"共 {n + 1} 个种子，只有一个缺基线，其余均完整且可比。有几对？",
            n,
            "缺基线的种子不能配对",
        ),
    )[node]


def _number(text: str) -> Fraction:
    """只接受有限长度的十进制、分数或百分数，不执行表达式。"""
    if not re.fullmatch(r"[+-]?\d{1,9}(?:/\d{1,9}|(?:\.\d{1,9})?%?)?", text):
        raise ValueError("请输入数值、分数或百分数，例如 0.75、3/4 或 75%。")
    try:
        return Fraction(text.rstrip("%")) / (100 if text.endswith("%") else 1)
    except ZeroDivisionError:
        raise ValueError("分母不能为零。") from None


def _context(
    store: ProjectStore,
    db: sqlite3.Connection,
    project: str,
    thread: str,
    key: str,
    paper: str,
    pos: int,
    topic: str,
    allowed: list[str] | None,
) -> tuple[str, str, int, str, str]:
    """先授权再打开当前论文，绑定所选片段和最新有效条目，不复制原文。"""
    if not re.fullmatch("[0-9a-f]{12}", key) or not re.fullmatch(
        r"[A-Za-z0-9_.-]{1,128}", paper
    ):
        raise ValueError(_HELP)
    if allowed is not None and paper not in allowed:
        raise ValueError("论文不在当前资料范围内。")
    meta = db.execute(
        """SELECT r.version,m.status FROM item_revisions r
           LEFT JOIN learning_marks m ON m.item_id=r.id AND m.version=r.version
                AND m.thread_id=? AND m.project_id=r.project_id
           WHERE r.project_id=? AND r.id=? ORDER BY r.version DESC LIMIT 1""",
        (thread, project, key),
    ).fetchone()
    if not meta:
        raise ValueError("当前项目中没有该条目。")
    store._check_snapshot(db, key)
    version = meta["version"]
    if db.execute(
        """SELECT 1 FROM retired_notes WHERE item_id=? AND version=?
           UNION ALL SELECT 1 FROM pending_claims WHERE project_id=? AND id=?""",
        (key, version, project, key),
    ).fetchone():
        raise ValueError("条目已停用或依据待复核。")
    rows = reading_passages(store, paper, allowed)
    if not 1 <= pos <= len(rows):
        raise ValueError("片段序号超出本篇范围。")
    row = rows[pos - 1]
    hits = {
        name: match
        for name, pattern in _TOPICS.items()
        if (match := re.search(pattern, row["text"], re.I))
    }
    if not hits or (topic and topic not in hits):
        raise ValueError("本段未命中对应概念，请另选片段。" + _HELP)
    if not topic and len(hits) > 1:
        raise ValueError("本段涉及多个主题，请明确指定：" + "、".join(hits))
    chosen = topic or next(iter(hits))
    begin, stop = hits[chosen].span()
    reference = selection_command(
        _reading_hash([project, thread, rows]), paper, pos, begin, stop, "入门"
    )
    return (
        chosen,
        _hash(["tutor-v1", project, key, version, paper, pos, row, chosen]),
        version,
        meta["status"] or "未自评",
        reference,
    )


@dataclass
class _Score:
    """仅保留练习统计，重测保留历史次数。"""

    attempts: int = 0
    streak: int = 0
    passed: bool = False


def _restore(raw: str) -> list[_Score]:
    """拒绝损坏或缺项的学习记录，保留原始状态供排查。"""
    try:
        rows = json.loads(raw)
        if not isinstance(rows, list) or len(rows) != 6:
            raise ValueError
        scores = []
        for row in rows:
            score = _Score(row["attempts"], row["streak"], row["passed"])
            if (
                type(score.passed) is not bool
                or type(score.attempts) is not int
                or type(score.streak) is not int
                or not 0 <= score.streak <= score.attempts
                or (score.passed and (score.streak or not score.attempts))
            ):
                raise ValueError
            scores.append(score)
        return scores
    except (ValueError, TypeError, KeyError, RecursionError):
        raise ValueError("学习记录损坏，未覆盖旧进度。") from None


def _route(scores: list[_Score]) -> list[int]:
    """列出尚未通过的节点。连续两错先练基础项，完成后再测原概念。"""
    path = []
    for i in range(3):
        if scores[i].passed:
            continue
        if scores[i].streak >= 2 and not scores[i + 3].passed:
            path.append(i + 3)
        path.append(i)
    return path


def _answer(topic: str, scores: list[_Score], raw: str) -> str:
    r"""按 \(|x-y|\le 0.0005\) 检查答案，反馈只针对刚刚做过的题。"""
    path = _route(scores)
    if not path:
        raise ValueError("本轮已完成，请使用 /project tutor-retest。")
    node = path[0]
    score = scores[node]
    task = _problem(topic, node, score.attempts)
    submitted = _number(raw)
    tolerance = Fraction(1, 2000)
    correct = abs(submitted - task.expected) <= tolerance
    score.attempts += 1
    score.passed = correct
    score.streak = 0 if correct else score.streak + 1
    label = _NODES[topic][node]
    if correct:
        return f"通过 · {label}。{task.why}。"
    if node < 3:
        scores[node + 3].passed = False
    hint = ""
    if topic == "分类指标" and node in (0, 1):
        swapped = _problem(topic, 1 - node, score.attempts - 1)
        if abs(submitted - swapped.expected) <= tolerance:
            hint = f"所答值与同题的{_NODES[topic][1 - node]}一致，检查分母。"
    elif topic == "对照实验" and node in (1, 2):
        if abs(submitted + task.expected) <= tolerance:
            hint = "所答值符号相反，检查基线与候选的顺序。"
    return f"未通过 · {label}。{hint}上一题应为 {task.expected}，{task.why}。"


def _render(
    key: str,
    version: int,
    reference: str,
    topic: str,
    mark: str,
    scores: list[_Score],
    token: str,
) -> str:
    """展示自评、实答和调整理由，并明确练习是合成例题。"""
    names = _NODES[topic]
    path = _route(scores)
    lines = [
        f"个人路线 · {key} v{version} · {topic} · 自评 {mark}",
        f"前置关系：1 {names[0]} + 2 {names[1]} → 3 {names[2]}。",
        "回读触发本路线的概念位置",
        reference,
        "主概念实答："
        + "、".join(
            f"{names[i]} {s.attempts} 次" + ("已通过" if s.passed else "待测")
            for i, s in enumerate(scores[:3])
        ),
    ]
    if any(s.streak for s in scores[:3]) and mark == "已掌握":
        lines.append("自评与实答不一致，按错题安排复习，原自评不变。")
    for i, s in enumerate(scores[:3]):
        if s.streak >= 2:
            action = (
                "基础练习已通过，回到原概念"
                if scores[i + 3].passed
                else f"先补 {names[i + 3]}"
            )
            lines.append(f"反复困难 · {names[i]} 连错 {s.streak} 次，{action}。")
    if not path:
        lines.extend(
            ["剩余 0 步 · 本组练习通过，未核实整篇理解。", "/project tutor-retest"]
        )
    else:
        lines.append(f"剩余 {len(path)} 步 · " + " → ".join(names[i] for i in path))
        i = path[0]
        task = _problem(topic, i, scores[i].attempts)
        lines.extend(
            [
                f"合成练习 · {names[i]} · {task.prompt}",
                "可答分数或数值，小数请至少保留三位或给出精确值。",
                f"/project tutor-answer {token} 数值",
            ]
        )
    return "\n".join(lines)


def tutor_command(
    store: ProjectStore, thread_id: str, args: list[str], allowed: list[str] | None
) -> str:
    """打开授权论文的本地练习，恢复、重测或提交当前答案。

    Parameters
    ----------
    store, thread_id
        已绑定的项目库和当前会话。
    args
        终端分词后的 tutor、tutor-answer 或 tutor-retest 命令及参数。
    allowed
        当前会话可读论文列表，空列表拒绝读取，None 表示未限定。
    """
    if not args or len(args) not in {
        "tutor": (1, 4, 5),
        "tutor-answer": (3,),
        "tutor-retest": (1, 2),
    }.get(args[0], ()):
        raise ValueError(_HELP)
    opening = args[0] == "tutor" and len(args) > 1
    with store._transaction(write=True) as db:
        bound = db.execute(
            "SELECT project_id FROM project_threads WHERE thread_id=?", (thread_id,)
        ).fetchone()
        if not bound:
            raise ValueError("请先绑定研究项目。")
        project = bound[0]
        db.execute(_SCHEMA)
        if opening:
            key, paper, position = args[1:4]
            topic = args[4] if len(args) == 5 else ""
            if not re.fullmatch("[1-9][0-9]{0,7}", position):
                raise ValueError(_HELP)
            pos = int(position)
        else:
            active = db.execute(
                """SELECT * FROM tutor_progress WHERE project_id=? AND thread_id=?
                   AND token IS NOT NULL""",
                (project, thread_id),
            ).fetchone()
            if not active:
                raise ValueError(_HELP)
            if args[0] == "tutor-answer" and args[1] != active["token"]:
                raise ValueError("题码已失效，请用 /project tutor 恢复。")
            key, paper, pos, topic = (
                active[k] for k in ("item_id", "paper_id", "position", "topic")
            )
        topic, digest, version, mark, reference = _context(
            store, db, project, thread_id, key, paper, pos, topic, allowed
        )
        if not opening and active["digest"] != digest:
            raise ValueError(_STALE)
        row = db.execute(
            "SELECT scores FROM tutor_progress WHERE thread_id=? AND digest=?",
            (thread_id, digest),
        ).fetchone()
        scores = _restore(row[0]) if row else [_Score() for _ in range(6)]
        feedback = ""
        if args[0] == "tutor-answer":
            feedback = _answer(topic, scores, args[2]) + "\n"
        elif args[0] == "tutor-retest":
            if len(args) > 1 and args[1] not in ("1", "2", "3"):
                raise ValueError(_HELP)
            node = int(args[1]) - 1 if len(args) > 1 else 0
            if not scores[node].passed:
                raise ValueError("该概念尚未通过，请用 /project tutor 继续练习。")
            scores[node].passed = False
            scores[2].passed = False
            feedback = f"重测 {_NODES[topic][node]}，综合题需重新通过。\n"
        elif not opening:
            return _render(
                key, version, reference, topic, mark, scores, active["token"]
            )
        token = secrets.token_hex(8)
        db.execute(
            "UPDATE tutor_progress SET token=NULL "
            "WHERE thread_id=? AND token IS NOT NULL",
            (thread_id,),
        )
        db.execute(
            """INSERT INTO tutor_progress VALUES(?,?,?,?,?,?,?,?,?)
               ON CONFLICT(thread_id,digest) DO UPDATE SET token=excluded.token,
               scores=excluded.scores""",
            (
                thread_id,
                project,
                digest,
                key,
                paper,
                pos,
                topic,
                token,
                json.dumps([vars(s) for s in scores]),
            ),
        )
        return feedback + _render(key, version, reference, topic, mark, scores, token)
