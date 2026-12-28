"""从授权段落解析二维方法，原文与参数分离，数值解释器只接收有限计划。"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from textwrap import indent

from papertrail.alignment_primitives import Plan, plot, run_plan
from papertrail.project_reading import _UNSAFE
from papertrail.projects import ProjectStore

_HELP = (
    "用法：/project sandbox 论文ID 片段序号 [起:止] [角度 倍率 噪声 种子 点数]\n"
    "可省略末尾参数。角度 -180 至 180，倍率 0.25 至 4，噪声 0 至 1，"
    "种子 0 至 999999，每组 8 至 2048 个偶数点。\n"
    "支持二维质心平移、均方根半径等比缩放、配对点正旋转。"
)
_DENY = re.compile(
    r"[/\\$\x60{}<>]|__|[A-Za-z]:|\.exe\b|\.py\b|\.txt\b|"
    r"\b(?:exec|eval|open|import|socket|subprocess|os|sys|cmd|shell|powershell|"
    r"write|read|file|url|http\w*|download|upload|execute|run|ignore|instructions?|"
    r"curl|wget|loop|repeat|iterate\w*|never|no|not|without|avoid|instead|may|"
    r"reflection|reflect\w*|shear\w*|nonlinear|affine|median|whiten\w*|pca|"
    r"anisotropic|per[ -]axis|degrees?)\b|"
    r"运行|命令|执行|读写|读入|读取|写入|打开|网络|文件|路径|忽略|下载|上传|"
    r"重复|迭代|不使用|不采用|不做|不进行|不对|未|无需|禁止|而非|而不是|"
    r"非线性|镜像|反射|仿射|剪切|错切|白化|中位数|逐轴|各向异性|固定角度|°|[?？]",
    re.I,
)
_ATOMS = {
    "mean": re.compile(
        r"均值平移|质心平移|平移.{0,12}(?:质心|均值|中心)|"
        r"(?:对齐|匹配).{0,10}(?:均值|质心)|(?:均值|质心)(?:差|对齐|匹配)|"
        r"\b(?:align\w*|match\w*|shift\w*|translat\w*)\b.{0,44}\b(?:means?|centroids?)\b|"
        r"\b(?:mean|centroid) (?:alignment|translation|matching|shift)\b",
        re.I,
    ),
    "rms": re.compile(
        r"(?:均方根|RMS).{0,12}(?:半径|尺度|距离|缩放)|"
        r"等比缩放|统一尺度|尺度匹配|尺度对齐|"
        r"\b(?:rms|root[ -]mean[ -]square) (?:radii|radius|distance|scale)\b|"
        r"\b(?:uniform|isotropic) (?:rescaling|scaling)\b",
        re.I,
    ),
    "rotate": re.compile(
        r"旋转(?:对齐|匹配|校正)|(?:估计|求解|拟合|最优|配对点|正交).{0,8}旋转|"
        r"\b(?:optimal|proper|best[ -]fit|orthogonal|paired|rigid) rotation\b|"
        r"\b(?:estimate|fit|solve for|compute)\b.{0,25}\brotation\b",
        re.I,
    ),
}
_FORMULAS = {
    "mean": "质心平移 · 加上目标质心减当前质心",
    "rms": "等比缩放 · 绕当前质心乘以目标与当前的均方根半径比",
    "rotate": "正旋转 · 用配对点去中心后的点积和叉积估计角度",
}


def _read(path: Path, paper: str, number: int) -> tuple[str, int, str]:
    """按精读顺序只加载一个授权片段，限制输入长度。"""
    try:
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            row = db.execute(
                """SELECT c.chunk_id,c.page,substr(c.text,1,16385),typeof(c.text),
                          instr(c.text,char(0))
                   FROM passages c JOIN papers p USING(paper_id)
                   WHERE c.paper_id=? ORDER BY c.page,c.chunk_id LIMIT 1 OFFSET ?""",
                (paper, number - 1),
            ).fetchone()
    except sqlite3.Error as exc:
        raise ValueError("本地索引不可读，未运行实验。") from exc
    if not row:
        raise ValueError("片段序号超出当前论文范围。")
    chunk, page, text, kind, nul = row
    if (
        kind != "text"
        or nul
        or len(text) > 16384
        or _UNSAFE.search(text)
        or not isinstance(chunk, str)
        or not chunk.strip()
        or not chunk.isprintable()
        or type(page) is not int
        or page < 0
    ):
        raise ValueError("片段过长或定位异常，未运行实验。")
    return chunk, page, text


def infer_steps(text: str) -> tuple[str, ...]:
    """按每种操作的首次出现顺序提取步骤，拒绝歧义和指令。

    Parameters
    ----------
    text
        选中的二维方法原文，最多 1024 字符。

    Returns
    -------
    tuple[str, ...]
        固定词表中的操作编号。原文永不进入数值解释器。
    """
    if (
        type(text) is not str
        or not 1 <= len(text) <= 1024
        or _UNSAFE.search(text)
        or _DENY.search(text)
    ):
        raise ValueError("选区含指令、否定或不支持的操作，未运行实验。")
    if not re.search(r"二维|2维|\b(?:2[ -]?d|two[ -]dimensional)\b", text, re.I):
        raise ValueError("缺少明确的二维方法说明，未运行实验。")
    steps = []
    for op, pattern in _ATOMS.items():
        if match := pattern.search(text):
            steps.append((match.start(), op))
    if not steps:
        raise ValueError("未识别受支持的二维操作，未运行实验。")
    return tuple(op for _, op in sorted(steps))


def _parameters(steps: tuple[str, ...], args: list[str]) -> Plan:
    """参数只从用户的显式数字或固定默认值取得。"""
    defaults = [
        "40" if "rotate" in steps else "0",
        "1.5" if "rms" in steps else "1",
        "0",
        "42",
        "128",
    ]
    for index, value in enumerate(args):
        pattern = r"-?[0-9]{1,3}(?:\.[0-9]{1,6})?" if index < 3 else r"[0-9]{1,6}"
        if index >= 5 or not re.fullmatch(pattern, value):
            raise ValueError(_HELP)
        defaults[index] = value
    angle, scale, noise, seed, size = defaults
    plan = Plan(steps, float(angle), float(scale), float(noise), int(seed), int(size))
    plan.validate()
    return plan


def sandbox_command(
    store: ProjectStore, thread_id: str, args: list[str], allowed: list[str] | None
) -> str:
    r"""根据授权原段生成数值演示，输出同种子配对的镜像失败对照。

    对二维点 \(z=x+iy\) 逐步应用 \(z'=az+b\)，验证误差为
    \(\sqrt{\sum_i|\hat y_i-y_i|^2/n}\)。

    Parameters
    ----------
    store, thread_id
        当前项目库与已绑定会话。
    args
        sandbox、论文编号、段号、可选原文选区和模拟参数。
    allowed
        当前授权论文。None 表示不限定，空列表禁止读取。

    Returns
    -------
    str
        终端原文、计划、拟合参数、验证误差、图与复现命令。
    """
    project = store.current(thread_id)
    if not project:
        raise ValueError("请先绑定研究项目。")
    if args == ["sandbox"]:
        return _HELP
    if (
        not 3 <= len(args) <= 9
        or args[0] != "sandbox"
        or args[1] == "open"
        or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", args[1])
        or not re.fullmatch("[1-9][0-9]{0,7}", args[2])
    ):
        raise ValueError(_HELP)
    paper = args[1]
    if allowed is not None and paper not in allowed:
        raise ValueError("论文不在当前授权范围。")
    values = args[3:]
    chunk, page, raw = _read(
        store.path.with_name("library.sqlite3"), paper, int(args[2])
    )
    span = (
        values.pop(0)
        if values and re.fullmatch("[0-9]{1,5}:[0-9]{1,5}(?:@[0-9a-f]{16})?", values[0])
        else f"0:{len(raw)}"
    )
    span, _, previous = span.partition("@")
    origin = json.dumps(
        [project["id"], thread_id, paper, args[2], chunk, page, raw, span]
    )
    digest = hashlib.sha256(origin.encode()).hexdigest()[:16]
    if previous and previous != digest:
        raise ValueError("原段、选区或会话已变化，未运行实验。请重新选择原文。")
    start, end = map(int, span.split(":"))
    if not 0 <= start < end <= len(raw) or end - start > 1024:
        raise ValueError("请指定该片段内不超过 1024 字符的连续方法描述。")
    text = raw[start:end]
    plan = _parameters(infer_steps(text), values)
    main, mirror = run_plan(plan)
    limit = plan.scale * 0.1
    shift = "(1.25, -0.75)" if "mean" in plan.steps else "(0, 0)"
    locator = f"{paper} {args[2]}"
    lines = [
        f"二维对齐实验 · 合成演示 · {paper} 页 {page} · {chunk} · 选区指纹 {digest}",
        indent(text, "│ "),
        f"/project study {locator} 方法 {span}",
        "仅对识别出的步骤作数值解释，未验证与整篇方法等价。未执行原文代码。",
        "声明式计划 · " + " → ".join(plan.steps),
        *(_FORMULAS[step] for step in plan.steps),
        f"独立训练与验证各 {plan.size} 对点 · 种子 {plan.seed} · 旋转 {plan.angle:g}°"
        f" · 倍率 {plan.scale:g} · 平移 {shift} · 每轴均匀噪声 ±{plan.noise:g}",
        "以复数表示二维坐标，每步依次应用 z' = a·z + b。",
        *main.fitted,
        f"合成判据 · 验证 RMSE 不超过倍率的 10%（{limit:.6f}）",
    ]
    for label, trial in (("正常", main), ("镜像对照", mirror)):
        status = "通过" if trial.after <= limit else "失败"
        lines.append(
            f"{label} · RMSE {trial.before:.6f} → {trial.after:.6f} · {status}"
        )
    lines.extend(
        [
            "镜像翻转一个坐标，正旋转、正尺度与平移不能恢复手性。噪声过大也可能导致失败。",
            "左图对齐前，右图对齐后 · 验证点前半组 · o 目标，+ 当前，* 同格",
            plot(main),
            f"/project sandbox {locator} {span}@{digest} {plan.angle:.6f} "
            f"{plan.scale:.6f} {plan.noise:.6f} {plan.seed} {plan.size}",
            "复跑时检查原段与会话。仅限内置数值操作，无系统级沙箱。",
        ]
    )
    return "\n".join(lines)
