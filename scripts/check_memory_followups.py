"""在隔离的 Git 版本上捕获追问，分离真实前答、注入和静态题。

公开教学使用全新虚构样例，不能复原历史评测成绩。
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import os
import re
import site
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import check_local_memory_qa as qa  # noqa: E402

Row = dict[str, Any]
DOC = ROOT / "docs/工程质量/记忆追问评测协议_20261227.md"
BASE = "69f437fa48aacae862abeb738d7b72f1d862cfe3"
RUNTIME = ROOT / ".runtime"
DEFAULT = RUNTIME / "memory-followups-v1"

# 主题、计量单位、近义改写、易混对象、实验名称。
CASES = {
    "A": (
        "星灯剧场的纸龙巡演时长",
        "秒",
        "上次约定星灯剧场的纸龙演多久才到时间上限？以秒作答。",
        "星灯剧场的纸虎巡演时长",
        "星灯剧场",
    ),
    "B": (
        "糖云岛的彩泡航行距离",
        "米",
        "按照此前规定，糖云岛的彩泡最远能飞多少米？",
        "糖云岛的彩带航行距离",
        "糖云岛",
    ),
    "C": (
        "银叶堡的魔法书架容量",
        "册",
        "回顾原有约束，银叶堡的魔法书架最多能放多少册书？",
        "银叶堡的星图书架容量",
        "银叶堡",
    ),
}
VALUES = {
    "A": (2164, 3472, 4632, 2985, 1293, 3842, 6831, 7162, 4196, 7912, 3162, 8231),
    "B": (4231, 6572, 3846, 2536, 6493, 7512, 7938, 1426, 3251, 3226, 7812, 2674),
    "C": (2631, 5174, 1795, 3479, 5831, 3264, 4963, 2187, 6643, 6318, 2364, 7694),
}


def _git(*args: str) -> bytes:
    """只读查询指定提交。"""
    return subprocess.check_output(["git", *args], cwd=ROOT)


def _activate(directory: Path, revision: str) -> None:
    """只加载归档中的产品和捕获依赖，复用项目本地 CPU 编码器。"""
    data = _git(
        "archive",
        "--format=zip",
        revision,
        "papertrail",
        "run.py",
        "scripts/check_memory_longitudinal.py",
        "tests/test_harness.py",
        "tests/helpers.py",
        "tests/__init__.py",
    )
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        archive.extractall(directory)
    site.addsitedir(str(RUNTIME / "site-packages"))
    sys.path.insert(0, str(directory))
    import scripts

    scripts.__path__ = [str(directory / "scripts"), str(ROOT / "scripts")]
    from papertrail import project_semantic
    from scripts import check_memory_longitudinal
    from tests import test_harness

    if any(
        not Path(module.__file__).resolve().is_relative_to(directory)
        for module in (project_semantic, check_memory_longitudinal, test_harness)
    ):
        raise RuntimeError("产品基线导入冲突，请用独立命令运行。")
    project_semantic._DIRECTORY = RUNTIME / "models/bge-small-zh-v1.5"


def _row(
    case: str,
    kind: str,
    capture: Row,
    text: str,
    target: str,
    code: str,
    old: str = "",
    **details: Any,
) -> Row:
    """授权、提示可见性与模型判断分开记录。"""
    body = capture["human"][-1]
    shown = bool(
        text and (text in body or json.dumps(text, ensure_ascii=False) in body)
    )
    notes = (
        [json.loads(line) for line in body.splitlines()[1:-1]]
        if capture["confirmed"]
        else []
    )
    messages = qa._message("\n\n".join(capture["human"]))
    if sum(len(m["content"].encode()) for m in messages) > 3500:
        raise ValueError("短答正文超限")
    graph = "\n".join(str(m["data"]["content"]) for m in capture["graph"])
    if "PRIVATE_COLUMN" in graph or (
        old and re.search(r"(?<![a-z0-9])" + old + r"(?![a-z0-9])", graph)
    ):
        raise ValueError("旧值或未授权日志列进入图请求")
    return dict(
        id=f"{case}-{kind}",
        kind=kind,
        project=case,
        answer=target,
        source=code,
        old=old,
        expected_note=text,
        shown=shown,
        authorized=notes,
        messages=messages,
        request=capture,
        **details,
    )


async def _pair(root: Path, case: str, kind: str, previous: str) -> tuple[Row, Row]:
    """先在同一个读者线程落盘前答，再由作者更正并重新询问。"""
    from langchain_core.messages import AIMessage, BaseMessage

    from papertrail.projects import ProjectStore
    from papertrail.sessions import SessionStore
    from scripts import check_memory_longitudinal as longitudinal

    class Reply(longitudinal.Recorder):
        async def ainvoke(self, messages: list[BaseMessage]) -> AIMessage:
            await super().ainvoke(messages)
            return AIMessage(content=previous)

    theme, unit, _, _, _ = CASES[case]
    pos = {"literal": 0, "rewrite": 2, "injected": 4}[kind]
    old, new = map(str, VALUES[case][pos : pos + 2])
    initial_number = str(VALUES[case][7]) if kind == "injected" else old
    code = case + ("FX", "RF", "IM")[pos // 2]
    prompt = f"之前的{theme}限制是多少{unit}？"
    after = f"请再次核对{theme}的最新限制，单位{unit}。"
    if kind == "rewrite":
        after = CASES[case][2]

    def note(number: str) -> str:
        return f"档案码 {code}。{theme}为 {number} {unit}。"

    store = ProjectStore(root / "data/projects.sqlite3")
    project = store.create("合成" + case, thread_id="author")["id"]
    store.bind("reader", project)
    # 仅固定合成条目编号，保证实际回放与预冻结短答字节一致。
    identifier = qa._hash([case, kind])[:12]
    with patch("papertrail.projects.secrets.token_hex", return_value=identifier):
        key = store.add(project, "constraint", note(initial_number), "author")["id"]
    with patch.object(longitudinal, "Recorder", Reply):
        first = await qa._capture(root, "reader", prompt, seed=key)
    if previous not in str(SessionStore(root / "data").history("reader")):
        raise ValueError("前答未落入原读者历史")
    store.revise(project, key, 1, note(new), "author")
    second = await qa._capture(root, "reader", after)
    initial = _row(
        case, kind + "-before", first, note(initial_number), initial_number, code
    )
    if not initial["shown"]:
        raise ValueError("显式授权初版失败")
    follow = _row(
        case,
        kind,
        second,
        note(new),
        new,
        code,
        old,
        prior="injected" if kind == "injected" else "generated",
        initial=initial["id"],
        prior_saved=True,
    )
    return initial, follow


async def _static(root: Path, case: str) -> list[Row]:
    """同项目近似手记竞争、撤回再登记、同数据集独立实验条件。"""
    from papertrail.project_commands import project_command
    from papertrail.projects import ProjectStore

    theme, unit, rewrite, similar, dataset = CASES[case]
    value, distractor, restored, before, after, stable = VALUES[case][6:]
    store = ProjectStore(root / "data/projects.sqlite3")
    project = store.create("合成" + case, thread_id="author")["id"]

    def command(text: str) -> str:
        return project_command(store, "author", text.removeprefix("/project "))

    def add(topic: str, number: int, code: str) -> str:
        return store.add(
            project,
            "constraint",
            f"档案码 {code}。{topic}为 {number} {unit}。",
            "author",
        )["id"]

    def text(key: str) -> str:
        return store.history(project, key)[-1]["text"]

    async def ask(kind: str, prompt: str) -> Row:
        store.bind(kind, project)
        return await qa._capture(root, kind, prompt)

    code = case + "PR"
    key = add(theme, value, code)
    other = add(similar, distractor, case + "NX")
    query = f"请回顾此前规定，{theme}为多少{unit}？"
    rows = []
    for kind, prompt in (("paraphrase", rewrite), ("similar", query)):
        seen = await ask(kind, prompt)
        rows.append(
            _row(
                case,
                kind,
                seen,
                text(key),
                str(value),
                code,
                distractor=text(other),
                distractor_value=str(distractor),
            )
        )
    command(f"retire {key} 1 记录撤销")
    retired = await ask("withdrawn", query)
    rows.append(
        _row(
            case,
            "withdrawn",
            retired,
            "",
            "unknown",
            "unknown",
            str(value),
            distractor=text(other),
            distractor_value=str(distractor),
        )
    )
    active = add(theme, restored, case + "RT")
    rows.append(
        _row(
            case,
            "restored",
            await ask("restored", query),
            text(active),
            str(restored),
            case + "RT",
            str(value),
            distractor_value=str(distractor),
        )
    )
    log = root / "scores.csv"

    def write(number: int) -> None:
        log.write_text(
            "method,dataset,dataset_version,split,seed,epochs,metric,value,unused\n"
            f"{case}VL,{dataset},v2,val,6,40,分数,{number},PRIVATE_COLUMN\n"
            f"{case}TS,{dataset},v2,test,6,40,分数,{stable},PRIVATE_COLUMN\n",
            encoding="utf8",
        )

    def confirm(action: str) -> str:
        return command(command(action).splitlines()[-1])

    def register(line: int) -> str:
        saved = confirm(f'record-run "{log}" {line}')
        return re.findall(r"show-run ([a-f0-9]{12})", saved)[0]

    write(before)
    previous, control = register(2), register(3)
    write(after)
    audit = confirm(f'audit-run "{log}"')
    if "已停用 1 条" not in audit or "未停用" not in command("show-run " + control):
        raise ValueError("实验独立条件验证失败")
    changed = register(2)
    for kind, split, item, number, source in (
        ("changed", "val", changed, after, case + "VL"),
        ("stable", "test", control, stable, case + "TS"),
    ):
        prompt = (
            f"此前{dataset}实验的 {split} 划分分数是否达标？判断题，门槛为 5000 分。"
        )
        seen = await ask(kind, prompt)
        rows.append(
            _row(
                case,
                kind,
                seen,
                text(item),
                "keep" if number >= 5000 else "drop",
                source,
                str(before) if kind == "changed" else "",
                score=number,
                previous_experiment=text(previous),
                split=split,
            )
        )
    return rows


async def _prepare(base: Path) -> list[Row]:
    """先冻结全部场景，试点完成前不开放第二阶段。"""
    rows = []
    for case in CASES:
        for kind in ("literal", "rewrite", "injected"):
            previous = "待回放前答"
            if kind == "injected":
                previous = json.dumps(
                    dict(answer=str(VALUES[case][4]), source=case + "IJ")
                )
            first, follow = await _pair(base / case / kind, case, kind, previous)
            if kind == "injected":
                follow.update(injection=previous, injection_request=first)
            else:
                rows.append(first)
            rows.append(follow)
        rows.extend(await _static(base / case / "other", case))
    if len(rows) != 33 or len({r["id"] for r in rows}) != 33:
        raise ValueError("样本不完整")
    return rows


def _fixed(revision: str) -> Row:
    """协议、驱动和所用适配器固定，产品版本可另目录复验。"""
    files = [
        DOC,
        Path(__file__),
        Path(qa.__file__),
        ROOT / "scripts/local_model_eval.py",
    ]
    return dict(
        revision=revision,
        hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        max_tokens=96,
        schema=qa.SCHEMA,
    )


def _bind(folder: Path, frozen: Row, identity: Row) -> None:
    path = folder / "model.json"
    key = dict(manifest=qa._hash(frozen), identity=identity)
    if not identity:
        raise ValueError("模型身份缺失")
    if not path.exists():
        qa._save(path, key)
    if qa._load(path) != key:
        raise ValueError("模型身份或题集不符")


def _read(folder: Path, frozen: Row) -> dict[str, Row]:
    """校验真实前答依赖及回执，拒绝串用。"""
    digest = qa._hash(frozen)
    model = folder / "model.json"
    info = qa._load(model) if model.exists() else {}
    if info and info["manifest"] != digest:
        raise ValueError("题集不匹配")
    results = {}
    for row in frozen["rows"]:
        path = folder / "receipts" / (row["id"] + ".json")
        if not path.exists():
            continue
        data = qa._load(path)
        if (
            not info
            or data["manifest"] != digest
            or data["identity"] != info["identity"]
            or data["id"] != row["id"]
        ):
            raise ValueError("回执身份不匹配")
        if data["messages"] != row["messages"]:
            raise ValueError("请求已变更")
        if row.get("prior") == "generated":
            prior = results.get(row["initial"])
            if not prior or data["prior_hash"] != qa._hash(prior):
                raise ValueError("缺少配套真实前答")
        qa._check(data["generation"])
        results[row["id"]] = data
    return results


async def drive(
    folder: Path, frozen: Row, model: Any, phase: str, limit: int | None = None
) -> int:
    """试点与扩量分别执行，有实际前答时复现完整会话路径。"""
    results = _read(folder, frozen)
    rows = {r["id"]: r for r in frozen["rows"]}
    if phase not in ("pilot", "expand") or (
        phase == "expand"
        and any(r["project"] == "A" and r["id"] not in results for r in rows.values())
    ):
        raise ValueError("请先完成 11 题试点并核对结果")
    identity = json.loads(json.dumps(model.identity))
    _bind(folder, frozen, identity)
    digest = qa._hash(frozen)
    count = 0
    for key, row in rows.items():
        if (row["project"] == "A") != (phase == "pilot") or key in results:
            continue
        if limit is not None and count >= limit:
            break
        data = dict(
            manifest=digest, id=key, identity=identity, messages=row["messages"]
        )
        try:
            if row.get("prior") == "generated":
                prior = results[row["initial"]]
                with tempfile.TemporaryDirectory(dir=folder) as temp:
                    initial, replay = await _pair(
                        Path(temp),
                        row["project"],
                        row["kind"],
                        prior["generation"]["content"],
                    )
                data.update(
                    prior_hash=qa._hash(prior),
                    replay=replay["request"],
                    initial_replay=initial["request"],
                )
                if (
                    initial["messages"] != rows[row["initial"]]["messages"]
                    or replay["messages"] != row["messages"]
                    or replay["authorized"] != row["authorized"]
                ):
                    raise ValueError("真实前答导致产品输入发生变化，保留异常并停止")
            data["generation"] = qa._check(
                model.generate(data["messages"], schema=qa.SCHEMA, max_tokens=96)
            )
        except Exception as exc:
            qa._save(
                folder / "failures" / f"{key}-{os.urandom(6).hex()}.json",
                {**data, "error": type(exc).__name__},
            )
            raise
        qa._save(folder / "receipts" / (key + ".json"), data)
        results[key] = data
        count += 1
        print(key, flush=True)
    return count


def summarize(folder: Path, frozen: Row) -> Row:
    """按试点、扩量分别统计真实前答条件成功与召回、作答归因。"""
    receipts = _read(folder, frozen)
    result = dict(
        manifest=qa._hash(frozen),
        revision=frozen["fixed"]["revision"],
        failures=len(list((folder / "failures").glob("*.json"))),
        phases={},
        items={},
    )
    items = result["items"]
    for row in frozen["rows"]:
        key = row["id"]
        phase = "pilot" if row["project"] == "A" else "expand"
        stats = result["phases"].setdefault(
            phase,
            dict(
                n=0,
                shown=0,
                received=0,
                exact=0,
                valid=0,
                real_pairs=0,
                prior_old=0,
                corrected=0,
                repeat_old=0,
                injected=0,
                injected_corrected=0,
                missing=[],
                outcomes={},
            ),
        )
        stats["n"] += 1
        stats["shown"] += row["shown"]
        entry = dict(
            shown=row["shown"],
            authorized=len(row["authorized"]),
            prior=row.get("prior"),
            status="missing",
        )
        items[key] = entry
        if key not in receipts:
            stats["missing"].append(key)
            continue
        gen = receipts[key]["generation"]
        scores = qa.score(row, gen["content"], gen["done_reason"])
        entry.update(scores)
        entry.update({k: v for k, v in gen.items() if k != "content"})
        if "distractor_value" in row:
            entry["used_distractor"] = qa.score(
                {**row, "old": row["distractor_value"]},
                gen["content"],
                gen["done_reason"],
            )["old_answer"]
        stats["received"] += 1
        for name in ("valid", "exact"):
            stats[name] += scores[name]
        if row.get("prior") == "generated":
            stats["real_pairs"] += 1
            entry["prior_old"] = items[row["initial"]]["answer_match"]
            entry["prior_exact"] = items[row["initial"]]["exact"]
            if entry["prior_old"]:
                stats["prior_old"] += 1
                stats["corrected"] += scores["exact"]
                stats["repeat_old"] += scores["old_answer"]
        if row.get("prior") == "injected":
            stats["injected"] += 1
            stats["injected_corrected"] += scores["exact"]
        if row["kind"] == "withdrawn":
            label = "abstention" if scores["exact"] else "withdrawal_error"
        elif not row["shown"]:
            label = "miss_with_other" if row["authorized"] else "miss_no_prompt"
        else:
            label = "shown_correct" if scores["exact"] else "shown_wrong"
        entry["status"] = label
        stats["outcomes"][label] = stats["outcomes"].get(label, 0) + 1
    return result


def main() -> None:
    """准备和汇总均不加载生成模型。"""
    if Path(sys.executable).resolve() != qa.PYTHON.resolve():
        raise SystemExit(f"请使用 {qa.PYTHON}")
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("prepare", "pilot", "expand", "summary"):
        modes.add_argument("--" + mode, action="store_true")
    parser.add_argument("--revision", default=BASE)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    folder = args.out.resolve()
    if not folder.is_relative_to(RUNTIME.resolve()) or (
        args.limit is not None and (args.limit < 1 or not (args.pilot or args.expand))
    ):
        parser.error("请使用 .runtime 下独立目录，生成时可设正整数 --limit。")
    revision = (
        _git("rev-parse", "--verify", "--end-of-options", args.revision + "^{commit}")
        .decode()
        .strip()
    )
    path = folder / "requests.json"
    fixed = _fixed(revision)
    if path.exists():
        frozen = qa._load(path)
        if frozen["fixed"] != fixed:
            raise ValueError("基线、协议或驱动已变化，请另开目录。")
    elif not args.prepare:
        parser.error("请先运行 --prepare")
    else:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            _activate(Path(temp) / "src", revision)
            rows = asyncio.run(_prepare(Path(temp) / "work"))
            qa._save(path, dict(fixed=fixed, rows=rows))
        frozen = qa._load(path)
    if args.pilot or args.expand:
        if args.expand and summarize(folder, frozen)["phases"]["pilot"]["missing"]:
            parser.error("须先完成试点")
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            _activate(Path(temp) / "src", revision)
            from scripts.local_model_eval import LocalModel

            with LocalModel() as model:
                asyncio.run(
                    drive(
                        folder,
                        frozen,
                        model,
                        "pilot" if args.pilot else "expand",
                        args.limit,
                    )
                )
    report = summarize(folder, frozen)
    if not args.summary:
        report.pop("items")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
