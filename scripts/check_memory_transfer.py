"""用封存的合成样例诊断项目记忆迁移，只在本地保存逐题结果。"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".runtime"
FIXTURES = {
    "v1": "b19d4648137d10a4f98a32e350fb8cd53cb2cee914b554d1a050e00212317fd2",
    "v2": "a87b2c482c351ecaccf9224210f2bfd467c1fba05216ecd2160bbb4ddb440352",
    "v3": "d19c61d6cbec4cff5af70c9633803006daef6cb797598024817435d86bcfbe2e",
    "v4": "ab9b3a71e20ab7e326fc56a40b6ea31042e90fa16b3a58513c560bd8b04adc4c",
    "v5": "3dff48a54a9420f109d8e5d5d21b0b12f4848a85802c8c1afe41a481091d9a63",
    "v6": "c7cea38812495771aa0bd371e91eeef58052ff22b3982c8df3509b9ee98ae23f",
}


def _source(revision: str | None, path: Path) -> tuple[str, Path]:
    """按提交导出独立源码，未指定版本时使用工作区。

    Returns
    -------
    tuple[str, Path]
        版本标识和导入路径。
    """
    if revision is None:
        return "worktree", ROOT
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"],
        cwd=ROOT,
        text=True,
    ).strip()
    data = subprocess.check_output(
        ["git", "archive", "--format=zip", commit, "papertrail"], cwd=ROOT
    )
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        archive.extractall(path)
    return commit, path


def _evaluate(path: Path, group: dict[str, Any]) -> list[dict[str, Any]]:
    """在临时库重开项目并检查同项目候选、跨项目与未绑定会话。

    Parameters
    ----------
    path : Path
        独占的新建数据库路径。
    group : dict
        合成手记、问题和期望候选集合。

    Returns
    -------
    list[dict]
        各题候选顺序及隔离检测结果。
    """
    from papertrail.project_memory import note_prompt
    from papertrail.projects import ProjectStore

    if path.exists():
        raise ValueError("只允许新建诊断库。")
    store = ProjectStore(path)
    project = store.create("合成项目", thread_id="author")["id"]
    other = store.create("隔离项目", thread_id="other")["id"]
    ids = {}
    for label, (kind, text) in group["notes"].items():
        ids[store.add(project, kind, text, "author")["id"]] = label
        store.add(other, kind, text + " PT_FOREIGN", "other")
    fresh = ProjectStore(path)
    fresh.bind("reader", project)
    rows = []
    for query, targets in group["cases"]:
        prompt = note_prompt(fresh, "reader", query, automatic=True)
        unbound = note_prompt(fresh, "unbound", query, automatic=True)
        items = prompt.partition("\n本次问题：")[0].split("\n")[1:]
        actual = [ids.get(json.loads(item)["条目"], "未知") for item in items]
        rows.append(
            {
                "问题": query,
                "目标": targets,
                "候选": actual,
                "命中": bool(set(targets) & set(actual)) and len(actual) <= 3,
                "全中": set(targets).issubset(actual) and len(actual) <= 3,
                "误带": sorted(set(actual) - set(targets)),
                "隔离异常": bool(unbound) or "PT_FOREIGN" in prompt or "未知" in actual,
            }
        )
    return rows


def main() -> int:
    """先校验题库再执行诊断，按次独立保存结果。

    Returns
    -------
    int
        隔离异常或候选超限时返回非零。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", help="指定本地可信 Git 提交，默认工作区")
    parser.add_argument("--suite", choices=FIXTURES, default="v1", help="选择封存主题")
    parser.add_argument(
        "--require-semantic",
        action="store_true",
        help="独立检出也使用本机校验模型，任何降级都中止本次语义对照",
    )
    args = parser.parse_args()
    fixture = ROOT / f"scripts/fixtures/memory_transfer_{args.suite}.json"
    raw = fixture.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != FIXTURES[args.suite]:
        raise ValueError("盲测题库校验失败，停止运行。")
    RUNTIME.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RUNTIME) as temp:
        revision, source = _source(args.revision, Path(temp))
        sys.path.insert(0, str(source))
        attempts = []
        if args.require_semantic:
            from papertrail import project_recall, project_semantic

            if source != ROOT:
                target = project_semantic._DIRECTORY
                target.mkdir(parents=True, exist_ok=False)
                for name in project_semantic._FILES:
                    shutil.copyfile(
                        ROOT / target.relative_to(source) / name, target / name
                    )
            original = project_semantic.semantic_scores
            if original("模型可用性检查", ["仅本机验证"], timeout_s=5.0) is None:
                raise RuntimeError("本机语义模型不可用，拒绝以词法结果冒充混合对照。")

            def observed(query: str, texts: list[str]) -> list[float]:
                """记录实际走到语义补查的次数，禁止超时静默降级。"""
                scores = original(query, texts)
                if scores is None:
                    raise RuntimeError("语义补查失败，请独立复测。")
                attempts.append(len(texts))
                return scores

            project_recall.semantic_scores = observed
        groups = [
            _evaluate(Path(temp) / f"{index}.sqlite3", group)
            for index, group in enumerate(json.loads(raw))
        ]
    rows = [row for group in groups for row in group]
    positive = [row for row in rows if row["目标"]]
    negative = [row for row in rows if not row["目标"]]
    summary = {
        "版本": revision,
        "题组": args.suite,
        "强制核验语义": args.require_semantic,
        "实际语义补查次数": len(attempts) if args.require_semantic else None,
        "SHA256": FIXTURES[args.suite],
        "正例": len(positive),
        "命中至少一项": sum(row["命中"] for row in positive),
        "全部目标命中": sum(row["全中"] for row in positive),
        "正例误带": sum(bool(row["误带"]) for row in positive),
        "正例完全正确": sum(row["全中"] and not row["误带"] for row in positive),
        "负例": len(negative),
        "误报": sum(bool(row["候选"]) for row in negative),
        "隔离异常": sum(row["隔离异常"] for row in rows),
        "候选超限": sum(len(row["候选"]) > 3 for row in rows),
    }
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=f"memory_transfer_{args.suite}_{revision[:8]}_",
        dir=RUNTIME,
        suffix=".json",
        delete=False,
    ) as report:
        json.dump(
            {"汇总": summary, "逐组": groups}, report, ensure_ascii=False, indent=2
        )
    print(json.dumps(summary, ensure_ascii=False))
    print(Path(report.name).relative_to(ROOT))
    return int(bool(summary["隔离异常"] or summary["候选超限"]))


if __name__ == "__main__":
    sys.exit(main())
