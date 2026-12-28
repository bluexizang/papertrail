"""独立只读回放，不启动聊天、不显示当前项目概览或历史消息。"""

from __future__ import annotations

import argparse
import json
import re
import site
import sqlite3
import sys
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
site.addsitedir(str(ROOT / ".runtime" / "site-packages"))

from papertrail.project_asof import asof_command  # noqa: E402
from papertrail.projects import ProjectStore  # noqa: E402


@contextmanager
def _readonly(path: Path) -> Iterator[sqlite3.Connection]:
    """按 URI 只读打开既有本机库，缺失时不初始化。"""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        yield db


class _ReadOnlyProject(ProjectStore):
    """跳过项目库初始化和迁移，所有项目查询使用只读连接。"""

    def __init__(self, path: Path) -> None:
        self.path = path

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        if write:
            raise ValueError("历史入口不允许写入。")
        with _readonly(self.path) as db:
            yield db


def _identifier(value: object) -> str:
    """标识必须是无空白和控制字符的非空字符串，不能隐式转型。"""
    if (
        not isinstance(value, str)
        or not value
        or not value.isprintable()
        or any(c.isspace() for c in value)
    ):
        raise ValueError("资料范围编号无效。")
    return value


def _scope(data: Path, thread: str, papers: list[str] | None) -> list[str] | None:
    """只提取已保存的授权字段，论文、知识库和引用库取交集。"""
    with _readonly(data / "sessions.sqlite3") as db:
        row = db.execute(
            """SELECT json_extract(state,'$.scope'),json_type(state,'$.auto_papers'),
                      json_type(state,'$.scope'),json_type(state)
               FROM sessions WHERE id=?""",
            (thread,),
        ).fetchone()
    if not row or row[2] != "object" or row[3] != "object":
        raise ValueError("会话范围损坏，拒绝回放。")
    if row[1] not in (None, "true", "false"):
        raise ValueError("会话范围损坏，拒绝回放。")
    scope = json.loads(row[0])
    if scope.get("source_mode") not in ("local", "combined"):
        raise ValueError("此会话不允许查询本地资料。")
    sets = []
    if papers is not None:
        sets.append({_identifier(p) for p in papers})
    selected = scope.get("paper_ids")
    # 即使原会话自动展开了论文，也只允许已保存清单与当前授权的交集。
    if selected is not None:
        if not isinstance(selected, list):
            raise ValueError("论文范围损坏。")
        sets.append({_identifier(p) for p in selected})
    elif "paper_ids" not in scope or row[1] == "false":
        raise ValueError("未保存有效论文范围。")
    bases = set()
    if "knowledge_base_id" in scope:
        bases.add(_identifier(scope["knowledge_base_id"]))
    if "knowledge_base_ids" in scope:
        plural = scope["knowledge_base_ids"]
        if not isinstance(plural, list) or not plural:
            raise ValueError("知识库范围损坏。")
        identifiers = {_identifier(key) for key in plural}
        if bases and identifiers != bases:
            raise ValueError("新旧知识库范围冲突。")
        bases = identifiers
    if bases:
        members = set()
        with _readonly(data / "knowledge_bases.sqlite3") as db:
            for key in bases:
                if not db.execute(
                    "SELECT 1 FROM knowledge_bases WHERE id=?", (key,)
                ).fetchone():
                    raise ValueError("知识库已不存在。")
                members.update(
                    r[0]
                    for r in db.execute(
                        "SELECT paper_id FROM knowledge_base_papers "
                        "WHERE knowledge_base_id=?",
                        (key,),
                    )
                )
        sets.append(members)
    folder = scope.get("folder_id")
    if folder is not None:
        folder = _identifier(folder)
        with _readonly(data / "folders.sqlite3") as db:
            sets.append(
                {
                    r[0]
                    for r in db.execute(
                        "SELECT f.paper_id FROM files f JOIN folders d "
                        "ON d.id=f.folder_id WHERE f.folder_id=? "
                        "AND f.status='indexed' AND f.paper_id<>''",
                        (folder,),
                    )
                }
            )
    return sorted(set.intersection(*sets)) if sets else None


def main(argv: list[str] | None = None) -> int:
    """按会话标识及截止日期直接回放；额外选篇只可收窄范围。

    Parameters
    ----------
    argv : list[str], optional
        命令行参数，默认读取进程参数。

    Returns
    -------
    int
        回放成功为零，输入、权限或只读库异常为二。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("date", help="北京时间 YYYY-MM-DD 或 YYYY-MM-DDTHH:MM:SS")
    parser.add_argument("--thread", required=True, help="已绑定项目的会话编号")
    parser.add_argument("--diff", action="store_true", help="追加后续差异")
    parser.add_argument("--papers", help="只允许这些论文，编号用逗号分隔")
    parser.add_argument(
        "--data-dir", type=Path, default=ROOT / "data", help="本机数据目录"
    )
    args = parser.parse_args(argv)
    try:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.thread):
            raise ValueError("会话编号格式无效。")
        if str(args.data_dir.absolute()).startswith(("\\\\", "//")):
            raise ValueError("只允许本机数据目录。")
        papers = args.papers.split(",") if args.papers is not None else None
        if papers is not None and any(not s.strip() for s in papers):
            raise ValueError("论文编号不能为空。")
        scope = _scope(args.data_dir, args.thread, papers)
        command = ["asof", args.date] + (["--diff"] if args.diff else [])
        store = _ReadOnlyProject(args.data_dir / "projects.sqlite3")
        print(asof_command(store, args.thread, command, scope))
    except (sqlite3.Error, OSError):
        print("无法只读打开所需本机库，请核对数据目录和版本。", file=sys.stderr)
        return 2
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
