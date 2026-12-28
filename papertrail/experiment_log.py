"""只读本地 CSV 或 JSONL 实验记录，不返回额外字段或原始错误内容。"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import stat
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from io import BytesIO
from pathlib import Path
from typing import Any

_MAX_BYTES = 8 * 1024 * 1024
_MAX_RUNS = 50_000
_REQUIRED = {"method", "dataset", "split", "seed", "epochs", "metric", "value"}
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\ud800-\udfff\u202a-\u202e\u2066-\u2069]")
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?")


def dataset_version_key(raw: str) -> str:
    """生成仅用于比较的数据版本键，已知版本保留大小写。

    Parameters
    ----------
    raw : str
        日志字段或登记时人工补录的版本。

    Returns
    -------
    str
        去除首尾空白的版本，缺失或常见占位符返回空串。
    """
    version = raw.strip()
    if version.casefold() in {
        "unknown",
        "none",
        "n/a",
        "na",
        "null",
        "unspecified",
        "未知",
        "不详",
        "未指定",
        "无",
        "-",
        "?",
    }:
        return ""
    return version


@dataclass(frozen=True)
class Run:
    """白名单实验字段和文件中的物理行号。"""

    method: str
    dataset: str
    split: str
    seed: int
    epochs: int
    metric: str
    value: Decimal
    line: int
    commit: str = ""
    config_hash: str = ""
    dataset_version: str = ""

    @property
    def version_key(self) -> str:
        """配对时把常见未知占位符视为缺失，保留原字段供快照审计。"""
        return dataset_version_key(self.dataset_version)


def read_local_bytes(path: Path) -> bytes:
    """在打开前检查本地普通文件，并限制实际读取量。"""
    try:
        if path.anchor.startswith(("\\\\", "//")) or path.is_symlink():
            raise ValueError
        info = path.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_BYTES:
            raise ValueError
        with path.open("rb") as stream:
            data = stream.read(_MAX_BYTES + 1)
    except (OSError, ValueError):
        raise ValueError("第 1 行：需提供可读的本地普通文件，最大 8 MiB。") from None
    if not data or len(data) > _MAX_BYTES:
        raise ValueError("第 1 行：文件为空或超过 8 MiB。")
    return data


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """拒绝 JSON 对象中被后续同名字段覆盖的数据。"""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def _reject_constant(_: str) -> None:
    """拒绝 JSON 扩展语法中的非有限常量。"""
    raise ValueError


def _check_strings(value: Any) -> None:
    """检查 JSON 转义后产生的控制字符，包括额外字段。"""
    if isinstance(value, str) and _CONTROL.search(value):
        raise ValueError
    if isinstance(value, dict):
        for key, item in value.items():
            _check_strings(key)
            _check_strings(item)
    elif isinstance(value, list):
        for item in value:
            _check_strings(item)


def _integer(value: Any, csv_mode: bool) -> int:
    """仅接受 CSV 中的十进制整数或 JSON 整数字面量。"""
    if csv_mode and re.fullmatch(r"[+-]?[0-9]{1,19}", value.strip()):
        value = int(value)
    if type(value) is not int or not -(2**63) <= value < 2**63:
        raise ValueError
    return value


def _decimal(value: Any, csv_mode: bool) -> Decimal:
    """限制十进制有效位与调整指数，避免极端值进入统计。"""
    if csv_mode:
        value = value.strip()
        if len(value) > 128 or not _NUMBER.fullmatch(value):
            raise ValueError
    elif type(value) not in (int, Decimal):
        raise ValueError
    number = Decimal(value)
    if (
        not number.is_finite()
        or len(number.as_tuple().digits) > 40
        or abs(number.adjusted()) > 100
    ):
        raise ValueError
    return number


def _run(
    record: dict[str, Any], line: int, csv_mode: bool, include_version: bool | None
) -> Run:
    """按白名单构造记录，校验必填字段、轮次与来源标识。"""
    if not _REQUIRED.issubset(record):
        raise ValueError
    labels = []
    for field in ("method", "dataset", "split", "metric"):
        label = record[field]
        if not isinstance(label, str) or not 1 <= len(label.strip()) <= 256:
            raise ValueError
        labels.append(label.strip())
    identifiers = []
    for field in ("commit", "config_hash"):
        name = record.get(field, "")
        if not isinstance(name, str) or not re.fullmatch(
            r"[A-Za-z0-9_.:+-]{0,128}", name
        ):
            raise ValueError
        identifiers.append(name)
    epochs = _integer(record["epochs"], csv_mode)
    if epochs < 1:
        raise ValueError
    version = record.get("dataset_version", "") if include_version is not False else ""
    if type(version) is int:
        version = str(version)
    if not isinstance(version, str) or len(version.strip()) > 256:
        if include_version is not None:
            raise ValueError
        version = ""
    return Run(
        method=labels[0],
        dataset=labels[1],
        split=labels[2],
        metric=labels[3],
        seed=_integer(record["seed"], csv_mode),
        epochs=epochs,
        value=_decimal(record["value"], csv_mode),
        line=line,
        commit=identifiers[0],
        config_hash=identifiers[1],
        dataset_version=version.strip(),
    )


def read_log(path: Path, *, strict_version: bool = False) -> tuple[list[Run], str]:
    """读取一行一条的 UTF-8 实验日志，兼容文件开头的 BOM。

    Parameters
    ----------
    path : Path
        指定的本地 CSV 或 JSONL 普通文件，最大 8 MiB，最多 5 万条记录。
        CSV 第一行为表头，JSONL 中数值应为原生数字。种子和轮数使用有符号
        64 位整数，轮数为正。指标最多 40 位有效数字，调整指数为 -100 至 100。
    strict_version
        配对与补实验使用严格版本校验。通用读取兼容旧日志中的非标扩展字段。

    Returns
    -------
    tuple[list[Run], str]
        按文件顺序排列的记录，以及含 BOM 和原始换行符的文件 SHA256。

    Raises
    ------
    ValueError
        文件或数据不符合约束。消息只标明物理行号和原因类别。
    """
    suffix = path.suffix.lower()
    if suffix not in {".csv", ".jsonl"}:
        raise ValueError("第 1 行：仅支持 CSV 或 JSONL 文件。")
    return parse_log(
        read_local_bytes(path), suffix, include_version=True if strict_version else None
    )


def parse_log(
    data: bytes, suffix: str, *, include_version: bool | None = True
) -> tuple[list[Run], str]:
    """解析一次读取的原始字节，保证文件摘要与登记的数据同源。

    Parameters
    ----------
    data, suffix
        本地日志原始字节及小写扩展名，支持 .csv 和 .jsonl。
    include_version
        默认读取并校验 dataset_version。False 显式省略，不能用于比较。
        None 兼容通用读取，保留有效版本并忽略格式不支持的扩展字段。
    """
    if suffix not in {".csv", ".jsonl"} or not 0 < len(data) <= _MAX_BYTES:
        raise ValueError("第 1 行：需提供非空且不超过 8 MiB 的 CSV 或 JSONL。")
    csv_mode = suffix == ".csv"
    runs: list[Run] = []
    header: list[str] = []
    for line, raw in enumerate(BytesIO(data), start=1):
        if len(runs) >= _MAX_RUNS:
            raise ValueError(f"第 {line} 行：超过 5 万条记录。")
        try:
            raw = raw.removesuffix(b"\n").removesuffix(b"\r")
            text = raw.decode("utf-8-sig" if line == 1 else "utf-8")
            if not text.strip() or _CONTROL.search(text):
                raise ValueError
            if csv_mode:
                cells = next(csv.reader([text], strict=True))
                if line == 1:
                    header = [key.strip() for key in cells]
                    if not _REQUIRED.issubset(header) or not all(header):
                        raise ValueError
                    if len(set(header)) != len(header):
                        raise ValueError
                    continue
                record = dict(zip(header, cells, strict=True))
            else:
                record = json.loads(
                    text,
                    object_pairs_hook=_object,
                    parse_float=Decimal,
                    parse_constant=_reject_constant,
                )
                if not isinstance(record, dict):
                    raise ValueError
                _check_strings(record)
            runs.append(_run(record, line, csv_mode, include_version))
        except (ValueError, InvalidOperation, RecursionError, csv.Error):
            raise ValueError(f"第 {line} 行：编码、格式或字段值无效。") from None
    if not runs:
        raise ValueError("第 1 行：没有实验记录。")
    return runs, hashlib.sha256(data).hexdigest()
