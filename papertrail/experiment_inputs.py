"""在同一份审核报告的输入范围内复核文件身份、元数据与原始字节。"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import astuple, dataclass
from pathlib import Path

from papertrail.experiment_log import _CONTROL, _MAX_BYTES

_BLOCKED = "拒绝越界、链接、非常规文件或无效路径。"
_CHANGED = "核对期间文件发生变化或无法读取，请等待保存完成后重新预览。"


@dataclass(frozen=True)
class _Stamp:
    """保留跨打开可比的标识，忽略读取自身可能更新的访问时间。"""

    device: int
    inode: int
    size: int
    modified: int
    links: int
    mode: int
    attributes: int


def _stamp(info: os.stat_result) -> _Stamp:
    """从文件状态提取复核字段。"""
    return _Stamp(
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_nlink,
        info.st_mode,
        getattr(info, "st_file_attributes", 0),
    )


def _read(root: Path, path: Path) -> tuple[bytes, _Stamp]:
    """拒绝路径逃逸、设备、硬链接和重解析点，打开后再次核对同一文件。"""
    try:
        if (
            not path.is_relative_to(root)
            or ".." in path.parts
            or path.anchor.startswith(("\\\\", "//"))
            or any(
                p.endswith((" ", "."))
                or ":" in p
                or Path(p).is_reserved()
                or _CONTROL.search(p)
                for p in path.parts[1:]
            )
        ):
            raise ValueError
        if os.name == "nt":
            from ctypes import windll

            if windll.kernel32.GetDriveTypeW(path.anchor) not in (2, 3, 5, 6):
                raise ValueError
        for component in (*reversed(path.parents), path):
            info = component.lstat()
            if (
                stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0)
                & stat.FILE_ATTRIBUTE_REPARSE_POINT
            ):
                raise ValueError
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or not 0 < info.st_size <= _MAX_BYTES
        ):
            raise ValueError
        canonical = root.resolve(strict=True)
        with path.open("rb") as stream:
            if not os.path.samestat(
                info, os.fstat(stream.fileno())
            ) or not path.resolve(strict=True).is_relative_to(canonical):
                raise ValueError
            raw = stream.read(_MAX_BYTES + 1)
        end = path.lstat()
        if len(raw) != info.st_size or _stamp(info) != _stamp(end):
            raise ValueError
        return raw, _stamp(info)
    except (OSError, ValueError, RuntimeError):
        raise ValueError(_BLOCKED + " 请检查文件存在、非空且不超过 8 MiB。") from None


class ReviewInputs:
    """只跟踪一次命令的依赖，报告排版或分析完成后统一复核。"""

    def __init__(self) -> None:
        self._records: dict[Path, tuple[Path, _Stamp, str]] = {}
        self._identities: set[tuple[int, int]] = set()

    def read(self, root: Path, path: Path) -> tuple[bytes, str]:
        """按指定根目录安全读取，拒绝不同名称重复引用同一文件。"""
        raw, stamp = _read(root, path)
        identity = stamp.device, stamp.inode
        if path in self._records or (stamp.inode and identity in self._identities):
            raise ValueError("存在循环或重复引用，无法唯一展开。")
        self._identities.add(identity)
        digest = hashlib.sha256(raw).hexdigest()
        self._records[path] = root, stamp, digest
        return raw, digest

    def token_suffix(self) -> str:
        """把文件替换纳入确认范围，避免将绝对路径和文件标识写入报告。"""
        if not self._records:
            return ""
        manifest = [
            (str(path), astuple(stamp), digest)
            for path, (_, stamp, digest) in self._records.items()
        ]
        return "\0" + hashlib.sha256(json.dumps(manifest).encode("utf8")).hexdigest()

    def verify(self) -> None:
        """复读后再扫文件身份，缩短靠前文件被替换而漏检的窗口。"""
        try:
            for path, (root, stamp, digest) in self._records.items():
                raw, current = _read(root, path)
                if current != stamp or hashlib.sha256(raw).hexdigest() != digest:
                    raise ValueError
            for path, (_, stamp, _) in self._records.items():
                if _stamp(path.lstat()) != stamp:
                    raise ValueError
        except (OSError, ValueError, RuntimeError):
            raise ValueError(_CHANGED) from None
