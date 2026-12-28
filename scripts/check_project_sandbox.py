"""在独立诊断进程观测二维数值演示的副作用、容量和配对反例。"""

from __future__ import annotations

import json
import socket
import sys
import tracemalloc
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")


def audit(root: Path) -> dict[str, Any]:
    """仅在本进程开启观测，探针验证事件能被捕获，不建立外部连接。"""
    from papertrail.alignment_primitives import Plan, plot, run_plan
    from papertrail.project_sandbox import infer_steps

    sample = (
        "The 2D Cedar model aligns centroids, "
        "matches RMS radii and fits a proper rotation."
    )
    shift = "二维云杉变换通过均值平移校正样本。"
    events: list[str] = []
    active = True

    def observe(event: str, args: tuple[Any, ...]) -> None:
        """只计事件名，禁止访问探针指向的文件、套接字或子进程。"""
        if active and (
            event in {"open", "os.system", "exec", "compile"}
            or event.startswith(("socket.", "subprocess.", "sqlite3."))
        ):
            events.append(event)
            raise PermissionError(event)

    sys.addaudithook(observe)
    try:
        for probe in (
            lambda: (root / "probe.txt").write_text("probe", encoding="utf8"),
            lambda: socket.socket(),
            lambda: sys.audit("subprocess.Popen", "probe", [], None, None),
        ):
            try:
                probe()
            except PermissionError:
                continue
            raise AssertionError("诊断探针未触发")
        probes = events.copy()
        events.clear()
        full = infer_steps(sample)
        simple = infer_steps(shift)
        if full != ("mean", "rms", "rotate") or simple != ("mean",):
            raise AssertionError("计划识别不符")
        rows = {}
        for name, plan in (
            ("shift", Plan(simple)),
            ("shift_rotated", Plan(simple, 90)),
            ("full", Plan(full, 40, 1.5)),
            ("noisy", Plan(full, 40, 1.5, 0.8)),
        ):
            main, mirror = run_plan(plan)
            if (main, mirror) != run_plan(plan) or len(plot(main).splitlines()) != 13:
                raise AssertionError("复跑或散点图异常")
            passed = main.after <= plan.scale * 0.1
            if (
                passed != (name in {"shift", "full"})
                or mirror.after <= plan.scale * 0.1
            ):
                raise AssertionError("失败对照不符")
            rows[name] = [round(v, 7) for v in (main.before, main.after, mirror.after)]
        denied = 0
        for payload in (
            " 打开文件",
            " https://example.invalid",
            " import os",
            " repeat 10000",
            " 执行命令",
            "a" * 1025,
        ):
            try:
                infer_steps(shift + payload)
            except ValueError:
                denied += 1
        for plan in (
            Plan(("import",)),
            Plan(full, size=2050),
            Plan(full, seed=1000000),
            Plan(full, noise=float("nan")),
            Plan((*full, "mean")),
        ):
            try:
                run_plan(plan)
            except ValueError:
                denied += 1
        if denied != 11:
            raise AssertionError("未拒绝全部异常计划")
        tracemalloc.start()
        try:
            start = perf_counter()
            result = run_plan(Plan(full, 40, 1.5, 0, 42, 2048))
            plot(result[0])
            elapsed = perf_counter() - start
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        if events:
            raise AssertionError("观测到副作用")
    finally:
        active = False
    if list(root.iterdir()):
        raise AssertionError("临时目录出现文件")
    return {
        "probes": probes,
        "observed": events,
        "denied": denied,
        "before_after_mirror": rows,
        "size": 2048,
        "elapsed_ms": round(elapsed * 1000, 2),
        "python_peak_bytes": peak,
    }


if __name__ == "__main__":
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit(f"请使用 {PYTHON}")
    sys.path[:0] = [str(ROOT), str(ROOT / ".runtime" / "site-packages")]
    with TemporaryDirectory() as temp:
        print(json.dumps(audit(Path(temp)), ensure_ascii=False, indent=2))
