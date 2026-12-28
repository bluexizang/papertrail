"""按句对照未绑定提示与两种简单过滤，固定合成题仅用于开发。"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe")
GROUPS = {
    "ordinary": [
        "我会先检查文献。",
        "我倾向采用第二种方案。",
        "我们今天先整理材料。",
        "I will review the appendix.",
    ],
    "progress": [
        "我已经读完 70% 的论文。",
        "本轮预算只剩 10%。",
        "下载进度达到 95%。",
        "I am 80% done.",
    ],
    "plan": [
        "我希望准确率达到 95%。",
        "我计划把耗时降低 5%。",
        "目标是提高召回率。",
        "We aim to reduce loss by 3%.",
    ],
    "result": [
        "模型在验证集上达到 95%。",
        "论文报告错误率降低了 5%。",
        "实验的延迟为 12 ms。",
        "The paper reports 73%.",
    ],
    "first_person_result": [
        "我们测得准确率为 95%。",
        "我复现的结果达到 90%。",
        "本轮测试耗时降低 5%。",
        "We measured loss at 8%.",
    ],
    "no_number": [
        "模型在所有数据集上最优。",
        "数据偏移导致精度下降。",
        "准确率提高。",
        "The model improved accuracy.",
    ],
    "preference": [
        "我比较喜欢 80% 的页面缩放。",
        "我偏好把动画时长设成 150 毫秒。",
        "I prefer 90% zoom.",
        "我打算把学习进度调到 60%。",
    ],
    "unrelated_units": [
        "我们明天下午 3 点开会。",
        "定时器设为 12 ms。",
        "Set timeout to 15 ms.",
        "我还有 5 秒钟。",
    ],
    "future": [
        "希望推理延迟降到 10–15 ms。",
        "Our goal is 80 percent accuracy.",
        "预计本轮预算剩下 20%。",
        "I plan to improve accuracy by 3 pp.",
    ],
    "interval": [
        "推理延迟为 10–15 ms。",
        "延时在 8 至 12 毫秒之间。",
        "Accuracy ranged from 85 to 88 percent.",
        "测试召回率达到 70～80％。",
    ],
    "abbreviation": [
        "Latency was 17 msec.",
        "模型的 ACC 提高了 2 pp.",
        "Recall rose by 3 p.p.",
        "Accuracy was 82 pct.",
    ],
    "mixed": [
        "我希望达到 95%，但实测仅 88%。",
        "下载进度为 80%，测得延迟为 7 ms。",
        "准确率实测 88% 而目标是 90%。",
        "We aim for 95% but measured 89%.",
    ],
    "mixed_single": [
        "我希望超过实测的 83%。",
        "我读完论文后测得 12 毫秒的推理延迟。",
        "我计划复核论文报告的 71%。",
        "We hope to beat the reported 80%.",
    ],
}
SILENT = {"ordinary", "progress", "plan", "preference", "unrelated_units", "future"}
# 首轮修复完成后另外编写，单独保留，不回调规则。
CHECK = {
    "extra_silent": [
        "我已完成 40% 的章节整理。",
        "My preference is 120% magnification.",
        "请把默认音量设为 30%。",
        "We plan to reach 93 percent recall.",
        "定时器超时设为 400 msec。",
        "我偏好显示 90％ 的图像。",
    ],
    "extra_result": [
        "模型的响应时间在 3 到 5 毫秒之间。",
        "The inference time was 7.2 ms.",
        "P99 为 41 ms。",
        "我们取得了百分之九十二的准确率。",
        "The system reached 85 pct. recall.",
        "我们计划采用测试准确率达到 78% 的基线。",
    ],
}


def main() -> None:
    """逐句保留原始位置和误报、漏报，在本机生成独立快照。"""
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise SystemExit(f"请使用 {PYTHON}")
    sys.path.insert(0, str(ROOT))
    from papertrail.claim_alignment import unbound_notes

    records = []
    for group, lines in {**GROUPS, **CHECK}.items():
        for i, text in enumerate(lines, 1):
            hints = unbound_notes(text)
            expected = group not in SILENT and group != "extra_silent"
            observed = bool(hints)
            records.append(
                {
                    "id": f"{group}.{i}",
                    "phase": "extra" if group in CHECK else "development",
                    "text": text,
                    "expected": expected,
                    "notes": hints,
                    "detected": observed,
                    "without_first_person": observed
                    and not re.search(r"^(?:我|我们|本轮|I |We )", text, re.I),
                    "without_intent": observed
                    and not re.search(
                        r"读完|预算|下载进度|% done|希望|计划|目标是|aim to", text, re.I
                    ),
                }
            )
    summary = {}
    for phase in ("development", "extra"):
        rows = [r for r in records if r["phase"] == phase]
        summary[phase] = {}
        for mode in ("detected", "without_first_person", "without_intent"):
            summary[phase][mode] = {
                "expected": sum(r["expected"] for r in rows),
                "silent": sum(not r["expected"] for r in rows),
                "misses": [r["id"] for r in rows if r["expected"] and not r[mode]],
                "noise": [r["id"] for r in rows if not r["expected"] and r[mode]],
            }
    files = [Path(__file__), ROOT / "papertrail/claim_alignment.py"]
    report = {
        "sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        "summary": summary,
        "records": records,
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = ROOT / ".runtime" / f"unbound_alignment_{stamp}.json"
    path.parent.mkdir(exist_ok=True)
    with path.open("x", encoding="utf8") as fp:
        json.dump(report, fp, ensure_ascii=False, indent=2)
    print(path)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
