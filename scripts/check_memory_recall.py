"""用多主题合成项目诊断终端自动提醒，输出全部命中与误报，不请求模型。

公开教学使用全新虚构样例，不能复原历史评测成绩。
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from papertrail.project_memory import note_prompt  # noqa: E402
from papertrail.projects import ProjectStore  # noqa: E402

_NOTES = {
    "kite": ("failure", "纸月城的纸鸢系在风车上会缠线，这种放飞方法已弃用。"),
    "ink": ("failure", "月光墨水遇到露珠就褪色，夜间路牌试验失败。"),
    "map": ("decision", "决定把纸月城游园图印在折扇背面，方便携带。"),
    "bell": ("constraint", "星灯巡游每次最多敲响四枚铜铃。"),
    "bridge": ("progress", "小木桥的桥面已经铺好，下一步加装纸栏杆。"),
    "boat": ("experiment", "泡泡渡船的试航记录显示，三艘小船顺利抵岸。"),
    "rain": ("question", "尚待确认纸月城的雨棚能否挡住糖豆雨。"),
    "show": ("goal", "纸偶剧的本周目标是排练完开场舞。"),
}

_CASES = (
    ("之前为什么放弃风车放飞纸鸢的方案？", "kite"),
    ("上回的夜间路牌墨水试验为什么失败？", "ink"),
    ("回顾一下游园图印刷位置的决定。", "map"),
    ("还记得星灯巡游敲铜铃的数量限制吗？", "bell"),
    ("小木桥上次做到哪一步了？", "bridge"),
    ("上次泡泡渡船试航结果如何？", "boat"),
    ("雨棚防糖豆雨还要确认什么？", "rain"),
    ("上回给纸偶剧定的本周目标是什么？", "show"),
    ("回顾一下纸鸢缠线的失败记录。", "kite"),
    ("为什么当时把游园图放在折扇上？", "map"),
    ("按照之前的约束，巡游能敲几枚铜铃？", "bell"),
    ("请接着上次的进度安排小木桥的后续工作。", "bridge"),
    ("请解释风车转动的原理。", ""),
    ("把纸偶剧翻译成英语。", ""),
    ("给星灯巡游写一句新口号。", ""),
    ("不参考以前的记录，重新设计游园图。", ""),
    ("糖豆雨这三个字怎么拼读？", ""),
    ("写一首关于小木桥的童谣。", ""),
    ("计算三艘船各坐六人一共有几人。", ""),
)

_SPEECH_NOTES = {
    "chime": ("failure", "回音谷的钟声经常被识别成开门口令，已弃用钟声唤醒。"),
    "chorus": ("failure", "双声合唱时录音重叠，精灵说话人分离实验失败。"),
    "owl": ("decision", "决定让夜枭担任报时员，因为它的发音清晰。"),
    "flute": ("constraint", "魔笛口令的录音长度不能超过九秒。"),
    "echo": ("progress", "山洞回声的标注已经完成，还需复核。"),
    "whistle": ("experiment", "口哨识别实验中，银雀成功识别了五种曲调。"),
    "frog": ("question", "蛙鸣能否与鼓点区分，仍需验证。"),
    "tale": ("goal", "故事树的下一阶段目标是收集十二种精灵方言。"),
}

_SPEECH_CASES = (
    ("上次为什么取消了钟声唤醒？", "chime"),
    ("双声合唱的说话人分离之前为何失败？", "chorus"),
    ("还记得报时员选夜枭的依据吗？", "owl"),
    ("之前规定的魔笛口令录音时长上限是多少？", "flute"),
    ("山洞回声的标注上次进展到哪儿了？", "echo"),
    ("上次银雀的口哨识别实验结果怎么样？", "whistle"),
    ("回顾一下蛙鸣和鼓点尚待验证的疑问。", "frog"),
    ("故事树上回定的方言收集目标是什么？", "tale"),
    ("请复盘钟声误触开门的原因。", "chime"),
    ("上次决定由谁负责报时？", "owl"),
    ("根据之前的约束，魔笛录音十秒可以吗？", "flute"),
    ("沿用上次进度，山洞回声还要做什么？", "echo"),
    ("给回音谷的夜枭写一段童话。", ""),
    ("魔笛的英文怎么写？", ""),
    ("解释一下什么叫说话人分离。", ""),
    ("不要参考历史，请为报时员起名。", ""),
    ("给故事树写一个宣传标题。", ""),
    ("钟声和鼓点分别是什么词性？", ""),
    ("把精灵方言几个字转成拼音。", ""),
)


def evaluate(path: Path, *, speech: bool = False) -> dict[str, Any]:
    """在新建的临时项目中分别验证目标召回、误报和隔离。

    Parameters
    ----------
    path : Path
        未使用的临时数据库路径。
    speech : bool
        使用回音谷的语音识别教学样例。

    Returns
    -------
    dict
        逐题目标、实际候选顺序、计数与隔离失败明细。
    """
    if path.exists():
        raise ValueError("诊断只允许使用新建的临时库。")
    notes, cases = (_SPEECH_NOTES, _SPEECH_CASES) if speech else (_NOTES, _CASES)
    store = ProjectStore(path)
    project = store.create("合成项目", thread_id="author")["id"]
    ids = {
        store.add(project, kind, text, "author")["id"]: label
        for label, (kind, text) in notes.items()
    }
    other = store.create("其他合成项目", thread_id="other")["id"]
    for kind, text in notes.values():
        store.add(other, kind, text + " PT_FOREIGN", "other")
    fresh = ProjectStore(path)
    fresh.bind("reader", project)
    rows = []
    leaks = []
    for query, expected in cases:
        prompt = note_prompt(fresh, "reader", query, automatic=True)
        if "PT_FOREIGN" in prompt or note_prompt(
            fresh, "unbound", query, automatic=True
        ):
            leaks.append(query)
        items = prompt.partition("\n本次问题：")[0].split("\n")[1:]
        actual = [ids.get(json.loads(item)["条目"], "未知项目条目") for item in items]
        rows.append(
            {
                "问题": query,
                "目标": expected,
                "候选": actual,
                "符合预期": expected in actual if expected else not actual,
            }
        )
    positive = [row for row in rows if row["目标"]]
    negative = [row for row in rows if not row["目标"]]
    return {
        "正例": len(positive),
        "命中": sum(row["符合预期"] for row in positive),
        "负例": len(negative),
        "误报": sum(not row["符合预期"] for row in negative),
        "隔离异常": leaks,
        "逐题": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speech", action="store_true", help="使用语音识别跨主题诊断")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        result = evaluate(Path(temp) / "projects.sqlite3", speech=args.speech)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        sys.exit(1 if result["隔离异常"] else 0)
