"""仅运行内置合成实验。使用独立解释器，不导入项目配置和模型。"""

from __future__ import annotations

import json
import random
import sys


def simulate(candidates: int, samples: int, seed: int) -> list[list[int]]:
    r"""在配对的合成验证集和独立测试集上比较不同筛选预算。

    令 \(V_i,T_i\) 独立服从 \(\mathrm{Binom}(n, 0.5)\)，
    \(j_k=\arg\max_{1\le i\le k} V_i\)。每轮累计
    \(V_{j_k},T_{j_k}\)，并列时选先出现者。各预算共享候选前缀。

    Parameters
    ----------
    candidates : int
        最多参与筛选的候选数。
    samples : int
        每个候选的验证集与测试集各自的样本量。
    seed : int
        本地伪随机数种子。

    Returns
    -------
    list[list[int]]
        各预算及其验证、测试正确次数总和。
    """
    if not (1 <= candidates <= 64 and 10 <= samples <= 4096 and 0 <= seed <= 999999):
        raise ValueError("参数超出内置实验范围。")
    rng = random.Random(seed)
    totals = {
        k: [k, 0, 0] for k in (1, 2, 4, 8, 16, 32, 64, candidates) if k <= candidates
    }
    for _ in range(1000):
        best = -1
        selected = 0
        # 固定每轮抽样次数，改变候选上限后仍可复现较小预算的结果。
        for k in range(1, 65):
            validation = rng.getrandbits(samples).bit_count()
            test = rng.getrandbits(samples).bit_count()
            if validation > best:
                best, selected = validation, test
            if k in totals:
                totals[k][1] += best
                totals[k][2] += selected
    return list(totals.values())


if __name__ == "__main__":
    print(json.dumps(simulate(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))))
