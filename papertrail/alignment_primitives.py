"""有界二维数值解释器。输入仅为算子编号和标量，不接收论文、文件或代码。"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

_OPS = ("mean", "rms", "rotate")
Points = tuple[complex, ...]


@dataclass(frozen=True)
class Plan:
    """有限操作序列与可复制的合成条件。"""

    steps: tuple[str, ...]
    angle: float = 0.0
    scale: float = 1.0
    noise: float = 0.0
    seed: int = 42
    size: int = 128

    def validate(self) -> None:
        """数值运算前拒绝额外指令、超出资源上限或非有限输入。"""
        if (
            type(self.steps) is not tuple
            or not 1 <= len(self.steps) <= 3
            or any(type(op) is not str or op not in _OPS for op in self.steps)
            or len(set(self.steps)) != len(self.steps)
            or any(
                type(n) not in (int, float)
                for n in (self.angle, self.scale, self.noise)
            )
            or not -180 <= self.angle <= 180
            or not 0.25 <= self.scale <= 4
            or not 0 <= self.noise <= 1
            or type(self.seed) is not int
            or not 0 <= self.seed <= 999999
            or type(self.size) is not int
            or not 8 <= self.size <= 2048
            or self.size % 2
        ):
            raise ValueError("仅接受 1–3 个不同白名单算子和范围内的有限参数。")


@dataclass(frozen=True)
class Trial:
    """独立验证点的误差和绘图数据。"""

    before: float
    after: float
    source: Points
    predicted: Points
    target: Points
    fitted: tuple[str, ...]


def _cloud(rng: random.Random, size: int) -> Points:
    r"""取相反方向的点对，避免平移与有限样本质心误差混淆。

    每半圈 \(z_k=r_ke^{i(\phi+2\pi k/n)}\)，另半圈为 \(-z_k\)。
    """
    phase = rng.uniform(0, math.tau)
    first = []
    for i in range(size // 2):
        angle = phase + math.tau * i / size
        first.append(rng.uniform(0.8, 1.2) * complex(math.cos(angle), math.sin(angle)))
    return tuple(first + [-z for z in first])


def _rms(values: Points) -> float:
    r"""计算二维均方根长度 \(\sqrt{\sum_i |z_i|^2/n}\)。"""
    return math.sqrt(math.fsum(abs(z) ** 2 for z in values) / len(values))


def _trial(plan: Plan, mirrored: bool) -> Trial:
    r"""拟合平移、等比例缩放和正旋转，再应用到独立验证点。

    合成目标为 \(y_i=s e^{i\theta}x_i+b+\epsilon_i\)，失败对照将
    \(x_i\) 替换为 \(\bar{x_i}\)。每步对当前训练点 \(u\) 操作：
    平移 \(b=\mu_y-\mu_u\)，尺度 \(a=R(y-\mu_y)/R(u-\mu_u)\)，
    旋转 \(a=c/|c|\)，其中
    \(c=\sum_i\overline{(u_i-\mu_u)}(y_i-\mu_y)\)。
    尺度和旋转围绕当前质心，均应用 \(u'=au+(1-a)\mu_u\)。
    """
    rng = random.Random(plan.seed)
    angle = math.radians(plan.angle)
    factor = plan.scale * complex(math.cos(angle), math.sin(angle))
    train = _cloud(rng, plan.size)
    test = _cloud(rng, plan.size)

    def target(points: Points) -> Points:
        """独立生成每坐标的有界均匀噪声。"""
        return tuple(
            factor * (z.conjugate() if mirrored else z)
            + (complex(1.25, -0.75) if "mean" in plan.steps else 0j)
            + plan.noise * complex(rng.uniform(-1, 1), rng.uniform(-1, 1))
            for z in points
        )

    truth = target(train)
    expected = target(test)
    goal = sum(truth) / plan.size
    centered = tuple(z - goal for z in truth)
    predicted = test
    fitted = []
    for op in plan.steps:
        center = sum(train) / plan.size
        x = tuple(z - center for z in train)
        if op == "mean":
            a, b = 1 + 0j, goal - center
        elif op == "rms":
            a = complex(_rms(centered) / _rms(x))
            b = (1 - a) * center
        elif op == "rotate":
            cross = sum(u.conjugate() * v for u, v in zip(x, centered, strict=True))
            a = cross / abs(cross) if abs(cross) > 1e-12 else 1 + 0j
            b = (1 - a) * center
        else:
            raise ValueError("未知数值操作。")
        train = tuple(a * z + b for z in train)
        predicted = tuple(a * z + b for z in predicted)
        fitted.append(f"{op} · a={a:.5f} · b={b:.5f}")

    def error(points: Points) -> float:
        """仅用于评估，不参与训练。"""
        return _rms(tuple(u - v for u, v in zip(points, expected, strict=True)))

    return Trial(
        error(test), error(predicted), test, predicted, expected, tuple(fitted)
    )


def run_plan(plan: Plan) -> tuple[Trial, Trial]:
    """执行所选设置和仅翻转手性的配对失败对照。

    Parameters
    ----------
    plan
        纯数值计划，每组最多 2048 对训练点和同数验证点。

    Returns
    -------
    tuple[Trial, Trial]
        正常实验与镜像干预的独立验证结果。
    """
    if type(plan) is not Plan:
        raise ValueError("仅接受声明式计划。")
    plan.validate()
    return _trial(plan, False), _trial(plan, True)


def plot(trial: Trial) -> str:
    """使用共同坐标范围绘制合成验证集的对齐前后散点。"""
    all_points = trial.source + trial.predicted + trial.target
    extent = max(max(abs(z.real), abs(z.imag)) for z in all_points) or 1

    def panel(points: Points) -> list[str]:
        """用点对索引区分前后两半，避免镜像时只看无序密度。"""
        grid = [[" "] * 33 for _ in range(13)]
        for group, mark in ((trial.target, "o"), (points, "+")):
            for z in group[: len(group) // 2]:
                x = round(16 + 16 * z.real / extent)
                y = round(6 - 6 * z.imag / extent)
                current = grid[y][x]
                grid[y][x] = mark if current in (" ", mark) else "*"
        return ["|" + "".join(row) + "|" for row in grid]

    return "\n".join(
        left + "  " + right
        for left, right in zip(panel(trial.source), panel(trial.predicted), strict=True)
    )
