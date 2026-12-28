"""识别同一比较范围内有界指标的疑似单位冲突，仅提示，不换算。"""

import re
from collections.abc import Iterable
from decimal import Decimal

UNIT_WARNING = "疑似比例与百分制混用，请人工核实原始记录的单位并统一尺度后重试"

_BOUNDED = frozenset(
    "acc accuracy overallaccuracy averageaccuracy balancedaccuracy oa aa "
    "f1 f1score macrof1 macrof1score microf1 microf1score weightedf1 weightedf1score "
    "precision recall auc rocauc aucroc auroc auprc iou miou meaniou dice dicescore "
    "准确率 总体准确率 平均准确率 精确率 召回率 查准率 查全率".split()
)


def mixed_units(metric: str, values: Iterable[Decimal]) -> bool:
    r"""仅对明确的比例指标检查同组原始值，保留整数边界的歧义。

    Parameters
    ----------
    metric : str
        同一指标名。仅为匹配白名单而忽略大小写、常用分隔符和末尾百分号。
    values : Iterable[Decimal]
        实际参与同一计算的原始有限数，不能传入差值或已换算的值。

    Notes
    -----
    .. math::
        (\exists i:0<x_i<1)\land(\exists j:1<x_j\le100).
    """
    name = re.sub(r"[\s_-]+", "", metric.casefold()).rstrip("%％")
    if name not in _BOUNDED:
        return False
    fraction = percentage = False
    for value in values:
        fraction |= 0 < value < 1
        percentage |= 1 < value <= 100
        if fraction and percentage:
            return True
    return False
