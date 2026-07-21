from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def find_best_weights(y_true: np.ndarray, predictions: dict[str, np.ndarray], step: float = 0.05) -> tuple[dict[str, float], np.ndarray]:
    """在概率单纯形上网格搜索非负且和为 1 的 AUC 最优权重。"""
    names = list(predictions)
    if not names:
        raise ValueError("至少需要一个模型预测")
    units = int(round(1 / step)); best_auc = -np.inf; best = None; best_pred = None
    for composition in _integer_compositions(units, len(names)):
        weights = np.asarray(composition, dtype=float) / units
        pred = sum(weights[i] * predictions[name] for i, name in enumerate(names))
        auc = roc_auc_score(y_true, pred)
        if auc > best_auc:
            best_auc, best, best_pred = auc, weights, pred
    assert best is not None and best_pred is not None
    return dict(zip(names, best.tolist())), best_pred


def _integer_compositions(total: int, parts: int):
    """生成固定总和的非负整数权重，支持任意启用模型数量。"""
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for remainder in _integer_compositions(total - first, parts - 1):
            yield (first, *remainder)
