from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .feature_engineering import engineer_features

LOGGER = logging.getLogger("loan-risk")


def predict_bundle(bundle: list[dict[str, Any]], frame: pd.DataFrame) -> np.ndarray:
    """testA 只做一次特征工程，再对 quick 单模型或 full 多折模型求平均。"""
    started = time.perf_counter()
    LOGGER.info("预测数据一次性特征工程开始: rows=%d", len(frame))
    engineered = engineer_features(frame.drop(columns=["id", "isDefault"], errors="ignore"))
    LOGGER.info("预测数据特征工程完成: shape=%s，用时 %.2fs", engineered.shape, time.perf_counter() - started)
    fold_predictions = []
    for item in bundle:
        transformed = item["preprocessor"].transform_engineered(engineered)
        fold_predictions.append(item["model"].predict_proba(transformed)[:, 1])
    result = np.mean(fold_predictions, axis=0)
    validate_predictions(result, len(frame))
    return result


def validate_predictions(predictions: np.ndarray, expected_rows: int) -> None:
    if len(predictions) != expected_rows:
        raise ValueError(f"预测数量 {len(predictions)} 与 testA 行数 {expected_rows} 不同")
    if not np.isfinite(predictions).all():
        raise ValueError("预测结果存在 NaN 或无穷值")
    if ((predictions < 0) | (predictions > 1)).any():
        raise ValueError("预测概率不在 [0, 1] 范围内")


def make_submission(sample: pd.DataFrame, test: pd.DataFrame, predictions: np.ndarray, path: Path, excel_source: bool = False) -> None:
    """严格沿用模板列名和顺序，校验 id 后写提交文件。"""
    validate_predictions(predictions, len(test))
    if list(sample.columns) != ["id", "isDefault"] or len(sample) != len(test):
        raise ValueError("sample_submit 格式异常")
    if not np.array_equal(sample["id"].to_numpy(), test["id"].to_numpy()):
        raise ValueError("sample_submit 的 id 与 testA 不完全一致")
    submission = sample.copy()
    submission["id"] = test["id"].to_numpy()
    submission["isDefault"] = predictions.astype(float)
    path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(path, index=False, encoding="utf-8-sig")
    if excel_source:
        submission.to_excel(path.with_suffix(".xlsx"), index=False, engine="openpyxl")
    LOGGER.info("提交文件: %s", path)


def load_artifacts_and_predict(model_dir: Path, test: pd.DataFrame) -> tuple[dict[str, np.ndarray], dict[str, float], str]:
    bundles = joblib.load(model_dir / "model_bundles.joblib")
    metadata = joblib.load(model_dir / "metadata.joblib")
    base = {name: predict_bundle(bundle, test) for name, bundle in bundles.items()}
    weights = metadata["weights"]
    predictions = dict(base)
    if len(base) > 1:
        predictions["simple_ensemble"] = np.mean(list(base.values()), axis=0)
        predictions["weighted_ensemble"] = sum(weights[name] * base[name] for name in base)
    return predictions, weights, metadata["best_model"]
