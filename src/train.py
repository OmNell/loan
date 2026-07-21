from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from .ensemble import find_best_weights
from .evaluate import calculate_metrics, plot_auc_comparison, plot_confusion, plot_curves, plot_importance
from .feature_engineering import engineer_features
from .models import best_iteration, build_model, feature_importance, fit_model
from .preprocessing import TabularPreprocessor
from .utils import json_dump

LOGGER = logging.getLogger("loan-risk")
MODEL_NAMES = ("lightgbm", "catboost", "xgboost")


def train_models(train: pd.DataFrame, config: dict[str, Any], mode: str, output_dir: Path) -> dict[str, Any]:
    """训练 quick holdout 或 full 5 折模型，评估、融合并保存全部产物。"""
    y = train["isDefault"].astype(int).reset_index(drop=True)
    x = train.drop(columns=["isDefault"]).reset_index(drop=True)
    seed = int(config["seed"]); early = int(config["early_stopping_rounds"])
    enabled_models = tuple(config.get("enabled_models", MODEL_NAMES))
    invalid_models = sorted(set(enabled_models) - set(MODEL_NAMES))
    if not enabled_models or invalid_models:
        raise ValueError(f"enabled_models 配置无效: {enabled_models}；可选值为 {MODEL_NAMES}")
    LOGGER.info("本次启用模型: %s", list(enabled_models))
    feature_started = time.perf_counter()
    LOGGER.info("开始一次性特征工程: rows=%d（后续模型/折直接复用，不再重复解析原始字段）", len(x))
    engineered_x = engineer_features(x.drop(columns=["id"], errors="ignore"))
    LOGGER.info("一次性特征工程完成: shape=%s，用时 %.2fs", engineered_x.shape, time.perf_counter() - feature_started)
    if mode == "quick":
        train_idx, valid_idx = train_test_split(np.arange(len(x)), test_size=float(config["validation_size"]), random_state=seed, stratify=y)
        splits = [(train_idx, valid_idx)]
        evaluation_y = y.iloc[valid_idx].to_numpy()
    elif mode == "full":
        splits = list(StratifiedKFold(n_splits=int(config["n_splits"]), shuffle=True, random_state=seed).split(x, y))
        evaluation_y = y.to_numpy()
    else:
        raise ValueError("mode 必须是 quick 或 full")
    bundles: dict[str, list[dict[str, Any]]] = {name: [] for name in enabled_models}
    eval_predictions: dict[str, np.ndarray] = {}
    importances: dict[str, list[pd.Series]] = {name: [] for name in enabled_models}
    timings: dict[str, float] = {}
    iterations: dict[str, list[int | None]] = {}
    for name in enabled_models:
        LOGGER.info("开始训练 %s，共 %d 折", name, len(splits)); started = time.perf_counter()
        oof = np.full(len(x), np.nan); quick_pred = None; fold_iterations = []
        for fold, (tr_idx, va_idx) in enumerate(splits, 1):
            pre = TabularPreprocessor(name)
            preprocess_started = time.perf_counter()
            LOGGER.info("%s fold %d: 拟合中位数和类别映射...", name, fold)
            x_tr = pre.fit_transform_engineered(engineered_x.iloc[tr_idx])
            LOGGER.info("%s fold %d: 转换验证集...", name, fold)
            x_va = pre.transform_engineered(engineered_x.iloc[va_idx])
            if list(x_tr.columns) != list(x_va.columns): raise AssertionError("训练/验证特征不一致")
            LOGGER.info("%s fold %d: 预处理完成 %.2fs；训练=%d 验证=%d 特征=%d 删除常量=%s", name, fold, time.perf_counter() - preprocess_started, len(tr_idx), len(va_idx), x_tr.shape[1], pre.constant_columns_)
            model = build_model(name, dict(config["models"][name]), seed + fold - 1, early)
            fit_model(
                name, model, x_tr, y.iloc[tr_idx], x_va, y.iloc[va_idx],
                pre.cat_feature_indices, early,
                show_progress=bool(config.get("show_progress", True)),
                description=f"{name} fold {fold}/{len(splits)}",
            )
            pred = model.predict_proba(x_va)[:, 1]
            if mode == "full": oof[va_idx] = pred
            else: quick_pred = pred
            fold_iterations.append(best_iteration(model)); importances[name].append(feature_importance(model, pre.feature_columns_))
            bundles[name].append({"preprocessor": pre, "model": model})
        eval_predictions[name] = oof if mode == "full" else np.asarray(quick_pred)
        timings[name] = time.perf_counter() - started; iterations[name] = fold_iterations
        LOGGER.info("%s 完成，用时 %.2fs，最佳迭代=%s", name, timings[name], fold_iterations)
    if len(enabled_models) == 1:
        only_model = enabled_models[0]
        weights = {only_model: 1.0}
        all_predictions = dict(eval_predictions)
    else:
        simple = np.mean(list(eval_predictions.values()), axis=0)
        weights, weighted = find_best_weights(evaluation_y, eval_predictions)
        all_predictions = {**eval_predictions, "simple_ensemble": simple, "weighted_ensemble": weighted}
    metrics: dict[str, dict[str, Any]] = {}; thresholds: dict[str, float] = {}
    for name, pred in all_predictions.items():
        result, threshold = calculate_metrics(evaluation_y, pred); result["training_seconds"] = timings.get(name, 0.0); result["best_iterations"] = iterations.get(name, [])
        metrics[name] = result; thresholds[name] = threshold
        LOGGER.info("%s 指标: AUC=%.6f PR-AUC=%.6f KS=%.6f LogLoss=%.6f", name, result["roc_auc"], result["pr_auc"], result["ks"], result["logloss"])
        plot_confusion(name, result["confusion_matrix"], output_dir / "plots")
    best_name = max(metrics, key=lambda n: metrics[n]["roc_auc"])
    if len(enabled_models) == 1:
        LOGGER.info("单模型模式，无需融合；最佳方案=%s", best_name)
    else:
        LOGGER.info("融合权重=%s；最佳方案=%s", weights, best_name)
    comparison_rows = [{"model": name, **{k: v for k, v in value.items() if k != "confusion_matrix" and k != "best_iterations"}, "best_iterations": str(value["best_iterations"])} for name, value in metrics.items()]
    pd.DataFrame(comparison_rows).to_csv(output_dir / "model_comparison.csv", index=False, encoding="utf-8-sig")
    json_dump(metrics, output_dir / "model_comparison.json"); json_dump(thresholds, output_dir / "best_thresholds.json")
    plot_curves(evaluation_y, all_predictions, output_dir / "plots"); plot_auc_comparison(metrics, output_dir / "plots")
    for name in enabled_models:
        combined = pd.concat(importances[name], axis=1).fillna(0).mean(axis=1)
        plot_importance(name, combined, output_dir / "plots")
    model_dir = output_dir / "models"; model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundles, model_dir / "model_bundles.joblib", compress=3)
    for name in enabled_models:
        joblib.dump([item["model"] for item in bundles[name]], model_dir / f"{name}_models.joblib", compress=3)
    metadata = {"mode": mode, "enabled_models": list(enabled_models), "weights": weights, "best_model": best_name, "metrics": metrics, "feature_columns": {n: bundles[n][0]["preprocessor"].feature_columns_ for n in enabled_models}}
    joblib.dump(metadata, model_dir / "metadata.joblib", compress=3)
    json_dump(weights, model_dir / "ensemble_weights.json"); json_dump(metadata["feature_columns"], model_dir / "feature_columns.json")
    json_dump({n: bundles[n][0]["preprocessor"].category_mappings() for n in enabled_models}, model_dir / "category_mappings.json")
    joblib.dump({n: [b["preprocessor"] for b in bundles[n]] for n in enabled_models}, model_dir / "preprocessors.joblib", compress=3)
    return {"bundles": bundles, "model_names": list(enabled_models), "weights": weights, "best_model": best_name, "metrics": metrics}
