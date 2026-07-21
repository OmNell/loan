from __future__ import annotations

from typing import Any
import inspect

import numpy as np
import pandas as pd
from tqdm.auto import tqdm


def build_model(name: str, params: dict[str, Any], seed: int, early_stopping_rounds: int) -> Any:
    """延迟导入三方库，并创建版本兼容的分类器。"""
    if name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise ImportError("缺少 lightgbm，请运行 pip install -r requirements.txt") from exc
        return LGBMClassifier(random_state=seed, **params)
    if name == "catboost":
        try:
            from catboost import CatBoostClassifier
        except ImportError as exc:
            raise ImportError("缺少 catboost，请运行 pip install -r requirements.txt") from exc
        return CatBoostClassifier(random_seed=seed, **params)
    if name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError("缺少 xgboost，请运行 pip install -r requirements.txt") from exc
        # xgboost >=2 的 sklearn API 推荐在构造器设置 early_stopping_rounds。
        return XGBClassifier(random_state=seed, early_stopping_rounds=early_stopping_rounds, **params)
    raise ValueError(f"未知模型: {name}")


class _CatBoostProgressCallback:
    """将 CatBoost 迭代事件转换为统一进度条。"""

    def __init__(self, progress: tqdm) -> None:
        self.progress = progress

    def after_iteration(self, info: Any) -> bool:
        current = int(info.iteration)
        self.progress.update(max(0, current - self.progress.n))
        return True


def fit_model(
    name: str,
    model: Any,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_valid: pd.DataFrame,
    y_valid: pd.Series,
    cat_indices: list[int],
    early_stopping_rounds: int,
    show_progress: bool = True,
    description: str | None = None,
) -> Any:
    """用各库当前稳定 API 训练并早停，同时显示统一迭代进度条。"""
    params = model.get_params()
    total = int(params.get("n_estimators") or params.get("iterations") or 1)
    progress = tqdm(
        total=total,
        desc=description or name,
        unit="tree",
        dynamic_ncols=True,
        mininterval=0.5,
        disable=not show_progress,
        leave=True,
    )
    if name == "lightgbm":
        import lightgbm as lgb

        fit_parameters = inspect.signature(model.fit).parameters

        def update_progress(environment: Any) -> None:
            progress.update(max(0, int(environment.iteration) + 1 - progress.n))

        update_progress.order = 50
        common = {
            "eval_metric": "auc",
            "callbacks": [lgb.early_stopping(early_stopping_rounds, verbose=False), update_progress],
        }
        try:
            if "eval_X" in fit_parameters and "eval_y" in fit_parameters:
                model.fit(x_train, y_train, eval_X=x_valid, eval_y=y_valid, **common)
            else:
                model.fit(x_train, y_train, eval_set=[(x_valid, y_valid)], **common)
        finally:
            # LightGBM 最后一轮结束时可能不再触发用户回调，补齐显示上的 1 棵偏差。
            if progress.n < total:
                progress.update(1)
            progress.close()
    elif name == "catboost":
        try:
            model.fit(
                x_train,
                y_train,
                eval_set=(x_valid, y_valid),
                cat_features=cat_indices,
                early_stopping_rounds=early_stopping_rounds,
                verbose=False,
                callbacks=[_CatBoostProgressCallback(progress)],
            )
        finally:
            progress.close()
    else:
        from xgboost.callback import TrainingCallback

        class XGBoostProgressCallback(TrainingCallback):
            def after_iteration(self, trained_model: Any, epoch: int, evals_log: Any) -> bool:
                progress.update(max(0, epoch + 1 - progress.n))
                return False

        try:
            model.set_params(callbacks=[XGBoostProgressCallback()])
            model.fit(x_train, y_train, eval_set=[(x_valid, y_valid)], verbose=False)
        finally:
            # tqdm 持有终端流，不应随模型保存；预测不需要训练回调。
            model.set_params(callbacks=None)
            progress.close()
    return model


def best_iteration(model: Any) -> int | None:
    for attr in ("best_iteration_", "best_iteration"):
        try:
            value = getattr(model, attr)
            if value is not None:
                return int(value)
        except (AttributeError, TypeError):
            continue
    return None


def feature_importance(model: Any, columns: list[str]) -> pd.Series:
    values = getattr(model, "feature_importances_", None)
    if values is None:
        return pd.Series(dtype=float)
    return pd.Series(np.asarray(values, dtype=float), index=columns)
