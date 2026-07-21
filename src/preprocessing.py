from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

from .feature_engineering import engineer_features, infer_categorical_columns


@dataclass
class TabularPreprocessor:
    """在训练折拟合的稳定预处理器；CatBoost 保留字符串类别，其他模型序数编码。"""

    model_name: str
    feature_columns_: list[str] = field(default_factory=list)
    categorical_columns_: list[str] = field(default_factory=list)
    numeric_columns_: list[str] = field(default_factory=list)
    constant_columns_: list[str] = field(default_factory=list)
    medians_: dict[str, float] = field(default_factory=dict)
    encoder_: OrdinalEncoder | None = None

    def fit(self, frame: pd.DataFrame) -> "TabularPreprocessor":
        x = engineer_features(frame.drop(columns=["id", "isDefault"], errors="ignore"))
        return self.fit_engineered(x)

    def fit_engineered(self, x: pd.DataFrame) -> "TabularPreprocessor":
        """在已经完成无状态特征工程的数据上拟合，供训练折复用缓存。"""
        self.constant_columns_ = x.columns[x.nunique(dropna=False) <= 1].tolist()
        x = x.drop(columns=self.constant_columns_)
        self.feature_columns_ = list(x.columns)
        self.categorical_columns_ = infer_categorical_columns(x)
        self.numeric_columns_ = [c for c in x.columns if c not in self.categorical_columns_]
        for col in self.numeric_columns_:
            values = pd.to_numeric(x[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            median = values.median()
            self.medians_[col] = float(median) if pd.notna(median) else 0.0
        if self.model_name != "catboost" and self.categorical_columns_:
            self.encoder_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1, dtype=np.float32)
            self.encoder_.fit(self._categorical_frame(x))
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        x = engineer_features(frame.drop(columns=["id", "isDefault"], errors="ignore"))
        return self.transform_engineered(x)

    def transform_engineered(self, x: pd.DataFrame) -> pd.DataFrame:
        """对已经完成无状态特征工程的数据应用训练折中位数与类别映射。"""
        if not self.feature_columns_:
            raise RuntimeError("预处理器尚未 fit")
        missing = sorted(set(self.feature_columns_) - set(x.columns))
        if missing:
            raise ValueError(f"预测数据缺少工程化特征: {missing}")
        x = x.reindex(columns=self.feature_columns_).copy()
        for col in self.numeric_columns_:
            x[col] = pd.to_numeric(x[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(self.medians_[col]).astype(np.float32)
        cats = self._categorical_frame(x)
        if self.model_name == "catboost":
            for col in self.categorical_columns_:
                x[col] = cats[col]
        elif self.categorical_columns_:
            assert self.encoder_ is not None
            encoded = self.encoder_.transform(cats)
            x.loc[:, self.categorical_columns_] = encoded
            x[self.categorical_columns_] = x[self.categorical_columns_].astype(np.float32)
        if list(x.columns) != self.feature_columns_:
            raise AssertionError("处理后特征列顺序异常")
        return x

    def fit_transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        x = engineer_features(frame.drop(columns=["id", "isDefault"], errors="ignore"))
        return self.fit_transform_engineered(x)

    def fit_transform_engineered(self, x: pd.DataFrame) -> pd.DataFrame:
        """只执行一次特征工程后的折内拟合与转换。"""
        self.fit_engineered(x)
        return self.transform_engineered(x)

    def _categorical_frame(self, x: pd.DataFrame) -> pd.DataFrame:
        cats = pd.DataFrame(index=x.index)
        for col in self.categorical_columns_:
            cats[col] = x[col].astype("string").fillna("MISSING").replace({"<NA>": "MISSING"}).astype(str)
        return cats

    @property
    def cat_feature_indices(self) -> list[int]:
        return [self.feature_columns_.index(c) for c in self.categorical_columns_]

    def category_mappings(self) -> dict[str, list[str]]:
        if self.encoder_ is None:
            return {}
        return {col: [str(v) for v in values] for col, values in zip(self.categorical_columns_, self.encoder_.categories_)}
