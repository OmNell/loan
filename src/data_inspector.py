from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

LOGGER = logging.getLogger("loan-risk")


def validate_schema(train: pd.DataFrame, test: pd.DataFrame, sample: pd.DataFrame) -> None:
    """校验标签、特征及提交模板的核心契约。"""
    if "isDefault" not in train.columns:
        raise ValueError("训练集缺少标签字段 isDefault")
    if "isDefault" in test.columns:
        raise ValueError("testA 错误包含标签字段 isDefault，存在泄漏风险")
    if "id" not in train.columns or "id" not in test.columns:
        raise ValueError("train/testA 必须包含 id 字段")
    train_features = [c for c in train.columns if c != "isDefault"]
    if train_features != list(test.columns):
        missing = sorted(set(train_features) - set(test.columns))
        extra = sorted(set(test.columns) - set(train_features))
        order_only = not missing and not extra
        raise ValueError(f"train/testA 特征不一致: missing={missing}, extra={extra}, 仅顺序不同={order_only}")
    if list(sample.columns) != ["id", "isDefault"]:
        raise ValueError(f"sample_submit 字段或顺序异常，应为 ['id','isDefault']，实际为 {list(sample.columns)}")
    if len(sample) != len(test):
        raise ValueError(f"sample_submit 行数 {len(sample)} 与 testA 行数 {len(test)} 不一致")


def inspect_data(train: pd.DataFrame, test: pd.DataFrame, sample: pd.DataFrame, output_dir: Path, report_dir: Path) -> dict[str, object]:
    """执行完整数据质量检查并输出 Markdown/CSV 报告。"""
    validate_schema(train, test, sample)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    datasets = {"train": train, "testA": test, "sample_submit": sample}
    summaries = []
    missing_rows = []
    for name, df in datasets.items():
        numeric = df.select_dtypes(include=[np.number])
        inf_count = int(np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).sum()) if not numeric.empty else 0
        summaries.append({
            "dataset": name, "rows": len(df), "columns": len(df.columns),
            "duplicate_rows": int(df.duplicated().sum()), "missing_cells": int(df.isna().sum().sum()),
            "infinite_values": inf_count,
        })
        for column in df.columns:
            missing_rows.append({"dataset": name, "column": column, "missing_count": int(df[column].isna().sum()), "missing_rate": float(df[column].isna().mean())})
    summary_df = pd.DataFrame(summaries)
    missing_df = pd.DataFrame(missing_rows)
    summary_df.to_csv(output_dir / "data_summary.csv", index=False, encoding="utf-8-sig")
    missing_df.to_csv(output_dir / "missing_values.csv", index=False, encoding="utf-8-sig")
    y_counts = train["isDefault"].value_counts(dropna=False).sort_index()
    if train["isDefault"].isna().any() or set(y_counts.index) - {0, 1, 0.0, 1.0}:
        raise ValueError(f"isDefault 必须是无缺失的二分类 0/1，实际类别: {y_counts.to_dict()}")
    if len(y_counts) != 2:
        raise ValueError(f"isDefault 类别数量应为2，实际为 {len(y_counts)}")
    feature_df = train.drop(columns=["id", "isDefault"], errors="ignore")
    unique = feature_df.nunique(dropna=False)
    constants = unique[unique <= 1].index.tolist()
    near_constants = []
    for col in feature_df.columns:
        freq = feature_df[col].value_counts(dropna=False, normalize=True)
        if not freq.empty and unique[col] > 1 and float(freq.iloc[0]) >= 0.995:
            near_constants.append(col)
    summary_header = "| " + " | ".join(summary_df.columns) + " |"
    summary_separator = "|" + "|".join(["---"] * len(summary_df.columns)) + "|"
    summary_rows = ["| " + " | ".join(str(value) for value in row) + " |" for row in summary_df.itertuples(index=False, name=None)]
    lines = [
        "# 数据质量报告", "", "## 数据规模", "", summary_header, summary_separator, *summary_rows, "",
        "## 标签分布", "", "| 类别 | 数量 | 比例 |", "|---:|---:|---:|",
    ]
    lines += [f"| {label} | {count} | {count / len(train):.6f} |" for label, count in y_counts.items()]
    lines += ["", "## 字段检查", "", "- train 包含 isDefault：是", "- testA 不包含 isDefault：是", "- train/testA 特征及顺序一致：是", f"- sample_submit 字段顺序：{list(sample.columns)}", "", "## 常量与近似常量", "", f"- 完全常量列：{constants or '无'}", f"- 近似常量列（最高频率 ≥ 99.5%）：{near_constants or '无'}", "", "## 备注", "", "- 无穷值在特征工程阶段转换为缺失值。", "- feature.pkl 未加载或反序列化。", ""]
    (report_dir / "data_report.md").write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("标签分布: %s", y_counts.to_dict())
    LOGGER.info("完全常量列: %s；近似常量列: %s", constants, near_constants)
    return {"constant_columns": constants, "near_constant_columns": near_constants, "label_distribution": y_counts.to_dict()}
