from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORICAL_HINTS = {
    "employmentTitle", "homeOwnership", "verificationStatus", "purpose", "postCode",
    "regionCode", "initialListStatus", "applicationType", "title", "grade_raw", "subGrade_raw",
}


def parse_employment_length(series: pd.Series) -> pd.Series:
    """将工作年限文本解析为数值，无法解析和缺失保留为 NaN。"""
    text = series.astype("string").str.strip()
    result = pd.to_numeric(text.str.extract(r"(\d+)", expand=False), errors="coerce")
    result = result.mask(text.str.contains(r"<\s*1", case=False, na=False), 0)
    result = result.mask(text.str.contains(r"10\+", case=False, na=False), 10)
    return result.astype(float)


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """执行无标签、无拟合状态的确定性特征工程。"""
    df = frame.copy()
    df = df.replace([np.inf, -np.inf], np.nan)
    if "employmentLength" in df:
        df["employmentLength_missing"] = df["employmentLength"].isna().astype("int8")
        df["employmentLength_num"] = parse_employment_length(df["employmentLength"])
        df.drop(columns=["employmentLength"], inplace=True)
    issue = pd.to_datetime(df["issueDate"], errors="coerce") if "issueDate" in df else pd.Series(pd.NaT, index=df.index)
    if "issueDate" in df:
        df["issue_year"] = issue.dt.year.astype(float)
        df["issue_month"] = issue.dt.month.astype(float)
        df["issue_quarter"] = issue.dt.quarter.astype(float)
        df.drop(columns=["issueDate"], inplace=True)
    if "earliesCreditLine" in df:
        # 使用 pandas 向量化字符串运算，避免在数十万行上逐行调用 Python 函数。
        credit_text = df["earliesCreditLine"].astype("string").str.strip()
        parsed = credit_text.str.extract(r"(?i)^([a-z]{3})[- /](\d{2,4})$")
        month_mapping = {name: number for number, name in enumerate(
            ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1
        )}
        raw_year = pd.to_numeric(parsed[1], errors="coerce").astype(float)
        two_digit = raw_year < 100
        resolved_two_digit = pd.Series(
            np.where(raw_year <= 29, raw_year + 2000, raw_year + 1900),
            index=raw_year.index,
            dtype=float,
        )
        credit_year = raw_year.mask(two_digit, resolved_two_digit)
        df["earliest_credit_year"] = credit_year
        df["earliest_credit_month"] = parsed[0].str.lower().map(month_mapping).astype(float)
        # 两位年份优先按常见窗口解释；若仍晚于放款年份，则回退一个世纪。
        future_year = issue.dt.year.notna() & (df["earliest_credit_year"] > issue.dt.year)
        df.loc[future_year, "earliest_credit_year"] = df.loc[future_year, "earliest_credit_year"] - 100
        start_month = df["earliest_credit_year"] * 12 + df["earliest_credit_month"] - 1
        issue_month = issue.dt.year * 12 + issue.dt.month - 1
        history = issue_month - start_month
        df["credit_history_months"] = history.mask(history < 0).astype(float)
        df.drop(columns=["earliesCreditLine"], inplace=True)
    if {"ficoRangeLow", "ficoRangeHigh"}.issubset(df.columns):
        df["ficoMean"] = (pd.to_numeric(df["ficoRangeLow"], errors="coerce") + pd.to_numeric(df["ficoRangeHigh"], errors="coerce")) / 2
        df["ficoRangeWidth"] = pd.to_numeric(df["ficoRangeHigh"], errors="coerce") - pd.to_numeric(df["ficoRangeLow"], errors="coerce")
    _safe_ratio(df, "loan_to_income", "loanAmnt", "annualIncome")
    if {"installment", "annualIncome"}.issubset(df.columns):
        denominator = pd.to_numeric(df["annualIncome"], errors="coerce").mask(lambda x: x.abs() < 1e-12)
        df["installment_to_income"] = pd.to_numeric(df["installment"], errors="coerce") * 12 / denominator
    _safe_ratio(df, "revol_balance_to_income", "revolBal", "annualIncome")
    _safe_ratio(df, "open_account_ratio", "openAcc", "totalAcc")
    if "grade" in df:
        df["grade_raw"] = df["grade"]
        df["grade_ord"] = df["grade"].astype("string").str.upper().map({c: i + 1 for i, c in enumerate("ABCDEFG")}).astype(float)
        df.drop(columns=["grade"], inplace=True)
    if "subGrade" in df:
        df["subGrade_raw"] = df["subGrade"]
        grade_part = df["subGrade"].astype("string").str.extract(r"^([A-Ga-g])([1-5])$")
        df["subGrade_ord"] = grade_part[0].str.upper().map({c: i for i, c in enumerate("ABCDEFG")}).astype(float) * 5 + pd.to_numeric(grade_part[1], errors="coerce")
        df.drop(columns=["subGrade"], inplace=True)
    return df.replace([np.inf, -np.inf], np.nan)


def _safe_ratio(df: pd.DataFrame, name: str, numerator: str, denominator: str) -> None:
    if {numerator, denominator}.issubset(df.columns):
        den = pd.to_numeric(df[denominator], errors="coerce").mask(lambda x: x.abs() < 1e-12)
        df[name] = pd.to_numeric(df[numerator], errors="coerce") / den


def infer_categorical_columns(frame: pd.DataFrame) -> list[str]:
    """结合业务字段和实际 dtype 推断类别列。"""
    return [c for c in frame.columns if c in CATEGORICAL_HINTS or not pd.api.types.is_numeric_dtype(frame[c])]
