import numpy as np
import pandas as pd

from src.feature_engineering import engineer_features, parse_employment_length


def test_employment_length() -> None:
    result = parse_employment_length(pd.Series(["10+ years", "< 1 year", "2 years", None]))
    assert result.iloc[:3].tolist() == [10.0, 0.0, 2.0]
    assert np.isnan(result.iloc[3])


def test_engineered_values() -> None:
    source = pd.DataFrame({
        "issueDate": ["2014-07-01"], "earliesCreditLine": ["Aug-01"],
        "ficoRangeLow": [700], "ficoRangeHigh": [704], "loanAmnt": [100],
        "annualIncome": [1000], "installment": [10], "revolBal": [50],
        "openAcc": [2], "totalAcc": [4], "grade": ["B"], "subGrade": ["B3"],
    })
    result = engineer_features(source)
    assert result.loc[0, "credit_history_months"] == 155
    assert result.loc[0, "ficoMean"] == 702
    assert result.loc[0, "grade_ord"] == 2
    assert result.loc[0, "subGrade_ord"] == 8
    assert np.isclose(result.loc[0, "loan_to_income"], 0.1)


def test_two_digit_credit_year_never_uses_future_century() -> None:
    result = engineer_features(pd.DataFrame({"issueDate": ["2014-01-01"], "earliesCreditLine": ["Aug-29"]}))
    assert result.loc[0, "earliest_credit_year"] == 1929
    assert result.loc[0, "credit_history_months"] > 0
