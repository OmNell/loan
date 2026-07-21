import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.ensemble import find_best_weights
from src.preprocessing import TabularPreprocessor
from start import build_parser, build_training_command


def test_preprocessor_unknown_category_and_alignment() -> None:
    train = pd.DataFrame({"id": [1, 2, 3], "grade": ["A", "B", "A"], "purpose": [1, 2, 1], "loanAmnt": [10, 20, 30], "annualIncome": [100, 200, np.nan]})
    test = pd.DataFrame({"id": [4], "grade": ["G"], "purpose": [999], "loanAmnt": [5], "annualIncome": [0]})
    pre = TabularPreprocessor("xgboost").fit(train)
    a, b = pre.transform(train), pre.transform(test)
    assert list(a.columns) == list(b.columns)
    assert np.isfinite(b.to_numpy(dtype=float)).all()


def test_ensemble_constraints() -> None:
    y = np.array([0, 0, 1, 1])
    predictions = {"a": np.array([.1, .2, .8, .9]), "b": np.array([.2, .4, .6, .8]), "c": np.array([.4, .3, .7, .6])}
    weights, pred = find_best_weights(y, predictions)
    assert np.isclose(sum(weights.values()), 1)
    assert all(value >= 0 for value in weights.values())
    assert roc_auc_score(y, pred) == 1.0


def test_one_click_command_uses_all_pipeline() -> None:
    args = build_parser().parse_args(["--sample-rows", "100", "--no-pause"])
    command = build_training_command(args)
    assert "all" in command
    assert command[command.index("--mode") + 1] == "full"
    assert command[command.index("--folds") + 1] == str(args.folds)
    assert command[command.index("--sample-rows") + 1] == "100"
