from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

from src.data_inspector import inspect_data, validate_schema
from src.data_loader import load_datasets
from src.predict import load_artifacts_and_predict, make_submission, predict_bundle
from src.train import MODEL_NAMES, train_models
from src.utils import copy_config, load_config, prepare_dirs, set_seed, setup_logging

ROOT = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="贷款违约风险预测")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("inspect", "train", "all", "predict"):
        item = sub.add_parser(command)
        item.add_argument("--data-dir", type=Path, default=ROOT / "archive")
        item.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
        item.add_argument("--sample-rows", type=int, default=None, help="仅用于调试；限制 train/testA 行数")
        if command in ("train", "all"):
            item.add_argument("--mode", choices=("quick", "full"), default="quick")
            item.add_argument("--folds", type=int, default=None, help="交叉验证折数；1=单次划分，3及以上=交叉验证")
            item.add_argument("--config", type=Path, default=ROOT / "configs" / "config.yaml")
            item.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=None, help="覆盖配置中的启用模型")
            item.add_argument("--rounds", type=int, default=None, help="覆盖启用模型的最大训练轮数")
        if command == "predict":
            item.add_argument("--model-dir", type=Path, default=ROOT / "outputs" / "models")
    return parser


def write_all_submissions(predictions, sample, test, output_dir, excel_source, best_model) -> None:
    names = {
        "lightgbm": "lightgbm_submission.csv", "catboost": "catboost_submission.csv",
        "xgboost": "xgboost_submission.csv", "simple_ensemble": "simple_ensemble_submission.csv",
        "weighted_ensemble": "weighted_ensemble_submission.csv",
    }
    for name, prediction in predictions.items():
        filename = names.get(name, f"{name}_submission.csv")
        make_submission(sample, test, prediction, output_dir / "submissions" / filename, excel_source)
    make_submission(sample, test, predictions[best_model], output_dir / "submissions" / "best_submission.csv", excel_source)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    started = time.perf_counter(); output_dir = args.output_dir.resolve(); report_dir = ROOT / "reports"
    prepare_dirs(output_dir, report_dir); logger = setup_logging(output_dir / "run.log")
    try:
        train, test, sample, infos = load_datasets(args.data_dir.resolve(), args.sample_rows)
        validate_schema(train, test, sample)
        if args.command == "inspect":
            inspect_data(train, test, sample, output_dir, report_dir)
        elif args.command in ("train", "all"):
            inspect_data(train, test, sample, output_dir, report_dir)
            config = load_config(args.config.resolve())
            effective_mode = args.mode
            if args.folds is not None:
                if args.folds < 1 or args.folds == 2:
                    raise ValueError("--folds 只能是 1，或大于等于 3")
                effective_mode = "quick" if args.folds == 1 else "full"
                config["n_splits"] = args.folds
            if args.models:
                config["enabled_models"] = args.models
            if args.rounds is not None:
                if args.rounds < 1:
                    raise ValueError("--rounds 必须大于等于 1")
                for model_name in config.get("enabled_models", MODEL_NAMES):
                    parameter_name = "iterations" if model_name == "catboost" else "n_estimators"
                    config["models"][model_name][parameter_name] = args.rounds
            set_seed(int(config["seed"]))
            result = train_models(train, config, effective_mode, output_dir)
            copy_config(args.config.resolve(), output_dir / "models")
            if args.command == "all":
                model_names = result["model_names"]
                base = {name: predict_bundle(result["bundles"][name], test) for name in model_names}
                predictions = dict(base)
                if len(base) > 1:
                    predictions["simple_ensemble"] = np.mean(list(base.values()), axis=0)
                    predictions["weighted_ensemble"] = sum(result["weights"][name] * base[name] for name in model_names)
                excel_source = infos["sample_submit"].kind.startswith("excel")
                write_all_submissions(predictions, sample, test, output_dir, excel_source, result["best_model"])
        else:
            model_dir = args.model_dir.resolve()
            if not (model_dir / "model_bundles.joblib").exists():
                raise FileNotFoundError(f"找不到已保存模型: {model_dir / 'model_bundles.joblib'}")
            predictions, _, best_name = load_artifacts_and_predict(model_dir, test)
            write_all_submissions(predictions, sample, test, output_dir, infos["sample_submit"].kind.startswith("excel"), best_name)
        logger.info("命令 %s 成功，总运行时间 %.2fs", args.command, time.perf_counter() - started)
        return 0
    except Exception as exc:
        logger.exception("执行失败: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
