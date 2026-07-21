"""Windows 一键训练入口。

可直接右击选择“使用 Python 运行”，或双击运行。默认执行全量 5 折训练，
并完成数据检查、模型评估、融合、持久化、testA 预测及提交文件生成。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import traceback
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_DIR / "archive"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs"
# 右击运行时最常修改的选项：5 折 LightGBM，每折最多训练 500 棵树。
DEFAULT_FOLDS = 50
DEFAULT_MODELS = ("lightgbm",)
DEFAULT_TREES_PER_FOLD = 1000


def find_project_python() -> Path:
    """优先使用项目虚拟环境，避免右击时误用缺少依赖的系统 Python。"""
    candidates = (
        PROJECT_DIR / ".venv" / "Scripts" / "python.exe",  # Windows
        PROJECT_DIR / ".venv" / "bin" / "python",          # 兼容其他系统
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return Path(sys.executable)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="一键完成贷款违约风险模型训练和预测")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="数据目录")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="输出目录")
    parser.add_argument("--folds", type=int, default=DEFAULT_FOLDS, help="交叉验证折数；1 表示单次 80/20 划分")
    parser.add_argument("--models", nargs="+", choices=("lightgbm", "catboost", "xgboost"), default=list(DEFAULT_MODELS), help="要训练的模型")
    parser.add_argument("--trees-per-fold", "--rounds", dest="trees_per_fold", type=int, default=DEFAULT_TREES_PER_FOLD, help="每一折最多训练的树数；可能因早停提前结束")
    parser.add_argument("--sample-rows", type=int, default=None, help="调试时限制数据行数；正式训练不要设置")
    parser.add_argument("--no-pause", action="store_true", help="结束时不等待按回车，适合命令行或自动化运行")
    parser.add_argument("--dry-run", action="store_true", help="只显示将执行的命令，不启动训练")
    return parser


def build_training_command(args: argparse.Namespace) -> list[str]:
    """构建调用现有可靠流水线的命令，不复制训练逻辑。"""
    python_executable = find_project_python()
    mode = "quick" if args.folds == 1 else "full"
    command = [
        str(python_executable),
        str(PROJECT_DIR / "run.py"),
        "all",
        "--data-dir", str(args.data_dir.resolve()),
        "--output-dir", str(args.output_dir.resolve()),
        "--mode", mode,
        "--folds", str(args.folds),
        "--models", *args.models,
        "--rounds", str(args.trees_per_fold),
    ]
    if args.sample_rows is not None:
        command.extend(["--sample-rows", str(args.sample_rows)])
    return command


def pause_if_needed(no_pause: bool) -> None:
    """右击运行时保留窗口；重定向输入或自动化环境不会阻塞。"""
    if no_pause or not sys.stdin or not sys.stdin.isatty():
        return
    try:
        input("\n按回车键关闭窗口……")
    except (EOFError, KeyboardInterrupt):
        return


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    command = build_training_command(args)
    print("=" * 68)
    print("贷款违约风险预测：一键训练")
    print("=" * 68)
    print(f"项目目录：{PROJECT_DIR}")
    print(f"Python：   {command[0]}")
    print(f"数据目录：{args.data_dir.resolve()}")
    print(f"输出目录：{args.output_dir.resolve()}")
    print(f"验证方式：{'单次 80/20 划分' if args.folds == 1 else f'{args.folds} 折交叉验证'}")
    print(f"启用模型：{', '.join(args.models)}")
    print(f"交叉验证折数：{args.folds}")
    print(f"每折最大树数：{args.trees_per_fold}（可能因 early stopping 提前结束）")
    print(f"采样行数：{args.sample_rows if args.sample_rows is not None else '不限制（全量）'}")
    print("\n本次将依次完成：数据检查 → 一次性特征工程 → 模型训练 → 评估 → 保存模型 → testA 预测 → 生成提交文件。\n")

    exit_code = 1
    try:
        if not (PROJECT_DIR / "run.py").is_file():
            raise FileNotFoundError(f"找不到训练入口：{PROJECT_DIR / 'run.py'}")
        if not args.data_dir.resolve().is_dir():
            raise FileNotFoundError(f"数据目录不存在：{args.data_dir.resolve()}")
        if not Path(command[0]).is_file():
            raise FileNotFoundError("找不到 Python 解释器。请先按照 README 创建 .venv 并安装依赖。")
        if args.folds < 1 or args.folds == 2:
            raise ValueError("交叉验证折数只能是 1，或大于等于 3")
        if args.trees_per_fold < 1:
            raise ValueError("--trees-per-fold 必须大于等于 1")
        print("执行命令：")
        print(subprocess.list2cmdline(command))
        if args.dry_run:
            print("\nDRY RUN：入口检查成功，未启动训练。")
            exit_code = 0
        else:
            completed = subprocess.run(command, cwd=PROJECT_DIR, check=False)
            exit_code = int(completed.returncode)
            if exit_code == 0:
                print("\n训练及全部后续任务已成功完成。")
                print(f"最佳提交文件：{args.output_dir.resolve() / 'submissions' / 'best_submission.csv'}")
                print(f"模型比较结果：{args.output_dir.resolve() / 'model_comparison.csv'}")
                print(f"完整日志：    {args.output_dir.resolve() / 'run.log'}")
            else:
                print(f"\n执行失败，退出码：{exit_code}")
                print(f"请查看日志：{args.output_dir.resolve() / 'run.log'}")
    except Exception as exc:
        print(f"\n启动失败：{exc}")
        traceback.print_exc()
        exit_code = 1
    finally:
        pause_if_needed(args.no_pause)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
