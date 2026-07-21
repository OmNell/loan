# 贷款违约风险预测

这是一个可直接运行的二分类机器学习工程：使用 LightGBM、CatBoost、XGBoost 预测贷款违约概率，以验证集 ROC-AUC 为主指标，并比较简单平均与非负加权融合。程序不会读取 `feature.pkl`，也不会修改原始数据。

## 1. 数据放置

默认将文件放在项目的 `archive` 目录：

```text
archive/
├── train.csv（也可以是 train.xls、train.xlsx 或无扩展名）
├── testA.csv
├── sample_submit.csv
└── feature.pkl（程序忽略）
```

程序读取文件头判断真实格式。OLE/BIFF、OOXML 和逗号/制表符/分号/竖线分隔文本均可识别，并尝试 UTF-8、GB18030 等常见编码。首次读取后会在 `archive/.parquet_cache` 生成缓存；仅当源文件路径、大小和修改时间均未改变时复用。

## 2. 环境安装

建议使用 64 位 Python 3.10–3.12。Windows PowerShell 示例：

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

如果系统没有 Python，也可先安装 [uv](https://docs.astral.sh/uv/)，然后执行：

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

## 3. 常用命令

以下命令均在项目根目录运行。路径含中文或空格时请保留引号。

### Windows 一键运行

直接右击项目根目录中的 `start.py`，选择“使用 Python 运行”（也可以双击）。它会自动使用项目的 `.venv`，当前默认只训练 LightGBM，并执行数据检查、一次性特征工程、评估、保存模型、testA 预测和提交文件生成。成功或失败后窗口会等待按回车，不会一闪而过。

也可以从命令行调用这个简化入口：

```powershell
# 按 start.py 顶部默认折数进行全量 LightGBM 训练
.venv\Scripts\python.exe start.py --no-pause

# 改成 3 折交叉验证
.venv\Scripts\python.exe start.py --folds 3 --no-pause

# 每一折最多训练 300 棵树
.venv\Scripts\python.exe start.py --trees-per-fold 300 --no-pause

# 先用 20000 行调试
.venv\Scripts\python.exe start.py --sample-rows 20000 --no-pause

# 只进行一次 80/20 划分（日志显示 fold 1/1）
.venv\Scripts\python.exe start.py --folds 1 --no-pause

# 只检查入口、路径和将执行的命令
.venv\Scripts\python.exe start.py --dry-run --no-pause
```

如果数据不在默认 `archive` 目录，可以增加 `--data-dir "数据目录"`。右击运行时使用 `start.py` 顶部配置的默认折数；需要改变折数或路径时可以修改顶部常量，或使用上面的命令行方式。

```powershell
# 检查全量数据并生成报告
.venv\Scripts\python.exe run.py inspect --data-dir "C:\Users\王成源\Desktop\loan\archive"

# 默认 quick：80/20 分层划分，训练并预测
.venv\Scripts\python.exe run.py all --data-dir "C:\Users\王成源\Desktop\loan\archive" --mode quick

# 小规模调试（同时截取 testA 和模板的前 20000 行）
.venv\Scripts\python.exe run.py all --data-dir "C:\Users\王成源\Desktop\loan\archive" --mode quick --sample-rows 20000

# full：5 折 OOF 评估和融合；耗时、模型文件体积约为 quick 的 5 倍
.venv\Scripts\python.exe run.py all --data-dir "C:\Users\王成源\Desktop\loan\archive" --mode full

# 只训练和保存模型，不产生提交文件
.venv\Scripts\python.exe run.py train --data-dir "C:\Users\王成源\Desktop\loan\archive" --mode quick

# 加载模型预测，不重新训练
.venv\Scripts\python.exe run.py predict --data-dir "C:\Users\王成源\Desktop\loan\archive" --model-dir outputs/models

# 测试
.venv\Scripts\python.exe -m pytest -q
```

`--sample-rows` 只用于调试，不传即使用全部行。调试提交文件只包含所选 testA 子集，不能用于正式提交。

## 4. 项目目录

```text
run.py                    命令行入口
configs/config.yaml       模型和验证参数
src/data_loader.py        文件探测、试读和 Parquet 缓存
src/data_inspector.py     字段与质量检查
src/feature_engineering.py 特征工程
src/preprocessing.py      防泄漏的折内预处理
src/models.py             三模型创建与兼容训练
src/train.py              quick/full 训练流程
src/evaluate.py           指标和图片
src/ensemble.py           简单/加权融合
src/predict.py            模型加载、预测、提交校验
tests/                    单元和轻量烟雾测试
reports/                  数据检查报告
outputs/                  指标、图片、模型和提交文件
```

## 5. 模型与指标

- LightGBM：基于直方图和叶子优先生长，训练快，适合大规模表格数据。
- CatBoost：原生处理类别特征，可降低手工编码带来的信息损失。
- XGBoost：成熟稳定的梯度提升树实现，本项目使用 CPU 友好的 `hist` 算法。

ROC-AUC 衡量随机抽取一个违约样本时，其风险分数高于非违约样本的概率，越接近 1 越好。PR-AUC 更关注违约这一少数类，在类别不均衡时很有参考价值。KS 是 ROC 曲线上真正率与假正率的最大差值，越大说明模型区分能力越强。

Accuracy、Precision、Recall、F1 和混淆矩阵使用固定阈值 0.5；程序还会在验证集上计算最佳 F1 阈值，但提交始终写概率。融合权重只由验证预测或 OOF 预测确定，绝不查看 testA 标签或按 testA 结果选方案。

## 6. 输出文件

- `reports/data_report.md`：数据规模、标签比例、重复、常量和近似常量说明。
- `outputs/data_summary.csv`、`missing_values.csv`：机器可读的数据质量结果。
- `outputs/model_comparison.csv/json`：五种方案的全部验证指标。
- `outputs/best_thresholds.json`：各方案验证集最佳 F1 阈值。
- `outputs/plots/`：ROC、PR、混淆矩阵、AUC 对比、三个模型前 30 特征重要性。
- `outputs/models/`：模型折包、预处理器、类别映射、特征清单、权重、元数据和配置副本。
- `outputs/submissions/`：三个基础模型、两种融合以及自动最佳方案共六个 CSV。

最终结果通常读取：

```python
import pandas as pd
result = pd.read_csv("outputs/submissions/best_submission.csv")
print(result.head())
```

其中 `id` 与 testA 原顺序完全一致，`isDefault` 是 0 到 1 的违约概率。如果原模板真实格式是 Excel，程序还会额外写同名 `.xlsx`。

## 7. 修改参数

当前 `configs/config.yaml` 中的 `enabled_models: [lightgbm]` 表示只启用 LightGBM。要恢复全部模型，可改成：

```yaml
enabled_models: [lightgbm, catboost, xgboost]
```

交叉验证折数和 LightGBM 树数是两个不同参数：

- `start.py` 顶部的 `DEFAULT_FOLDS` 控制交叉验证折数，例如设为 5 会看到 `fold 1/5` 到 `fold 5/5`。设置为 1 才会使用单次 80/20 划分。
- `DEFAULT_TREES_PER_FOLD` 控制每一折最多训练多少棵树，并临时覆盖配置中的 `models → lightgbm → n_estimators`。它不是折数。
- `early_stopping_rounds: 50` 表示验证 AUC 连续 50 棵树没有改善就提前停止，所以每折实际树数可能小于 500。

命令行可用 `--folds 3` 修改折数，使用 `--trees-per-fold 300` 修改每折最大树数。随机种子默认为 42。

训练时默认显示每一折的迭代进度条，包括当前树数、每折最大树数、速度和耗时。进度条数量等于 `DEFAULT_FOLDS`。早停后进度条可能在未达到 100% 时结束，这是正常现象。如不希望显示，将配置中的 `show_progress: true` 改成 `false`。特征工程在内存中只执行一次并供全部折复用。

不建议加入 StandardScaler、SMOTE、大规模 One-Hot 或用全量标签计算的目标编码。本工程对每个 holdout/折只在训练部分拟合中位数和类别映射，再用于对应验证集与 testA。

## 8. 常见报错

- “找不到数据文件”：确认 `--data-dir` 正确，文件主名严格为 train、testA、sample_submit。
- “缺少依赖”：激活正确虚拟环境并重新执行 `pip install -r requirements.txt`。
- Excel 引擎错误：旧 `.xls` 需要 `xlrd`，`.xlsx` 需要 `openpyxl`；requirements 已包含二者。
- train/test 字段不一致：不要手工删列；程序要求除 `isDefault` 外名称和顺序一致。
- sample_submit 异常：模板必须恰好是 `id,isDefault`，行数和 id 顺序与 testA 相同。
- Parquet 缓存异常：可删除 `archive/.parquet_cache` 后重跑；原始文件不会受影响。
- PowerShell 禁止激活脚本：无需激活，直接使用 `.venv\Scripts\python.exe` 即可。

## 9. 内存不足

先用 `--sample-rows 20000` 验证流程。正式训练可减少配置中的树数和深度、关闭其他大型程序，并优先使用 quick。全量读取本身仍需要足够内存；Parquet 缓存能减少后续解析时间，但不会降低训练数据驻留内存。项目不创建高基数 One-Hot 矩阵，类别特征仅使用原生类别或序数编码。
