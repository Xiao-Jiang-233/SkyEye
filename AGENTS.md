# CLAUDE.md

This file provides guidance to AI coding assistants (Claude Code / Codex) when working with code in this repository.

## 项目概述

项目名：**SkyEye**，天气图片分类任务。`class_names` 共 5 类，当前训练 4 类（`skip_classes: ["other"]`）。
dew/rime/sandstorm/foggy/thundery 等不匹配 class_names 的类别自动跳过，不加载不更名。
技术方案：ConvNeXt V2 Base@384（教师）→ 跨分辨率 DKD + 多尺度特征蒸馏 → ConvNeXt V2 Tiny@224（学生）→ ONNX FP32。
比赛约束：GPU 训练 → CPU 推理，推理总时限 70 分钟（训练本地不限时）。评分 Macro F1 × 100，同分按推理速度排名。规则详见 [docs/competition-rules.md](docs/competition-rules.md) 和 [docs/competition-faq.md](docs/competition-faq.md)。
历史最佳：ConvNeXt V2 Base 教师 Macro F1 0.9345；ConvNeXt V2 Tiny 蒸馏学生 Macro F1 0.9527（学生超越教师）。

## 开发环境

- **操作系统**: Windows 11
- **CPU**: AMD Ryzen 9 9955HX（16 核 32 线程）
- **GPU**: RTX 5070（Blackwell，CUDA 13.0 / cu130）
- **运行时环境**: Python 3.13.x | PyTorch 2.12.0+cu130 | CUDA
- **虚拟环境**: `.venv/`（已在 `.gitignore` 中排除）
- 开发方式：纯模块化 `.py` 文件，`main.ipynb` 作为 Jupyter 入口
- 模块结构：`config.py`（超参数）→ `data/`（file_index 五步管线 + dataset 加载 + augmentations 增强）→ `models/`（timm骨干封装+蒸馏）→ `training/`（教师训练+蒸馏）→ `inference/`（ONNX导出+CPU推理）→ `utils/`（指标+日志）
- **Windows 特别说明**：
  - **必须使用 PowerShell 运行命令**，不通过 Bash 执行 Python/系统操作
  - **运行 Python 前必须设置 `$env:PYTHONIOENCODING = 'utf-8'`**，避免 GBK 编码报错
  - `num_workers` 设为 0，避免 Windows IPC 共享内存压力
  - `pin_memory` 自动检测 CUDA 可用性
  - 混合精度（BF16）仅在 CUDA 上生效，CPU 上自动跳过
  - 数据集路径通过 `config.py` 中的 `data_roots: "auto"` 自动发现

## 目录结构

| 路径                               | 用途                                                                           |
| ---------------------------------- | ------------------------------------------------------------------------------ |
| `main.ipynb`                       | Jupyter Notebook 入口，按阶段调用各 .py 模块                                   |
| `scripts/eval_full.py`             | 模型评估脚本（默认完整 holdout evaluation）                                    |
| `scripts/benchmark_cpu_holdout.py` | CPU 受限环境 ONNX 端到端测速 + 推理评估（支持 2 核/8G 内存限制）               |
| `scripts/collect_hard_samples.py`  | 教师模型错误分析：收集错分样本和低 margin 样本，输出 JSON + 分类图片           |
| `tests/`                           | 单元测试（teacher_loss / artifacts / cpu_benchmark）                           |
| `data/file_index.py`               | 五步数据管线：扫描建指纹 → 分裂 → 平衡取整 → 移动 → 清理                     |
| `datasets/`                        | 导入的数据集，**只读**，通过 `data/file_index.py` 扫描到 `_data/tmp/`          |
| `_data/.skyeye_index.json`         | 全局指纹缓存（SHA-256 只算一次，二次运行 0.1s 命中）                           |
| `_data/weather/train/`             | 训练集（去重后 ~34,700 张）                                                    |
| `_data/weather/test/`              | 测试集（Kaggle + 补充 = 6,400 张，每类 1,600 均衡 15.6%）                     |
| `results/`                         | 训练结果和模型检查点存放处                                                     |
| `results/checkpoints/`             | 完整训练周期备份（默认保留最近 3 个，可用于中断续训）                          |
| `results/tb_results/`              | TensorBoard 日志存放处                                                         |
| `results/error_analysis/`          | 错误分析产物（JSON + 图片），已 gitignore                                      |
| `_OVERVIEW.md`                     | 项目介绍，**从 README.md 自动同步**，请勿手动编辑，修改 README.md 后 pull 即可 |
| `docs/接口文档.md`                 | 模块 API 接口文档                                                              |
| `docs/competition-rules.md`        | 比赛规则文件                                                                   |
| `docs/competition-faq.md`          | 比赛 FAQ                                                                       |
| `app_spec.yml`                     | 定义模型输入输出，用于部署服务（待创建）                                       |

## 数据管线

### 架构（`data/file_index.py` 五步管线）

```
[1] build:   datasets → _data/tmp/<source>/<class>/ + .skyeye_index.json (SHA-256)
[2] split:   按源名分 train/test，过滤无关类
[3] balance: test 取整 ceil(100)，train 取整 floor(100)，多余丢弃
[4] move:    按列表移动 → _data/weather/train/ + test/
[5] clean:   删除 _data/tmp/
```

缓存：`.skyeye_index.json` 记录每张图片的 SHA-256、来源、状态。源文件不变则跳过扫描（二次运行 0.1s）。

### 训练集

`datasets/<hash>/weather_classification/` — 4 类 × 10,000 张，去重后 **~34,700** 张：

| 目录      | 数量   | 中文 |
| --------- | ------ | ---- |
| `cloudy/` | 10,000 | 多云 |
| `rainy/`  | 10,000 | 雨天 |
| `snowy/`  | 10,000 | 雪天 |
| `sunny/`  | 10,000 | 晴天 |

> `haze`/`foggy`/`thundery` 不在 `class_names` → 跳过

### 测试集（Kaggle 外部数据源）

| 数据集 | 文件数 | 可用 |
| ----- | ------ | ---- |
| rome-weather-classification | 200 | 197 |
| pratik2901 multiclass | 768 | 747 |
| vijaygiitk multiclass | 850 | 85* |
| jehanbhathena weather-dataset | 1,147 | 1,130 |

> *vijaygiitk 与 pratik2901 大量重叠（Kaggle 镜像数据集）

最终测试集：**6,400** 张（每类 1,600 均衡，15.6%），Kaggle 不足部分从训练集按比例补充。

### 类名匹配

`class_aliases`（训测共用）统一映射：

```python
"class_aliases": {
    "cloud": "cloudy", "rain": "rainy", "snow": "snowy", "sun": "sunny",
    "Cloudy": "cloudy", "Rainy": "rainy", "Snowy": "snowy", "Sunny": "sunny",
    "Rain": "rainy", "Shine": "sunny", "shine": "sunny",
},
```

## 常用命令

```powershell
# 运行前必须设置 UTF-8 编码，避免 Windows GBK 报错
$env:PYTHONIOENCODING = 'utf-8'

# 创建虚拟环境（首次）
python -m venv .venv

# 激活虚拟环境（PowerShell）
.venv\Scripts\Activate.ps1

# 安装依赖
pip install -r requirements.txt

# 单张图片推理
python -m inference.infer <image_path>

# 完整 holdout val 15% 评估
python scripts/eval_full.py

# 全量 40k 评估（含训练样本，仅调试）
python scripts/eval_full.py --full

# 教师模型错误分析（holdout 6k）
python scripts/collect_hard_samples.py

# 教师模型错误分析（全量 40k）
python scripts/collect_hard_samples.py --full

# TensorBoard 可视化
tensorboard --logdir results/tb_results/

# CPU 受限环境 benchmark（2 核/8G，折算到 2.6 GHz）
python scripts/benchmark_cpu_holdout.py --cores 2 --memory-gb 8 --target-ghz 2.6

# 运行测试
python -m pytest tests/ -v
```

## 训练策略

### 教师模型优化组合

单阶段 Cosine 训练，共 10 epoch，无 SAM、无 EMA。Per-step Warmup(2ep) → Cosine(8ep, eta_min=1e-6)，LLRD layer_decay=0.8。对齐 ConvNeXt V2 官方 finetune 风格，无 DRW 过采样、无阶段分割。

| 策略          | 参数                                         | 说明                                                                 |
| ------------- | -------------------------------------------- | -------------------------------------------------------------------- |
| 分类头        | GAP → LayerNorm → Linear(init×0.001)         | 保留预训练 LayerNorm，小初始化新 FC（pre_logits=False）              |
| LLRD          | layer_decay=0.8, head_lr=1.5e-4, min_lr=1e-6 | 13 层分组逐层衰减，stem→head 渐进放权；norm/bias 不做 weight decay   |
| Per-step 调度 | Warmup(2ep) → Cosine(8ep)                    | 所有参数组共享倍率，替代 epoch 级调度                                |
| CrossEntropy  | label_smoothing=0.1                          | 软化标签防过自信；配合手动 class_weight 补偿少数类                   |
| MixUp         | α=0.2, warmup 2ep, off at epoch 7            | 动态 MixUp：前期抹平决策边界，后期依赖硬标签精细收敛                 |
| DropPath      | 0.3                                          | Stochastic Depth（强化正则，延缓过拟合拐点）                         |
| Weight Decay  | 0.05                                         | 对齐官方 ConvNeXt V2 finetune                                        |
| BF16 AMP      | autocast + clip_grad                         | RTX 5070 原生支持，无需 GradScaler                                   |
| Grad Clip     | 3.0                                          | 收紧裁剪，保护底层特征                                               |
| Class Weight  | {"cloudy": 0.58, "rainy": 3.5, ...}          | 手动逆频率加权，Rainy 3.5 加大错分惩罚                               |
| Random Erasing| prob=0.25                                    | 强制模型关注局部纹理（雨丝/水渍），区分 Cloudy↔Rainy                 |
| Betas         | [0.9, 0.99]                                  | 短二阶矩窗口，小数据集加速梯度适应                                   |
| Channels Last | True                                         | NHWC 内存格式 → tensor core 吞吐 +10-20%                             |

> EMA 已移除 — 35k 均衡数据 + 短训练（<15 Epoch）场景下 Raw 权重始终优于 EMA。

当前架构为 ConvNeXt V2 Base@384 → ConvNeXt V2 Tiny@224（**跨分辨率 KD**，Teacher384Wrapper 将学生 224 输入上采样到 384）。KD 特征按 reduction `8/16/32` 对齐 3 个 Stage。旧 ConvNeXt V1 / MobileNetV4 checkpoint 与训练备份均不兼容，必须重新训练。

蒸馏默认使用**平台数据集** (`datasets/官方数据集/`) stratified split 15% val + 逆频率 class_weight；若目录不存在则回退到 SkyEye 五步管线。

学生蒸馏 12 轮，LLRD layer_decay=0.8，LR warmup 2 轮。logits 蒸馏采用 DKD：`CE + warmup × (1×TCKD + 8×NCKD)`，温度 `T=3.0`，前 4 epoch 线性升权；另加固定权重 `0.5` 的多尺度特征 MSE（L2 归一化，reductions 8/16/32）。学生 LLRD+proj 使用 Step-level Warmup(2ep)→Cosine(10ep)。最佳学生按 Val Macro F1 选择。

### 已知经验

- **SAM 对该任务无效**：SAM rho=0.05 导致 Macro F1 从 0.8931 跌到 0.8744，已移除
- **EMA 对该任务无效**：35k 均衡数据 + 短训练（<15 Epoch）场景下 Raw 权重始终优于 EMA，已移除
- **cloudy 是唯一瓶颈**：主要混淆 cloudy↔rainy（雨后积水特征）、cloudy↔sunny
- **模型严重过自信**：91% 样本 margin>0.99，教师 softmax 总是有峰值，从不输出均匀分布
- **标签噪声很少**：全量 40k 中仅约 200 张可疑标签错误（Tier 1+2），不到 0.5%
- **学生超越教师**：蒸馏学生 F1 0.9527 > 教师 0.9345，跨分辨率 + DKD（β=8.0）+ 加强特征权重 0.5 组合高效
- **动态 MixUp 有效**：前期 α=0.2 + warmup 2ep + off epoch 7 消除后期梯度尖峰
- **手动 class_weight 有效**：Rainy 3.5 权重显著提升 recall 而不牺牲其他类
- **教师训练指标口径**：训练侧记录 Objective Loss / Grad Norm / Layer-wise LR；每轮验证 raw 权重，按 Val Macro F1 选择最佳 checkpoint
- **蒸馏训练指标口径**：训练侧记录 Objective/KD(含 TCKD/NCKD)/Feature loss；验证侧记录同口径 loss + F1/Acc + per-class F1 + 混淆率。最佳学生按 `Val Macro F1` 选择
- **教师直接部署不可行**：教师模型 ONNX 体积大、CPU 推理慢，超比赛 70 分钟限制。蒸馏到轻量学生模型（ConvNeXt V2 Tiny@224）是必须的
- **两种蒸馏数据模式**：平台数据集（stratified split + class_weight）或 SkyEye 五步管线（向后兼容）

## 注意事项

- **`_OVERVIEW.md` 是 `README.md` 的镜像文件，修改项目概述时只改 `README.md`，完成后 `cp README.md _OVERVIEW.md` 同步即可**
- **必须使用 PowerShell**，不通过 Bash 执行 Python/系统命令
- **运行 Python 前必须 `$env:PYTHONIOENCODING = 'utf-8'`**，避免 Windows GBK 编码崩溃
- 类名匹配规则：`class_aliases` 映射 → 模糊匹配 → 无匹配自动跳过（不加载不更名）
- `datasets/` 目录是只读的，不可直接修改其中的文件
- 预训练模型下载已配置 HF 镜像：`config.py` 中 `HF_ENDPOINT=https://hf-mirror.com`
- 训练结果务必指定输出到 `results/` 目录
- `.venv/` 是本地虚拟环境目录（已在 `.gitignore` 中排除）
- `_data/` 是数据管线产物：`.skyeye_index.json`（全局指纹）+ `weather/train/` + `weather/test/`（已在 `.gitignore` 中排除）
- **Windows**：`num_workers=0`，避免 IPC 共享内存压力
- **Windows**：`fp16`/BF16 混合精度仅在 CUDA 上生效，CPU 训练自动跳过
- BF16 autocast 用于训练（RTX 5070 原生支持，无需 GradScaler）
- TensorBoard 仅使用 SCALARS 标签页（loss/F1/Acc/per-class F1），无 GRAPHS/PROFILE/HISTOGRAMS
- 训练周期备份格式为 v2，内嵌最佳权重、完整 EMA（含 BN buffers）、DataLoader 状态和 TensorBoard run id；旧版备份不兼容
- ONNX 自动加载前必须通过 manifest 校验（checkpoint 哈希、类别、架构、输入尺寸）
- `active_class_names` = `class_names` - `skip_classes`，推理/ONNX 构建必须用此而非 `class_names`（否则维度错位）
- 教师模型最终保存到 `results/teacher_best.pth`（训练周期备份在 `results/checkpoints/teacher/`）
- 学生蒸馏最优保存到 `results/student_best.pth`（训练周期备份在 `results/checkpoints/distill/`）
- 蒸馏默认使用 `platform_data_root`（`datasets/官方数据集/`）stratified split；不存在则回退 SkyEye 五步管线
- **NotebookEdit**：`git checkout`/`git stash` 后需先重新 `Read` notebook，否则会报 "modified since read" 错误
- **nn.Module 损失函数**：带 buffer 的损失需 `.to(device)`，`register_buffer` 确保 buffer 随 module 移动
- **分批 commit**：同一文件跨批次改动交织时，`git add -p` 处理不了。正确方式：备份最终状态 → reset → 逐批手动编辑 → 逐批 commit

## 核心依赖

基准版本：**torch 2.12.0 / torchvision 0.27.0**

```bash
pip install -r requirements.txt
```

| 包                                        | 版本   |
| ----------------------------------------- | ------ |
| torch                                     | 2.12.0 |
| torchvision                               | 0.27.0 |
| timm                                      | 1.0.27 |
| onnx                                      | 1.21.0 |
| onnxruntime                               | 1.26.0 |
| tqdm / scikit-learn / scipy / tensorboard | latest |

> RTX 5070（Blackwell）驱动 ≥596 支持 CUDA 13.0，与 cu130 索引完全兼容。
