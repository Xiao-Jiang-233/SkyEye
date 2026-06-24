# SkyEye — 天气图片分类

基于 **ConvNeXt V2 Base@384 → 知识蒸馏 → ConvNeXt V2 Tiny@384 → ONNX FP32** 的天气分类管线。

## 功能

对输入天气图片进行分类预测（当前 4 类 + 1 兜底）：

| 类名       | 中文 | 训练状态   |
| ---------- | ---- | ---------- |
| `cloudy`   | 多云 | ✓          |
| `rainy`    | 雨天 | ✓          |
| `snowy`    | 雪天 | ✓          |
| `sunny`    | 晴天 | ✓          |
| `other`    | 其他（foggy/thundery/dew/rime/sandstorm/... 自动归入） | ⏭ 跳过 |

## 技术方案

```text
ConvNeXt V2 Base 384 (Teacher)
    ↓ DKD (TCKD + NCKD) + 多尺度特征对齐 (reductions 4/8/16/32)
ConvNeXt V2 Tiny 384 (Student)
    ↓ ONNX Export (FP32)
CPU Inference (ONNX Runtime)
```

Teacher/Student 统一使用 timm 原生 head（GAP → LayerNorm → Linear(init×0.001)），同为 384 输入无需分辨率插值。Teacher LLRD layer_decay=0.6，Per-step Warmup(2ep) → Cosine(18ep, eta_min=1e-6)，DropPath=0.1, WD=0.05, EMA(0.9999)，无 DRW 过采样、无阶段分割；蒸馏共 20 轮，LR warmup 2 轮，DKD（`T=4, α=1, β=4`）前 4 轮升权，并以 `0.05` 的固定权重按 reduction `4/8/16/32` 对齐全部 4 个 Stage 特征。

训练本地 GPU 不限时，推理 CPU 总时限 70 分钟。

## 运行环境

| 组件            | 版本                                                              |
| --------------- | ----------------------------------------------------------------- |
| **Python**      | 3.13.13                                                           |
| **PyTorch**     | 2.12.0                                                            |
| **torchvision** | 0.27.0                                                            |
| **timm**        | 1.0.27                                                            |
| **onnx**        | 1.21.0                                                            |
| **onnxruntime** | 1.26.0                                                            |
| **平台**        | Windows 11 + AMD Ryzen 9 9955HX + RTX 5070 (Blackwell, CUDA 13.0) |

> 预训练模型下载已配置 HF 镜像 (`hf-mirror.com`)，国内可正常访问。

## 项目结构

```text
SkyEye/
├── main.ipynb                     # Jupyter Notebook 入口，按顺序执行训练管线
├── scripts/
│   ├── eval_full.py               # 模型评估（raw holdout / 全量）
│   ├── collect_hard_samples.py     # 错误分析：收集错分/低 margin 样本
│   └── benchmark_cpu_holdout.py    # CPU 受限环境 ONNX 测速 + 评估
├── config.py                      # 超参数统一管理 + HF 镜像配置
├── data/
│   ├── augmentations.py           # Train/Val 增强策略 (RandAugment)
│   └── dataset.py                 # 多源合并 + ImageFolder + 类别权重
├── models/
│   ├── weather_classifier.py     # WeatherClassifier: 通用 timm 骨干封装 + 中间层 hook
│   └── distill_wrapper.py         # 软标签 + 特征蒸馏训练器
├── training/
│   ├── train_teacher.py           # 教师训练 (CrossEntropy + MixUp + EMA + BF16)
│   └── distill_student.py         # 知识蒸馏入口
├── inference/
│   ├── export_onnx.py             # ONNX 导出 + 可选量化 + CPU 测速
│   └── infer.py                   # 单张/批量推理
└── utils/
    ├── metrics.py                 # F1 / 混淆矩阵 / 分类报告
    └── logger.py                  # TensorBoard 日志
```

## 数据集

数据集 6 类 × 各 10,000 张 = **60,000** 张。cloudy/rainy/snowy/sunny 参与训练（40,000 张），foggy/thundery/haze 自动跳过。

数据源合并到 `_data/weather/`（不入 git），`class_aliases` 精简为 4 条（cloud→cloudy, rain→rainy, snow→snowy, sun→sunny），未知类保留原名、下游自动跳过。

> 数据集目录使用 `_data/` 前缀，已在 `.gitignore` 中排除。

## 训练流程（本地不限时）

| 阶段                      | 内容                                              | 预估耗时     |
| ------------------------- | ------------------------------------------------- | ------------ |
| 1. Train Teacher          | ConvNeXt V2 Base@384, 单阶段 20 epochs            | 待实测 |
| 2. Distillation           | ConvNeXt V2 Base → Tiny@384, 20 epoch DKD + Feature | 待实测       |
| 3. ONNX Export            | FP32 ONNX（动态 INT8 默认关闭）                   | ~3 min       |
| 4. CPU Inference          | ONNX Runtime CPUExecutionProvider                 | <70 min/6k   |

### 训练监控（TensorBoard）

每个阶段自动写入 `results/tb_results/`，训练中/结束后均可查看：

```bash
tensorboard --logdir results/tb_results/
# 浏览器打开 http://localhost:6006
```

SCALARS 页可对比各阶段的 loss / F1 / Accuracy / per-class F1 曲线。

## 依赖安装

```bash
pip install -r requirements.txt
```

Jupyter Notebook 中按顺序执行各 Cell 即可完成训练管线。

## 相关文档

| 文档 | 说明 |
| ---- | ---- |
| [CLAUDE.md](CLAUDE.md) | 项目开发指南（配置、数据集、训练策略） |
| [docs/接口文档.md](docs/接口文档.md) | 模块 API 接口文档 |
| [docs/competition-rules.md](docs/competition-rules.md) | 比赛规则 |
| [docs/competition-faq.md](docs/competition-faq.md) | 比赛 FAQ |
