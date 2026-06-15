# EfficientNet + 知识蒸馏 + 结构化剪枝 — 设计文档（修订版）

> 日期：2026-06-08（修订） | 项目：SkyEye | 赛题：智海算法调优 | 状态：教师训练已完成

## 一、比赛规则（来源：官方规则文件 + FAQ）

| 项目 | 内容 | 来源 |
|------|------|------|
| 任务 | 天气图片分类 | 规则文件 §六 |
| 类别 | FAQ 说 4 类，但 MO 平台测试集实际 6 类 → **先保持 6 类** | Q28/Q35/Q44 |
| 评分 | **Macro F1 × 100**，同分按推理速度排名 | 规则文件 §七.1, Q40 |
| 推理 | **CPU**，测试集几千张，总时限 **≤ 70 分钟**（整体，非单张） | Q30, Q37, Q41, Q60 |
| 训练 | **本地不限时**，提交推理代码 + 权重即可 | Q46, Q52 |
| 提交 | 仅一次提交机会，无实时排行榜 | Q27, Q48 |
| 框架 | 推荐 PyTorch，可用预训练模型，可安装第三方库 | Q36, Q53, Q59 |
| 违规 | 禁止外接大模型 API，可用大模型辅助编程 | Q54 |

### 评分与排名规则（规则文件 §七.4）

```
1. 最终得分 = Macro F1 × 100（省赛系统自动评分）
2. 同分 → 模型推理时间由短到长排序
3. 仍相同 → 代码执行效率（内存占用、CPU/GPU 利用率）
4. 仍相同 → 代码规范性（注释完整性、结构清晰度）
```

### 关键时间线

| 节点 | 时间 |
|------|------|
| 报名截止 | 2026-06-15 |
| 预选赛（省赛）| 2026-06-25 ~ 06-27（3 天，含训练） |
| 数据集发布 | 开赛提供 |
| 初赛成绩 | 7 月初 |

## 二、与上一版设计的核心变化

| 变化项 | 旧假设 | 新认识 | 影响 |
|--------|-------|--------|------|
| 参数限制 | ≤ 3M（自定）| **无硬性限制** | 剪枝从刚需降级为速度优化项 |
| 70 分钟 | GPU 训练时限（误读）| **CPU 推理总时限** | 训练不限时，推理按几千张整体计时 |
| 训练 | 必须在时限内完成 | 本地 RTX 5070 **不限时** | 可放心增加 epoch、尝试更强策略 |
| 评分 | 仅看 Macro F1 | Macro F1 × 100 + **速度 tiebreaker** | 推理速度从无关紧要变成第二排序指标 |

## 三、类别架构（保持不变）

`class_names` 共 7 类（6 核心 + `other` 兜底），当前训练 6 类：

| 类 | 训练 | 数据量 | 说明 |
|---|---|---|---|
| cloudy | ✓ | 10,000 | 多云 — 最大混淆源 |
| foggy | ✓ | 10,000 | 雾霾 |
| rainy | ✓ | 10,000 | 雨天 |
| snowy | ✓ | 10,000 | 雪天 — F1 > 0.95 |
| sunny | ✓ | 10,000 | 晴天 — 1478 张误判为 cloudy（已从 2004 改善） |
| thundery | ✓ | 10,000 | 雷暴 — F1 > 0.97 |
| other | ⏭ skip | ~2,550 | dew/rime/sandstorm → 归入 other |

> Q28/Q35 说 4 类（多云/雨天/雪天/晴天），但 Q44 指出 MO 平台实际有 6 类测试集。为安全起见保持 6 类，确认后再调整。

## 四、技术方案

### 4.1 整体流程

```
ConvNeXt-Small (教师, 384px)
    │ CrossEntropy + MixUp + EMA + Sunny Oversampling
    ▼
teacher_best.pth (当前: Holdout Raw Macro F1 0.8735)
    │ DKD (TCKD + NCKD) + Feature MSE
    ▼
MobileNetV4-Conv-Medium (学生, 256px, 蒸馏后)
    │ ONNX 导出 (opset=17, FP32)
    ▼
weather_model.onnx → CPU 推理
```

**剪枝与量化均为可选实验**：默认部署 MobileNetV4 FP32 ONNX。动态 INT8 在当前 Ryzen/ORT 环境中显著减速，不能作为默认路径。

### 4.2 剪枝策略调整

| 项 | 旧 | 新 |
|----|----|----|
| 是否必要 | 是（为 ≤3M）| **否**（无参数限制）|
| 触发条件 | 默认执行 | **仅当 FP32 ONNX 在目标低配 CPU 上超时** |
| 剪枝率 | 40% | **20-25%**（轻量，保精度） |
| 方式 | 渐进式 2 轮 | **一次性**（中等剪枝率下一次性和渐进等价）|

原因：
1. F1 是主排序指标，剪枝丢的每一分都可能直接拉低排名
2. MobileNetV4-Medium@256 的 FP32 ONNX 已有较高 CPU 吞吐
3. 速度 tiebreaker 只在 F1 相同时触发，优先级低

### 4.3 推理速度优化（tiebreaker 相关）

即使不剪枝，以下手段也能有效加速 CPU 推理：

- **FP32 ONNX 图优化**：当前默认且实测最快
- **静态 INT8/QAT**：仅在真实数据校准和目标 CPU 实测后考虑；不使用动态 INT8
- **ONNX Runtime 线程数调优**：匹配评测 CPU 核数
- **批处理推理**：一次喂多张图，减少 Python 循环和 ONNX session 调用开销
- **图像预处理管线化**：numpy/opencv 批量 Resize→CenterCrop→Normalize
- 如果还不够：**轻量剪枝 20-25%**（一次性 L2 结构化剪枝 + 10 epoch 微调）

## 五、训练策略

### 5.1 教师训练（ConvNeXt-Small, 384px）

训练不限时，当前 20 epoch 方案（P1: 12 + P2: 8）。P2 占后 40%，用于 sunny 过采样后的边界校准。SAM 已移除（实验证明导致 F1 从 0.8931 跌至 0.8744）。

| 阶段 | Epochs | 策略 |
|------|--------|------|
| Phase 1 | 1-12 | 标准采样 + CrossEntropy + MixUp α=0.1；前 2 轮 LR warmup |
| Phase 2 | 13-20 | sunny 2× + CrossEntropy + MixUp α=0.1 + 低 LR |

**sunny→cloudy 混淆四方案**：

| 方案 | 实现 | 生效位置 |
|------|------|----------|
| A: Logit Adjustment | 教师/学生分别使用 `teacher_logit_bias` / `student_logit_bias` | evaluate() + eval_full + ONNX |
| B: Cost-Sensitive Loss | 已关闭；消融无稳定收益 | 可选实验 |
| C: Sunny Oversampling | Phase 2 对 sunny 做 2× 过采样 | Phase 2 数据加载 |
| D: Per-Class Smoothing | 已关闭；避免与 MixUp 重复软化 | 可选实验 |

历史组合曾降低 sunny→cloudy 混淆，但在独立消融中 ConfusionPenalty 未体现稳定收益；当前仅保留已验证有效的 sunny 过采样，其他定向损失默认关闭。

### 5.2 知识蒸馏（ConvNeXt-Small → MobileNetV4-Medium）

```
Loss = CE(student, labels)
     + warmup × [α × TCKD + β × NCKD]
     + feature_weight × MSE(proj(feat_S), feat_T)
```

参数：T=4, α=1, β=8, DKD warmup=4, feature_weight=0.1,
epochs=20, lr=3e-4, LR warmup=2

### 5.3 可选：轻量剪枝（仅当需要时）

```
加载蒸馏 B0 → 一次性 L2 结构化剪枝 25% → 微调 10 epoch → 固化 → ONNX INT8
```

## 六、推理与导出

```
PyTorch B0 (.pth)
  → torch.onnx.export (opset=13, dynamic_batch=True)
  → weather_model.onnx (FP32)
  → onnxruntime.quantization.quantize_dynamic (QInt8)
  → weather_model_int8.onnx
```

## 七、关键参数

| 参数 | 值 | 说明 |
|------|-----|------|
| `teacher_img_size` | 384 | ConvNeXt-Small 预训练分辨率 |
| `student_img_size` | 256 | MobileNetV4 学生与部署分辨率 |
| `batch_size` | 8 | RTX 5070 8GB |
| `num_classes` | 6 | cloudy/foggy/rainy/snowy/sunny/thundery |
| `teacher_lr` | 3e-5 | 预训练 ConvNeXt backbone 学习率 |
| `teacher_head_lr` | 3e-4 | 新初始化线性分类头学习率（10×） |
| `use_focal_loss` | false | 六类均衡且存在冲突标签，默认使用 CrossEntropy |
| `focal_gamma` | 1.0 | 仅在重新启用 FocalLoss 时生效 |
| `mixup_alpha` | 0.1 | 唯一软标签正则；消融实验最优 |
| `per_class_label_smoothing` | `{}` | 当前关闭 |
| `teacher_logit_bias` | `{}` | 独立 evaluation 无收益，当前关闭 |
| `student_logit_bias` | `{}` | 默认关闭；蒸馏后仅在独立 evaluation 有收益时启用 |
| `confusion_penalty_weight` | 0.0 | 当前关闭；避免与 sunny 过采样重复校正 |
| `sam_rho` | 0.05 | 已移除，仅保留历史记录 |
| `ema_decay` | 0.99993 | 半衰期约 1.8-2.1 epoch；按 EMA Raw Macro F1 选优 |
| `dkd_temperature` | 4.0 | DKD 温度 |
| `dkd_alpha` | 1.0 | TCKD 权重 |
| `dkd_beta` | 8.0 | NCKD 权重 |
| `dkd_warmup_epochs` | 4 | 前 4 轮升权，保留 17 轮完整 DKD |
| `label_smoothing` | 0.0 | |
| `prune_ratio` | 0.25（可选）| 仅速度需要时启用 |
| `prune_iterations` | 1（可选）| 一次性剪枝 |

## 八、预期与实际效果

| 阶段 | 模型 | Macro F1（预期） | Macro F1（实际） | 备注 |
|------|------|:---:|:---:|------|
| Historical Teacher | EfficientNet-B4 | ~0.88 | **0.8735** | 旧架构固定 15% Holdout Raw |
| Teacher | ConvNeXt-Small@384 | — | — | 待重新训练 |
| KD 蒸馏 | MobileNetV4-Medium@256 | — | — | 待训练 |
| ONNX | FP32 CPU | — | — | 动态 INT8 默认关闭 |
| +轻量剪枝(可选) | B0 pruned 25% | ~0.84 | — | 仅速度需要时启用 |

## 九、目录结构（不变）

```
SkyEye/
├── main.ipynb                      # Jupyter 入口
├── config.py                       # 超参数 + HF 镜像
├── scripts/
│   └── eval_full.py                # 全量 60k 评估
├── data/
│   ├── dataset.py                  # 多源合并 + DataLoader
│   └── augmentations.py            # RandAugment + MixUp
├── models/
│   ├── weather_efficientnet.py     # EfficientNet 封装
│   └── distill_wrapper.py          # 蒸馏训练器
├── training/
│   ├── train_teacher.py            # 教师训练（CrossEntropy+MixUp+EMA+Sunny Oversampling）
│   ├── distill_student.py          # 知识蒸馏
│   └── prune_finetune.py           # 剪枝 + 微调（可选）
├── inference/
│   ├── export_onnx.py              # ONNX + INT8 + 测速
│   └── infer.py                    # 单张/批量推理
├── utils/
│   ├── metrics.py
│   └── logger.py                   # TensorBoard SCALARS
└── results/
    ├── teacher_best.pth
    ├── checkpoints/                # 完整训练周期备份，滚动保留最近 3 份
    └── tb_results/
```
