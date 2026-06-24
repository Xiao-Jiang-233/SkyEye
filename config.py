# ============ config.py ============
"""
SkyEye 天气分类项目 — 超参数配置中心
所有模块通过 `from config import CONFIG` 统一获取参数
"""
import os

# 使用国内 HF 镜像下载 timm 预训练权重（hf-mirror.com）
# 必须在导入 timm / huggingface_hub 之前设置
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# 限制每个 worker 的 OpenMP/MKL 线程数，按 CPU 核心数自适应
# total = num_workers × OMP_NUM_THREADS，留一半给系统和 GPU 驱动
_omp_threads = str(min(4, max(2, (os.cpu_count() or 4) // 8)))
os.environ.setdefault("OMP_NUM_THREADS", _omp_threads)
os.environ.setdefault("MKL_NUM_THREADS", _omp_threads)

import torch

# GPU 性能优化
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    # TF32 tensor core: Blackwell (RTX 5070) 原生支持，训练免费加速 +15-30%
    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


# ---- 硬件设定（手动） ----
# RTX 5070 (Blackwell, sm_120) → bfloat16，无需 GradScaler
# Windows 11, 32 线程 CPU → num_workers=6（6×4 OMP=24，留 8 给主进程+GPU 驱动）


CONFIG = {
    # ---- 数据 ----
    # === 训练数据源 ===
    # "auto" — 自动扫描 datasets/<hash>/weather_classification/ 目录
    #           datasets/ 根级的 .zip 文件不会被扫到（它们属于测试集）
    "train_data_root": "auto",
    "train_writable_root": "_data/weather/train",  # 训练集缓存目录（仅 weather_classification/）
    # 类名别名表：源目录名 → 标准 class_names（训测共用）
    "class_aliases": {
        "cloud": "cloudy", "rain": "rainy", "snow": "snowy", "sun": "sunny",
        "Cloudy": "cloudy", "Rainy": "rainy", "Snowy": "snowy", "Sunny": "sunny",
        "Rain": "rainy", "Shine": "sunny", "shine": "sunny",
    },
    # === 测试数据源（Kaggle 外部数据集） ===
    "test_data_roots": [
        "datasets/rome-weather-classification.zip",
        "datasets/multiclass-weather-dataset_pratik2901.zip",
        "datasets/multiclass-weather-dataset_vijaygiitk.zip",
        "datasets/weather-dataset.zip",
    ],
    "test_writable_root": "_data/weather/test",  # 测试集缓存目录
    # ImageFolder 按字母排序目录，class_names 必须与此一致，否则标签索引错位
    "class_names": sorted(["cloudy", "rainy", "snowy", "sunny", "other"]),
    "skip_classes": ["other"],
    # active_class_names = class_names - skip_classes，模型实际输出的类别（推理/偏差必须用这个）
    "teacher_img_size": 384,
    "student_img_size": 384,
    "teacher_batch_size": 6,
    "kd_batch_size": 8,
    "teacher_crop_pct": 1.0,
    "student_crop_pct": 1.0,
    # val_split 已废弃 — 训练/测试使用独立数据源，不再随机切分验证集

    # ---- 教师模型 ----
    "teacher_model": "convnextv2_base.fcmae_ft_in22k_in1k_384",
    "teacher_pretrained": True,
    "teacher_epochs": 20,           # 20 epoch warmup+cosine
    "teacher_lr": 3e-5,             # 骨干顶层峰值 LR
    "teacher_head_lr": 1.5e-4,      # 分类头峰值 LR（小初始化配合，备选 3e-4）
    "teacher_weight_decay": 0.05,   # 对齐官方 ConvNeXt V2 finetune
    "teacher_warmup_epochs": 2,     # 0.1× → 1.0× 线性 warmup（10% 比例）
    "teacher_min_lr": 1e-6,         # Cosine 退火下限
    "teacher_layer_decay": 0.6,     # group-wise 逐层 LR 衰减（输入 → 输出递增）
    "teacher_drop_path_rate": 0.1,  # Stochastic Depth（官方 Base 默认）

    # ---- 知识蒸馏 ----
    "student_model": "convnextv2_tiny.fcmae_ft_in22k_in1k_384",
    "dkd_temperature": 4.0,
    "dkd_alpha": 1.0,                    # Target Class KD 权重
    "dkd_beta": 4.0,                     # Non-Target Class KD 权重（消融最优: Beta=4 → Macro F1=0.8644）
    "dkd_weight": 1.0,
    "dkd_ce_weight": 1.0,
    "dkd_warmup_epochs": 4,         # DKD 权重 0.25→0.5→0.75→1.0
    "kd_feature_weight": 0.05,           # 中间层特征损失权重（消融最优: 0.05, T=4, Beta=4）
    "feature_schedule": "warmup_decay",       # feature 权重调度: "constant" | "warmup" | "decay" | "warmup_decay"
    "kd_feature_reductions": [8, 16, 32],
    "kd_epochs": 20,
    "kd_lr": 3e-4,
    "kd_weight_decay": 1e-4,        # 蒸馏 AdamW 正则化
    "kd_lr_warmup_epochs": 2,       # Student LR warmup，占总轮数 10%
    "grad_clip_max_norm": 5.0,       # 梯度裁剪阈值（官方建议 5.0；若从不触发可关闭）


    # ---- 通用 ----
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "seed": 42,
    "fp16": True,                 # 混合精度训练（仅 CUDA 生效）
    "amp_dtype": "bfloat16",             # RTX 5070 Blackwell → bfloat16
    "use_grad_scaler": False,            # bfloat16 无需 GradScaler
    "use_tb": True,              # TensorBoard 日志（需 pip install tensorboard）
    "log_interval": 50,          # 训练进度条刷新间隔（batch 数）
    "progress_max_interval": float("inf"),  # 禁止 tqdm 按默认 10 秒强制刷新
    "num_workers": 0,                # 单进程加载，消除 Windows IPC 共享内存压力（ERROR_COMMITMENT_LIMIT）
    "use_channels_last": True,     # NHWC 内存格式 → tensor core 吞吐 +10-20%（仅 CUDA 生效）
    "training_backup_interval": 5,  # 每隔 N 轮保存完整备份（续训用）
    "training_backup_keep": 3,      # 完整备份滚动保留份数
    "teacher_resume_backup": None,  # e.g. results/checkpoints/teacher/teacher_backup_epoch_08.pth
    "distill_resume_backup": None,  # e.g. results/checkpoints/distill/distill_backup_epoch_08.pth
    "label_smoothing": 0.0,      # MixUp 已提供软标签正则，避免重复平滑
    "mixup_alpha": 0.1,            # 消融实验最优；降低不自然天气混合，0.0=关闭
    "ema_decay": 0.9999,           # 官方推荐；batch 16×2125 step/epoch → 半衰期 ≈3.3 epoch

    # ---- 推理 ----
    "inference_device": "cpu",           # 比赛评测用 CPU 推理
    "use_int8_quantization": False,      # 动态 INT8 对卷积模型实测严重减速
    "inference_batch_size": 4,
    "ort_intra_op_num_threads": 4,
    "ort_inter_op_num_threads": 1,

    # ---- 路径 ----
    "teacher_ckpt_dir": "results/checkpoints/teacher",
    "teacher_ckpt": "results/teacher_best.pth",
    "distill_ckpt_dir": "results/checkpoints/distill",
    "distilled_ckpt": "results/student_best.pth",
    "onnx_path": "results/weather_model.onnx",
    "onnx_int8_path": "results/weather_model_int8.onnx",
    "onnx_manifest_path": "results/weather_model.manifest.json",
}

CONFIG["active_class_names"] = [
    name for name in CONFIG["class_names"]
    if name not in CONFIG["skip_classes"]
]
CONFIG["num_classes"] = len(CONFIG["active_class_names"])
