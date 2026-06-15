# ============ config.py ============
"""
SkyEye 天气分类项目 — 超参数配置中心
所有模块通过 `from config import CONFIG` 统一获取参数
"""
import os
import sys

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


# ---- 自适应硬件检测 ----

def _auto_num_workers():
    """自适应 DataLoader 线程数。

    Windows spawn 下取 6（32 线程 CPU：6×4 OMP=24 线程，留 8 给主进程+GPU 驱动），
    Linux 取 CPU 核数的一半（上限 8）。
    """
    cpu_count = os.cpu_count() or 4
    if sys.platform == "win32":
        return min(6, max(2, cpu_count // 6))
    return min(8, max(0, cpu_count // 2))


def _detect_amp():
    """自适应混合精度策略。

    sm_80+ (Ampere/Hopper/Blackwell) → bfloat16，无需 GradScaler
    sm_70-75 (Volta/Turing)        → float16 + GradScaler
    CPU / 无 CUDA                  → 关闭 AMP
    """
    if not torch.cuda.is_available():
        return {"amp_dtype": None, "use_grad_scaler": False}

    cc = torch.cuda.get_device_capability()
    sm = cc[0] * 10 + cc[1]  # e.g. (8, 9) → 89

    if sm >= 80:
        return {"amp_dtype": "bfloat16", "use_grad_scaler": False}
    else:
        return {"amp_dtype": "float16", "use_grad_scaler": True}


_AMP = _detect_amp()


CONFIG = {
    # ---- 数据 ----
    # 多数据集自动处理：
    #   "auto" — 自动扫描 datasets/ 下所有导入，发现 weather_classification/ 或 .zip，
    #            内置别名表自动映射类名差异，合并到 writable_root
    #   列表 — 手动指定，每个条目可以是:
    #           1. 字符串路径（类名需与 class_names 一致）
    #           2. dict {path, class_map}（手动映射：foggy→haze, snowy→snow）
    #   支持 .zip 文件（自动解压到临时目录）
    "data_roots": "auto",
    "writable_root": "_data/weather",  # 将只读数据集合并复制到此可写目录
    # 类名别名表：自动发现时，将不同命名的类目录映射到标准 class_names（形容词）
    "class_aliases": {
        # ---- foggy 的别名（雾 / 能见度降低类） ----
        "haze": "foggy",
        "fog": "foggy",
        "fogsmog": "foggy",       # 雾霾（fog + smog 连写）
        "smog": "foggy",          # 雾霾
        # ---- snowy 的别名（冰雪 / 冻结降水类） ----
        "snow": "snowy",
        "frost": "snowy",
        "glaze": "snowy",
        # ---- rainy 的别名 ----
        "rain": "rainy",
        # ---- thundery 的别名（雷暴 / 强对流类） ----
        "thunder": "thundery",
        "thunderstorm": "thundery",
        "lightning": "thundery",  # 闪电
        "hail": "thundery",
        # ---- sunny 的补充类别 ----
        "rainbow": "sunny",
        # ---- 暂不训练的兜底类别 ----
        "dew": "other",
        "rime": "other",
        "sandstorm": "other",
    },
    # ImageFolder 按字母排序目录，class_names 必须与此一致，否则标签索引错位
    "class_names": sorted(["cloudy", "foggy", "rainy", "snowy", "sunny", "thundery", "other"]),
    "skip_classes": ["other"],
    # active_class_names = class_names - skip_classes，模型实际输出的类别（推理/偏差必须用这个）
    "teacher_img_size": 384,
    "student_img_size": 256,
    "teacher_batch_size": 11,
    "kd_batch_size": 8,
    "teacher_crop_pct": 1.0,
    "student_crop_pct": 0.95,
    "val_split": 0.15,             # 验证集比例
    "bias_calibration_fraction": 0.5,  # holdout 内用于 bias 搜索的比例
    "bias_split_seed": 43,         # bias calibration/evaluation 二次分层种子

    # ---- 教师模型 ----
    "teacher_model": "convnext_small.fb_in22k_ft_in1k_384",
    "teacher_pretrained": True,
    "teacher_epochs": 20,           # 全流程总轮数（P1: 12 + P2: 8）
    "teacher_phase1_epochs": 12,    # 前 60%：标准采样，学习通用表征
    "teacher_phase2_epochs": 8,     # 后 40%：sunny 过采样，校准决策边界
    "teacher_lr": 3e-5,
    "teacher_head_lr": 3e-4,
    "teacher_weight_decay": 2e-2,
    "teacher_warmup_epochs": 2,     # Teacher LR warmup，占总轮数 10%

    # ---- 知识蒸馏 ----
    "student_model": "mobilenetv4_conv_medium.e500_r256_in1k",
    "dkd_temperature": 4.0,
    "dkd_alpha": 1.0,                    # Target Class KD 权重
    "dkd_beta": 8.0,                     # Non-Target Class KD 权重
    "dkd_weight": 1.0,
    "dkd_ce_weight": 1.0,
    "dkd_warmup_epochs": 4,         # DKD 权重 0.25→0.5→0.75→1.0
    "kd_feature_weight": 0.1,            # 中间层特征损失权重
    "kd_feature_reductions": [8, 16, 32],
    "kd_epochs": 20,
    "kd_lr": 3e-4,
    "kd_lr_warmup_epochs": 2,       # Student LR warmup，占总轮数 10%


    # ---- 通用 ----
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "seed": 42,
    "fp16": True,                 # 混合精度训练（仅 CUDA 生效）
    "amp_dtype": _AMP["amp_dtype"],           # auto: sm≥80→bfloat16, sm<80→float16
    "use_grad_scaler": _AMP["use_grad_scaler"],  # FP16 需要 GradScaler 防 underflow
    "use_tb": True,              # TensorBoard 日志（需 pip install tensorboard）
    "num_workers": _auto_num_workers(),  # 自适应：Win→4, Linux→min(8, cpu//2)
    "prefetch_factor": 4,          # DataLoader 预取队列深度（默认 2），加大让 GPU 不等 CPU
    "use_channels_last": True,     # NHWC 内存格式 → tensor core 吞吐 +10-20%（仅 CUDA 生效）
    # torch.compile 需 Triton（仅 Linux），Windows 上自动关闭
    "use_torch_compile": sys.platform != "win32",  # Linux → inductor 编译加速
    "training_backup_keep": 3,   # 完整训练周期备份保留数量（含优化器/EMA，文件较大）
    "teacher_resume_backup": None,  # e.g. results/checkpoints/teacher/teacher_backup_epoch_08.pth
    "distill_resume_backup": None,  # e.g. results/checkpoints/distill/distill_backup_epoch_08.pth
    "scheduler": "cosine",        # cosine / plateau
    "label_smoothing": 0.0,      # MixUp 已提供软标签正则，避免重复平滑
    "per_class_label_smoothing": {},  # 关闭：冲突标签上会进一步模糊类别边界
    "use_focal_loss": False,      # 六类均衡且存在标签冲突，避免放大难例/噪声
    "focal_gamma": 1.0,           # 仅在重新启用 FocalLoss 时生效
    "mixup_alpha": 0.1,            # 消融实验最优；降低不自然天气混合，0.0=关闭
    "ema_decay": 0.99993,          # 半衰期约 1.8-2.1 epoch

    # ---- Logit Adjustment（方案 A）----
    # bias > 0 → 更难被判为该类；bias < 0 → 更容易被判为该类
    # 教师 bias 由 scripts/search_bias.py 在 calibration 子集搜索、evaluation 独立验证。
    # 当前教师 bias 在独立 evaluation 上无收益，保持关闭。
    # 学生默认同样关闭；蒸馏完成后须独立搜索，且仅在 evaluation 有收益时启用。
    "teacher_logit_bias": {},
    "student_logit_bias": {},

    # ---- Cost-Sensitive Loss（方案 B）----
    # 对 cloudy 收容的混淆方向施加额外惩罚（sunny/rainy/foggy → cloudy）
    "confusion_penalty_weight": 0.0,  # 消融无稳定收益；避免与 sunny 过采样重复校正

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
    "distilled_ckpt": "results/student_distilled_best.pth",
    "onnx_path": "results/weather_model.onnx",
    "onnx_int8_path": "results/weather_model_int8.onnx",
    "onnx_manifest_path": "results/weather_model.manifest.json",
}

CONFIG["active_class_names"] = [
    name for name in CONFIG["class_names"]
    if name not in CONFIG["skip_classes"]
]
CONFIG["num_classes"] = len(CONFIG["active_class_names"])
