# ============ training/train_teacher.py ============
"""
教师模型训练脚本

优化策略：
  ① CrossEntropy + MixUp α=0.1，避免重复软标签正则
  ② Phase 2 sunny 过采样 2×（data/dataset.py）
  ③ EMA decay=0.99993；每轮仅验证 EMA 并据此选择 checkpoint
  ④ BF16 autocast + 梯度裁剪（无需 GradScaler，RTX 5070 原生支持）

输出：results/teacher_best.pth
"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.amp import autocast
import numpy as np
from tqdm import tqdm

from config import CONFIG
from models.weather_efficientnet import WeatherEfficientNet
from data.dataset import create_dataloaders, compute_class_weights
from utils.checkpoint import (
    TRAINING_BACKUP_VERSION,
    atomic_torch_save,
    capture_dataloader_state,
    capture_random_state,
    load_training_backup,
    prune_training_backups,
    restore_dataloader_state,
    restore_random_state,
    seed_everything,
    unwrap_model,
)
from utils.logger import TrainLogger
from utils.logit_bias import build_logit_bias
from utils.metrics import (
    confusion_rate as _confusion_rate,
    metrics_from_confusion as _metrics_from_confusion,
)


# ============================================================
# MixUp 数据增强 (Zhang et al., ICLR 2018)
# ============================================================
def mixup_data(x, y, alpha=0.1):
    """
    MixUp: x̃ = λ·xᵢ + (1-λ)·xⱼ, ỹ = λ·yᵢ + (1-λ)·yⱼ

    λ ~ Beta(α, α)，α 控制混合强度：
      - α → 0: 趋近原始样本（弱正则化）
      - α = 0.2: ImageNet 标准值
      - α = 1.0: Uniform(0,1)，最强正则化

    Args:
        x: Tensor (B, C, H, W) — 输入图像批次
        y: Tensor (B,) — 标签（类索引）
        alpha: float — Beta 分布参数，0.0 关闭 MixUp

    Returns:
        mixed_x: Tensor — 混合后的图像
        y_a, y_b: Tensor — 两个原始标签
        lam: float — λ 权重
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


class FocalLoss(nn.Module):
    """
    Focal Loss for 类别不平衡 + label smoothing

    FL = -(1 - pt)^γ × CE_smoothed

    支持 per-class label smoothing（方案 D）：dict 格式按类名分配不同平滑值。

    Args:
        alpha: Tensor — 各类别权重
        gamma: float — 聚焦参数（默认 1.0）
        label_smoothing: float | dict — 标签平滑 ε。float 全局统一；dict 按类名映射
        reduction: str — 'mean' / 'sum'
        class_names: list — 类名列表（per-class smoothing 时需要）
    """

    def __init__(
        self,
        alpha=None,
        gamma=1.0,
        label_smoothing: float | dict = 0.0,
        reduction='mean',
        class_names=None,
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.class_names = class_names or []

        if isinstance(label_smoothing, dict):
            self.per_class_ls = torch.zeros(len(class_names) if class_names else 6)
            for cls_name, eps in label_smoothing.items():
                if cls_name in self.class_names:
                    self.per_class_ls[self.class_names.index(cls_name)] = eps
            self.label_smoothing = 0.0
        else:
            self.per_class_ls = None
            self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        if self.per_class_ls is not None and self.class_names:
            smoothing_vals = self.per_class_ls.to(inputs.device)[targets]
            n_classes = inputs.size(1)
            log_probs = torch.log_softmax(inputs, dim=1)
            ce_onehot = -log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
            ce_uniform = -log_probs.mean(dim=1)
            ce_loss = (1 - smoothing_vals) * ce_onehot + smoothing_vals * ce_uniform
        else:
            ce_loss = nn.functional.cross_entropy(
                inputs, targets, reduction='none', label_smoothing=self.label_smoothing,
            )

        probs = torch.softmax(inputs, dim=1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-7)
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            focal_loss = self.alpha[targets] * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        return focal_loss.sum()


# ============================================================
# ConfusionPenaltyLoss（方案 B）— 对特定混淆方向施加额外惩罚
# ============================================================
class ConfusionPenaltyLoss(nn.Module):
    """
    包装现有 loss，叠加混淆矩阵惩罚项

    L = base_loss + λ × Σ p(y'≠y) × M[y][y']

    Args:
        base_criterion: nn.Module — 基础损失函数
        penalty_matrix: Tensor (C, C) — 混淆惩罚权重矩阵
        penalty_weight: float — 惩罚项强度 λ
        class_names: list
    """

    def __init__(self, base_criterion, penalty_matrix, penalty_weight=0.3, class_names=None):
        super().__init__()
        self.base_criterion = base_criterion
        self.penalty_weight = penalty_weight
        self.class_names = class_names or []
        self.register_buffer('penalty_matrix', penalty_matrix)

    def forward(self, inputs, targets):
        base_loss = self.base_criterion(inputs, targets)

        if self.penalty_weight > 0 and self.penalty_matrix is not None:
            probs = torch.softmax(inputs, dim=1)
            penalty = (probs * self.penalty_matrix[targets]).sum(dim=1)
            return base_loss + self.penalty_weight * penalty.mean()
        return base_loss


def _create_classification_criterion(
    cfg,
    class_counts,
    class_names,
    device,
    include_confusion_penalty=False,
):
    """按配置创建教师分类损失，避免各阶段策略漂移。"""
    smoothing = (
        cfg.get("per_class_label_smoothing", {})
        or cfg.get("label_smoothing", 0.0)
    )

    if cfg.get("use_focal_loss", False):
        base_criterion = FocalLoss(
            alpha=compute_class_weights(class_counts),
            gamma=cfg.get("focal_gamma", 1.0),
            label_smoothing=smoothing,
            class_names=class_names,
        ).to(device)
        loss_name = f"FocalLoss(gamma={cfg.get('focal_gamma', 1.0)})"
    elif isinstance(smoothing, dict) and any(
        float(value) > 0 for value in smoothing.values()
    ):
        # gamma=0 时 FocalLoss 退化为支持 per-class smoothing 的交叉熵。
        base_criterion = FocalLoss(
            alpha=None,
            gamma=0.0,
            label_smoothing=smoothing,
            class_names=class_names,
        ).to(device)
        loss_name = "PerClassSmoothedCrossEntropy"
    else:
        global_smoothing = 0.0 if isinstance(smoothing, dict) else float(smoothing)
        base_criterion = nn.CrossEntropyLoss(
            label_smoothing=global_smoothing,
        ).to(device)
        loss_name = f"CrossEntropy(label_smoothing={global_smoothing})"

    penalty_weight = (
        float(cfg.get("confusion_penalty_weight", 0.0))
        if include_confusion_penalty
        else 0.0
    )
    if penalty_weight <= 0:
        print(f"Classification loss: {loss_name}")
        return base_criterion

    num_classes = len(class_names)
    penalty_matrix = torch.zeros(num_classes, num_classes)
    cloudy_idx = class_names.index("cloudy") if "cloudy" in class_names else None
    penalties = []
    if cloudy_idx is not None:
        for source_name in ("sunny", "rainy", "foggy"):
            if source_name in class_names:
                source_idx = class_names.index(source_name)
                penalty_matrix[source_idx, cloudy_idx] = 1.0
                penalties.append(f"{source_name}->{class_names[cloudy_idx]}")

    print(
        f"Classification loss: {loss_name} + ConfusionPenalty("
        f"{', '.join(penalties)}, lambda={penalty_weight})"
    )
    return ConfusionPenaltyLoss(
        base_criterion,
        penalty_matrix,
        penalty_weight=penalty_weight,
        class_names=class_names,
    ).to(device)


# ============================================================
# EMA (Exponential Moving Average)
# ============================================================
class EMA:
    """
    模型权重指数滑动平均

    shadow = decay × shadow + (1 - decay) × current

    Args:
        model: nn.Module
        decay: float — 衰减率（当前默认 0.99993，半衰期约 1.8-2.1 epoch）

    Usage:
        ema = EMA(model, decay=0.99993)
        # 每步训练后
        ema.update(model)
        # 验证前
        ema.apply_shadow(model)
        # 验证后
        ema.restore(model)
    """

    def __init__(self, model, decay=0.99993):
        self.decay = decay
        self.shadow = {}
        self._backup = {}
        model = unwrap_model(model)
        for name, value in model.state_dict().items():
            self.shadow[name] = value.detach().clone()

    @torch.no_grad()
    def update(self, model):
        model = unwrap_model(model)
        current_state = model.state_dict()
        for name, value in current_state.items():
            if torch.is_floating_point(value):
                self.shadow[name].mul_(self.decay).add_(
                    value,
                    alpha=1 - self.decay,
                )
            else:
                self.shadow[name].copy_(value)

    def apply_shadow(self, model):
        """保存当前训练权重，替换为 EMA 平滑权重（用于验证）"""
        model = unwrap_model(model)
        current_state = model.state_dict()
        for name, value in current_state.items():
            self._backup[name] = value.detach().clone()
            value.copy_(self.shadow[name])

    def restore(self, model):
        """恢复训练权重"""
        model = unwrap_model(model)
        current_state = model.state_dict()
        for name, value in current_state.items():
            value.copy_(self._backup[name])
        self._backup.clear()

    def state_dict(self):
        return {
            "decay": self.decay,
            "shadow": self.shadow,
        }

    def load_state_dict(self, state):
        self.decay = state["decay"]
        if set(state["shadow"]) != set(self.shadow):
            raise RuntimeError("EMA 参数名称与当前模型不匹配")
        self.shadow = {
            name: tensor.to(self.shadow[name].device)
            for name, tensor in state["shadow"].items()
        }
        self._backup.clear()


# ============================================================
# Evaluate
# ============================================================
def _update_mixup_confusion(
        confusion,
        preds,
        labels_a,
        labels_b,
        lam,
):
    """按 MixUp 权重累计真实标签到预测标签的混淆矩阵。"""
    num_classes = confusion.shape[0]
    preds = preds.detach().to("cpu", dtype=torch.int64)
    labels_a = labels_a.detach().to("cpu", dtype=torch.int64)
    labels_b = labels_b.detach().to("cpu", dtype=torch.int64)

    indices_a = labels_a * num_classes + preds
    indices_b = labels_b * num_classes + preds
    counts_a = torch.bincount(
        indices_a,
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes)
    counts_b = torch.bincount(
        indices_b,
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes)
    confusion += lam * counts_a.numpy()
    confusion += (1 - lam) * counts_b.numpy()


@torch.no_grad()
def evaluate(model, loader, device, class_names, criterion=None, cfg=None):
    """
    对传入模型一次前向同时计算 raw 与 biased 验证指标。

    教师训练循环传入 EMA 权重；raw 指标用于选优，
    biased 指标仅用于观察当前部署判定门槛效果。
    """
    model.eval()
    num_classes = len(class_names)
    raw_confusion = np.zeros((num_classes, num_classes), dtype=np.float64)
    biased_confusion = np.zeros_like(raw_confusion)
    eval_cfg = cfg or CONFIG
    logit_bias = build_logit_bias(
        class_names,
        eval_cfg,
        "teacher",
        device=device,
    )
    total_loss = 0.0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device)
        # channels_last (NHWC): 与训练时保持一致的 tensor core 路径
        if eval_cfg.get("use_channels_last") and device.type == "cuda":
            images = images.to(memory_format=torch.channels_last)
        labels_device = labels.to(device)
        logits = model(images)
        batch_size = labels_device.size(0)

        if criterion is not None:
            total_loss += criterion(logits, labels_device).item() * batch_size
        total_samples += batch_size

        raw_preds = logits.argmax(dim=1).cpu().numpy()
        biased_preds = (
            logits - logit_bias.unsqueeze(0)
        ).argmax(dim=1).cpu().numpy()
        labels_numpy = labels.numpy()
        np.add.at(raw_confusion, (labels_numpy, raw_preds), 1)
        np.add.at(biased_confusion, (labels_numpy, biased_preds), 1)

    raw_metrics = _metrics_from_confusion(raw_confusion, class_names)
    biased_metrics = _metrics_from_confusion(biased_confusion, class_names)
    raw_metrics["objective_loss"] = (
        total_loss / total_samples
        if criterion is not None and total_samples > 0
        else None
    )
    return {
        "raw": raw_metrics,
        "biased": biased_metrics,
    }


# ============================================================
# Phase helpers
# ============================================================
def _get_phase_paths(cfg):
    """返回 (ckpt_dir, phase1_best, phase2_best)"""
    ckpt_dir = cfg["teacher_ckpt_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    p1 = os.path.join(ckpt_dir, "fast_mu_best.pth")
    p2 = os.path.join(ckpt_dir, "fast_os_mu_best.pth")
    return ckpt_dir, p1, p2


def _teacher_resume_config(cfg):
    """影响教师优化轨迹、恢复时必须一致的配置。"""
    keys = (
        "teacher_lr",
        "teacher_head_lr",
        "teacher_weight_decay",
        "teacher_img_size",
        "teacher_batch_size",
        "teacher_crop_pct",
        "teacher_warmup_epochs",
        "mixup_alpha",
        "use_focal_loss",
        "focal_gamma",
        "label_smoothing",
        "per_class_label_smoothing",
        "confusion_penalty_weight",
        "ema_decay",
        "fp16",
        "amp_dtype",
        "use_grad_scaler",
    )
    return {key: cfg.get(key) for key in keys}


def _unwrap(model):
    """DataParallel 解包：返回底层模型（非 DP 时返回自身）"""
    return unwrap_model(model)


def _create_teacher_optimizer(cfg, teacher, lr_scale=1.0):
    """为预训练 backbone 与新分类头创建分层 AdamW 参数组。"""
    base_model = _unwrap(teacher)
    if hasattr(base_model, "_orig_mod"):
        base_model = base_model._orig_mod

    classifier_param_ids = {
        id(parameter)
        for parameter in base_model.classifier.parameters()
    }
    grouped_params = {
        "backbone_decay": [],
        "backbone_no_decay": [],
        "head_decay": [],
        "head_no_decay": [],
    }

    for name, parameter in teacher.named_parameters():
        if not parameter.requires_grad:
            continue
        scope = "head" if id(parameter) in classifier_param_ids else "backbone"
        decay = "no_decay" if parameter.ndim <= 1 or name.endswith(".bias") else "decay"
        grouped_params[f"{scope}_{decay}"].append(parameter)

    backbone_lr = cfg["teacher_lr"] * lr_scale
    head_lr = cfg.get("teacher_head_lr", cfg["teacher_lr"] * 10.0) * lr_scale
    weight_decay = cfg["teacher_weight_decay"]
    param_groups = []
    for group_name, parameters in grouped_params.items():
        if not parameters:
            continue
        is_head = group_name.startswith("head_")
        param_groups.append({
            "params": parameters,
            "lr": head_lr if is_head else backbone_lr,
            "weight_decay": 0.0 if group_name.endswith("no_decay") else weight_decay,
            "group_name": group_name,
        })

    return optim.AdamW(param_groups)


def _optimizer_scope_lrs(optimizer):
    """返回日志使用的 backbone/head 当前学习率。"""
    scope_lrs = {}
    for group in optimizer.param_groups:
        scope = "head" if group["group_name"].startswith("head_") else "backbone"
        scope_lrs.setdefault(scope, group["lr"])
    return scope_lrs


def _save_training_backup(
        model,
        ema,
        optimizer,
        scheduler,
        scaler,
        ckpt_dir,
        epoch,
        phase,
        best_f1,
        best_model_state,
        class_names,
        cfg,
        train_loader,
        val_loader,
        log_run_id,
):
    """保存可继续训练的完整周期备份。"""
    completed_epoch = epoch + 1
    path = os.path.join(
        ckpt_dir,
        f"teacher_backup_epoch_{completed_epoch:02d}.pth",
    )
    payload = {
        "backup_version": TRAINING_BACKUP_VERSION,
        "kind": "teacher_training",
        "completed_epoch": completed_epoch,
        "next_epoch_index": completed_epoch,
        "phase": phase,
        "best_f1": best_f1,
        "best_metric": "val_ema_raw_macro_f1",
        "best_model_state": best_model_state,
        "class_names": list(class_names),
        "model_name": cfg["teacher_model"],
        "num_classes": cfg["num_classes"],
        "phase1_epochs": cfg["teacher_phase1_epochs"],
        "phase2_epochs": cfg["teacher_phase2_epochs"],
        "total_epochs": (
            cfg["teacher_phase1_epochs"]
            + cfg["teacher_phase2_epochs"]
        ),
        "training_config": _teacher_resume_config(cfg),
        "model_state": unwrap_model(model).state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "ema_state": ema.state_dict(),
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "random_state": capture_random_state(),
        "dataloader_state": capture_dataloader_state(
            train_loader,
            val_loader,
        ),
        "log_run_id": log_run_id,
    }
    atomic_torch_save(payload, path)
    prune_training_backups(
        ckpt_dir,
        "teacher_backup_epoch_",
        cfg.get("training_backup_keep", 3),
    )
    print(f"  训练周期备份: {path}")


def _capture_ema_model_state(model, ema):
    """返回可独立保存/恢复的 CPU EMA 完整 state_dict。"""
    ema.apply_shadow(model)
    try:
        return {
            name: value.detach().cpu().clone()
            for name, value in unwrap_model(model).state_dict().items()
        }
    finally:
        ema.restore(model)


def _save_best_state(state, paths, best_f1):
    """原子保存已捕获的最佳 EMA 权重。"""
    for path in paths:
        atomic_torch_save(state, path)
    print(
        f"  ✓ Best EMA Raw F1={best_f1:.4f} -> "
        + ", ".join(os.path.basename(path) for path in paths)
    )


def _create_model(cfg, device, checkpoint_path=None, pretrained=None):
    """创建模型：从 checkpoint 加载 或 pretrained 初始化"""
    if pretrained is None:
        pretrained = checkpoint_path is None and cfg["teacher_pretrained"]
    teacher = WeatherEfficientNet(
        model_name=cfg["teacher_model"],
        num_classes=cfg["num_classes"],
        pretrained=pretrained,
    ).to(device)

    # channels_last (NHWC) 内存格式：tensor core 友好，+10-20% 吞吐
    if cfg.get("use_channels_last") and device.type == "cuda":
        teacher = teacher.to(memory_format=torch.channels_last)

    if checkpoint_path and os.path.exists(checkpoint_path):
        teacher.load_state_dict(torch.load(checkpoint_path, weights_only=True, map_location=device))
        print(f"Loaded: {checkpoint_path}")

    if device.type == "cuda" and torch.cuda.device_count() > 1:
        print(f"启用 DataParallel: {torch.cuda.device_count()} 张 GPU")
        teacher = nn.DataParallel(teacher)

    # torch.compile 图优化：减少 kernel launch 开销，提升 GPU 占用
    if cfg.get("use_torch_compile") and device.type == "cuda":
        print("Compiling model with torch.compile (mode='reduce-overhead')...")
        teacher = torch.compile(teacher, mode="reduce-overhead")

    return teacher


def _create_phase2_components(cfg, device, teacher):
    """创建 Phase 2 的数据、损失、优化器、调度器与 EMA。"""
    _, val_loader, class_counts, class_names = create_dataloaders(
        img_size=cfg["teacher_img_size"],
        batch_size=cfg["teacher_batch_size"],
        cloudy_oversample=False,
        val_crop_pct=cfg["teacher_crop_pct"],
    )
    train_loader, _, _, _ = create_dataloaders(
        img_size=cfg["teacher_img_size"],
        batch_size=cfg["teacher_batch_size"],
        cloudy_oversample=False,
        sunny_oversample=True,
        val_crop_pct=cfg["teacher_crop_pct"],
    )

    criterion = _create_classification_criterion(
        cfg,
        class_counts,
        class_names,
        device,
        include_confusion_penalty=True,
    )

    optimizer = _create_teacher_optimizer(cfg, teacher, lr_scale=0.5)
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=cfg["teacher_phase2_epochs"],
    )
    ema = EMA(teacher, decay=cfg.get("ema_decay", 0.99993))
    return (
        train_loader,
        val_loader,
        class_counts,
        class_names,
        criterion,
        optimizer,
        scheduler,
        ema,
    )


def _restore_teacher_training(
        backup,
        teacher,
        optimizer,
        scheduler,
        ema,
        scaler,
        class_names,
):
    """将教师训练组件恢复到周期备份状态。"""
    if backup["class_names"] != list(class_names):
        raise RuntimeError(
            "训练周期备份类别顺序与当前数据不一致: "
            f"backup={backup['class_names']}, current={list(class_names)}"
        )

    unwrap_model(teacher).load_state_dict(backup["model_state"])
    optimizer.load_state_dict(backup["optimizer_state"])
    scheduler.load_state_dict(backup["scheduler_state"])
    ema.load_state_dict(backup["ema_state"])

    scaler_state = backup.get("scaler_state")
    if scaler_state is not None:
        if scaler is None:
            raise RuntimeError("备份包含 GradScaler 状态，但当前训练未启用 GradScaler")
        scaler.load_state_dict(scaler_state)
    restore_random_state(backup.get("random_state"))


# ============================================================
# 教师训练主函数
# ============================================================
def train_teacher(resume_path=None):
    """
    训练教师模型全流程：

    Phase 1 (0-11):  标准采样 + CrossEntropy + MixUp + warmup
    Phase 2 (12-19): sunny 过采样 + CrossEntropy + MixUp + 低 LR
    """
    cfg = CONFIG
    device = torch.device(cfg["device"])
    ckpt_dir, phase1_best, phase2_best = _get_phase_paths(cfg)
    p1_epochs = cfg["teacher_phase1_epochs"]
    p2_epochs = cfg["teacher_phase2_epochs"]
    total = p1_epochs + p2_epochs
    if cfg["teacher_epochs"] != total:
        raise ValueError(
            "teacher_epochs 必须等于 teacher_phase1_epochs + "
            "teacher_phase2_epochs"
        )
    mixup_alpha = cfg.get("mixup_alpha", 0.1)
    best_f1 = 0.0
    best_model_state = None
    start_epoch = 0
    current_phase = "P1"
    resume_path = resume_path or cfg.get("teacher_resume_backup")
    backup = load_training_backup(
        resume_path,
        device,
        "teacher_training",
    ) if resume_path else None
    if backup is None:
        seed_everything(cfg["seed"])
    if backup is not None:
        if backup.get("model_name") != cfg["teacher_model"]:
            raise RuntimeError(
                "训练周期备份模型架构不匹配: "
                f"backup={backup.get('model_name')}, "
                f"current={cfg['teacher_model']}"
            )
        if backup.get("num_classes") != cfg["num_classes"]:
            raise RuntimeError("训练周期备份类别数与当前配置不一致")
        if backup.get("best_metric") != "val_ema_raw_macro_f1":
            raise RuntimeError("训练周期备份的最佳指标口径与当前代码不一致")
        if (
            backup.get("phase1_epochs") != p1_epochs
            or backup.get("phase2_epochs") != p2_epochs
            or backup.get("total_epochs") != total
        ):
            raise RuntimeError(
                "训练周期备份的 P1/P2 轮数与当前配置不一致"
            )
        if backup.get("training_config") != _teacher_resume_config(cfg):
            raise RuntimeError("训练周期备份的教师超参数与当前配置不一致")

    # ---- AMP 配置 ----
    use_amp = cfg["fp16"] and device.type == "cuda"
    amp_dtype_name = cfg.get("amp_dtype") or "float16"
    amp_dtype = getattr(torch, amp_dtype_name) if use_amp else None
    use_grad_scaler = cfg.get("use_grad_scaler", False) and use_amp
    scaler = torch.amp.GradScaler('cuda') if use_grad_scaler else None

    # ---- Phase 1: 数据 + 模型 + 损失 + 优化器 ----
    train_loader, val_loader, class_counts, class_names = create_dataloaders(
        img_size=cfg["teacher_img_size"],
        batch_size=cfg["teacher_batch_size"],
        cloudy_oversample=False,
        val_crop_pct=cfg["teacher_crop_pct"],
    )
    teacher = _create_model(
        cfg,
        device,
        pretrained=(backup is None and cfg["teacher_pretrained"]),
    )

    criterion = _create_classification_criterion(
        cfg,
        class_counts,
        class_names,
        device,
        include_confusion_penalty=False,
    )

    optimizer = _create_teacher_optimizer(cfg, teacher)
    warmup_ep = cfg.get("teacher_warmup_epochs", 2)
    if not 0 <= warmup_ep < p1_epochs:
        raise ValueError("teacher_warmup_epochs 必须在 [0, P1 epochs) 内")
    if warmup_ep > 0:
        warmup = LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup_ep,
        )
        cosine = CosineAnnealingLR(
            optimizer,
            T_max=p1_epochs - warmup_ep,
        )
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_ep],
        )
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=p1_epochs)

    ema = EMA(teacher, decay=cfg.get("ema_decay", 0.99993))

    if backup is not None:
        current_phase = backup["phase"]
        start_epoch = int(backup["next_epoch_index"])
        best_f1 = float(backup["best_f1"])
        best_model_state = backup["best_model_state"]
        if current_phase == "P1" and start_epoch > p1_epochs:
            raise RuntimeError("P1 训练周期备份的 next_epoch 超出 P1 范围")
        if current_phase == "P2" and start_epoch < p1_epochs:
            raise RuntimeError("P2 训练周期备份的 next_epoch 早于 P2 起点")
        if current_phase == "P2":
            unwrap_model(teacher).load_state_dict(backup["model_state"])
            (
                train_loader,
                val_loader,
                class_counts,
                class_names,
                criterion,
                optimizer,
                scheduler,
                ema,
            ) = _create_phase2_components(cfg, device, teacher)
        elif current_phase != "P1":
            raise RuntimeError(f"未知教师训练阶段: {current_phase}")

        _restore_teacher_training(
            backup,
            teacher,
            optimizer,
            scheduler,
            ema,
            scaler,
            class_names,
        )
        restore_dataloader_state(
            backup.get("dataloader_state"),
            train_loader,
            val_loader,
        )
        print(
            f"已恢复教师训练周期备份: {resume_path} "
            f"(phase={current_phase}, next_epoch={start_epoch + 1}, "
            f"best_ema_f1={best_f1:.4f})"
        )

    logger = TrainLogger(
        log_dir="results/tb_results/teacher",
        use_tb=cfg["use_tb"],
        run_id=backup.get("log_run_id") if backup else None,
        purge_step=start_epoch if backup else None,
    )

    amp_name = (cfg.get("amp_dtype") or "off").upper()
    scaler_note = " + GradScaler" if use_grad_scaler else ""
    print(f"Using device: {device}")
    print(f"\n{'='*60}")
    print(f"  Teacher Training: P1({p1_epochs} ep) → P2({p2_epochs} ep), {total} total")
    print(f"{'='*60}")
    print(f"Classes: {class_names}")
    print(f"Class distribution: {dict(zip(class_names, class_counts.astype(int)))}")
    print(f"Train: {len(train_loader.dataset)}, Val: {len(val_loader.dataset)}")
    print(
        f"P1 LR: backbone={cfg['teacher_lr']}, head={cfg['teacher_head_lr']}; "
        f"P2 LR: backbone={cfg['teacher_lr'] * 0.5}, "
        f"head={cfg['teacher_head_lr'] * 0.5}; "
        f"MixUp α: {mixup_alpha}, AMP: {amp_name}{scaler_note}, "
        f"Warmup: {warmup_ep} ep\n"
    )

    # ---- 训练循环 ----
    for epoch in range(start_epoch, total):
        # Phase 切换：训练后 40% 进入 Phase 2。
        if epoch == p1_epochs and current_phase == "P1":
            print(f"\nPhase 1 done. Best EMA Raw F1: {best_f1:.4f}")
            print(f"\n{'='*60}")
            print(f"  Phase 2: Sunny Oversampling + Configured Classification Loss")
            print(f"{'='*60}")

            if best_model_state is None:
                raise RuntimeError("P1 结束时没有可用的最佳模型权重")
            _unwrap(teacher).load_state_dict(best_model_state)

            (
                train_loader,
                val_loader,
                class_counts,
                class_names,
                criterion,
                optimizer,
                scheduler,
                ema,
            ) = _create_phase2_components(cfg, device, teacher)
            current_phase = "P2"

            print(f"Train: {len(train_loader.dataset)}, Val: {len(val_loader.dataset)}")
            print(
                f"LR: backbone={cfg['teacher_lr'] * 0.5}, "
                f"head={cfg['teacher_head_lr'] * 0.5}\n"
            )

        is_p2 = current_phase == "P2"
        mode_tag = "P2" if is_p2 else "P1"
        epoch_label = epoch

        teacher.train()
        train_loss = 0.0
        train_confusion = np.zeros(
            (len(class_names), len(class_names)),
            dtype=np.float64,
        )
        grad_norm_sum = 0.0
        grad_norm_max = 0.0
        grad_norm_steps = 0
        epoch_lrs = _optimizer_scope_lrs(optimizer)
        backbone_lr = epoch_lrs["backbone"]
        head_lr = epoch_lrs["head"]

        pbar = tqdm(train_loader, desc=f"{mode_tag} Epoch {epoch_label}/{total-1}")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            # channels_last (NHWC): 减少 tensor core 访存，+10-20% 吞吐
            if cfg.get("use_channels_last") and device.type == "cuda":
                images = images.to(memory_format=torch.channels_last)
            mixed_images, labels_a, labels_b, lam = mixup_data(images, labels, mixup_alpha)

            optimizer.zero_grad()
            with autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                logits = teacher(mixed_images)
                loss = lam * criterion(logits, labels_a) + (1 - lam) * criterion(logits, labels_b)
            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    teacher.parameters(),
                    max_norm=1.0,
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    teacher.parameters(),
                    max_norm=1.0,
                )
                optimizer.step()

            _update_mixup_confusion(
                train_confusion,
                logits.argmax(dim=1),
                labels_a,
                labels_b,
                lam,
            )
            grad_norm_value = float(grad_norm.detach().cpu())
            grad_norm_sum += grad_norm_value
            if not np.isfinite(grad_norm_value):
                grad_norm_max = grad_norm_value
            elif np.isfinite(grad_norm_max):
                grad_norm_max = max(grad_norm_max, grad_norm_value)
            grad_norm_steps += 1
            ema.update(teacher)
            train_loss += loss.item()
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "grad": f"{grad_norm_value:.3f}",
            })

        scheduler.step()

        train_metrics = _metrics_from_confusion(
            train_confusion,
            class_names,
        )
        train_mixup_f1 = train_metrics["f1_macro"]
        avg_grad_norm = (
            grad_norm_sum / grad_norm_steps
            if grad_norm_steps > 0
            else 0.0
        )

        ema.apply_shadow(teacher)
        try:
            ema_val_metrics = evaluate(
                teacher,
                val_loader,
                device,
                class_names,
                criterion=criterion,
                cfg=cfg,
            )
        finally:
            ema.restore(teacher)

        avg_loss = train_loss / len(train_loader)
        ema_raw_metrics = ema_val_metrics["raw"]
        ema_biased_metrics = ema_val_metrics["biased"]
        cloudy_precision = ema_raw_metrics["per_class_precision"].get(
            "cloudy",
            0.0,
        )
        cloudy_recall = ema_raw_metrics["per_class_recall"].get(
            "cloudy",
            0.0,
        )
        confusion_rates = {
            source_name: _confusion_rate(
                ema_raw_metrics,
                source_name,
                "cloudy",
                class_names,
            )
            for source_name in ("sunny", "rainy", "foggy")
        }

        print(
            f"Epoch {epoch_label}: "
            f"Train Objective={avg_loss:.4f} | "
            f"MixUp Weighted F1={train_mixup_f1:.4f} | "
            f"LR={backbone_lr:.3e}/{head_lr:.3e} (backbone/head) | "
            f"GradNorm={avg_grad_norm:.3f}/{grad_norm_max:.3f}"
        )
        print(
            f"  Val EMA: Loss={ema_raw_metrics['objective_loss']:.4f} | "
            f"F1={ema_raw_metrics['f1_macro']:.4f} | "
            f"Acc={ema_raw_metrics['accuracy']:.2f}%"
        )
        print(
            f"  Cloudy EMA: P={cloudy_precision:.4f} | "
            f"R={cloudy_recall:.4f} | "
            f"F1={ema_raw_metrics['per_class_f1'].get('cloudy', 0.0):.4f} | "
            f"->cloudy sunny={confusion_rates['sunny']:.2%}, "
            f"rainy={confusion_rates['rainy']:.2%}, "
            f"foggy={confusion_rates['foggy']:.2%}"
        )

        logger.log_metrics("train", {
            "Objective_Loss": avg_loss,
            "MixUp_Weighted_F1": train_mixup_f1,
            "Learning_Rate": backbone_lr,
            "Backbone_Learning_Rate": backbone_lr,
            "Head_Learning_Rate": head_lr,
            "Grad_Norm_Mean": avg_grad_norm,
            "Grad_Norm_Max": grad_norm_max,
        }, epoch_label)

        ema_log_metrics = {
            "Objective_Loss": ema_raw_metrics["objective_loss"],
            "F1_Macro": ema_raw_metrics["f1_macro"],
            "Acc": ema_raw_metrics["accuracy"],
        }
        for cls_name, cls_f1 in ema_raw_metrics["per_class_f1"].items():
            ema_log_metrics[f"F1_{cls_name}"] = cls_f1
        logger.log_metrics("val_ema_raw", ema_log_metrics, epoch_label)

        logger.log_metrics("val_ema_biased", {
            "F1_Macro": ema_biased_metrics["f1_macro"],
            "Acc": ema_biased_metrics["accuracy"],
        }, epoch_label)

        logger.log_metrics("val_confusion_raw", {
            "Sunny_to_Cloudy_Rate": confusion_rates["sunny"],
            "Rainy_to_Cloudy_Rate": confusion_rates["rainy"],
            "Foggy_to_Cloudy_Rate": confusion_rates["foggy"],
        }, epoch_label)
        logger.flush()

        ema_val_f1 = ema_raw_metrics["f1_macro"]
        if ema_val_f1 > best_f1:
            best_f1 = ema_val_f1
            phase_best = phase2_best if is_p2 else phase1_best
            best_model_state = _capture_ema_model_state(teacher, ema)
            _save_best_state(
                best_model_state,
                [phase_best, cfg["teacher_ckpt"]],
                best_f1,
            )

        _save_training_backup(
            teacher,
            ema,
            optimizer,
            scheduler,
            scaler,
            ckpt_dir,
            epoch,
            current_phase,
            best_f1,
            best_model_state,
            class_names,
            cfg,
            train_loader,
            val_loader,
            logger.run_id,
        )

    if best_model_state is None:
        raise RuntimeError("教师训练结束但未产生最佳模型权重")
    logger.close()

    _unwrap(teacher).load_state_dict(best_model_state)
    print(f"\n{'='*60}")
    print(f"✓ 教师训练完成 - Best EMA Raw F1: {best_f1:.4f}")
    print(f"{'='*60}")
    return teacher


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="训练教师模型")
    parser.add_argument(
        "--resume",
        default=None,
        help="从 teacher_backup_epoch_XX.pth 训练周期备份继续",
    )
    args = parser.parse_args()
    train_teacher(resume_path=args.resume)
