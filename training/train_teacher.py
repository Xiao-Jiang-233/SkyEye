# ============ training/train_teacher.py ============
"""
教师模型训练脚本

优化策略：
  ① CrossEntropy + MixUp α=0.1，避免重复软标签正则
  ② EMA decay=0.99993；每轮仅验证 EMA 并据此选择 checkpoint
  ③ 分层 LR：backbone=3e-5，head=3e-4（10×）
  ④ BF16 autocast + 梯度裁剪（无需 GradScaler，RTX 5070 原生支持）
  ⑤ 单阶段 Cosine 训练，无 DRW 过采样、无阶段分割

输出：results/teacher_best.pth
"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.amp import autocast
import numpy as np
from tqdm.auto import tqdm

from config import CONFIG
from models.weather_efficientnet import WeatherEfficientNet
from data.dataset import create_dataloaders
from utils.checkpoint import (
    TRAINING_BACKUP_VERSION,
    atomic_torch_save,
    load_training_backup,
    prune_training_backups,
    restore_dataloader_state,
    restore_random_state,
    seed_everything,
    unwrap_model,
)
from utils.logger import TrainLogger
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


def _make_criterion(cfg, device):
    """创建教师交叉熵损失。"""
    smoothing = float(cfg.get("label_smoothing", 0.0))
    criterion = nn.CrossEntropyLoss(label_smoothing=smoothing).to(device)
    print(f"Classification loss: CrossEntropy(label_smoothing={smoothing})")
    return criterion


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
@torch.no_grad()
def evaluate(model, loader, device, class_names, criterion=None, cfg=None):
    """
    对传入模型一次前向计算验证指标。

    教师训练循环传入 EMA 权重；GPU 侧累计混淆矩阵，epoch 结束只传回 CPU 一次。
    """
    model.eval()
    num_classes = len(class_names)
    raw_confusion = torch.zeros(
        (num_classes, num_classes), device=device, dtype=torch.float64,
    )
    eval_cfg = cfg or CONFIG
    total_loss = 0.0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        if eval_cfg.get("use_channels_last") and device.type == "cuda":
            images = images.to(memory_format=torch.channels_last)
        labels_device = labels.to(device, non_blocking=True)
        logits = model(images)
        batch_size = labels_device.size(0)

        if criterion is not None:
            total_loss += criterion(logits, labels_device).item() * batch_size
        total_samples += batch_size

        preds = logits.argmax(dim=1)
        indices = labels_device * num_classes + preds
        raw_confusion += torch.bincount(
            indices, minlength=num_classes * num_classes,
        ).view(num_classes, num_classes)

    raw_metrics = _metrics_from_confusion(
        raw_confusion.cpu().numpy(), class_names,
    )
    raw_metrics["objective_loss"] = (
        total_loss / total_samples
        if criterion is not None and total_samples > 0
        else None
    )
    return raw_metrics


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
        "label_smoothing",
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

    # fused AdamW 仅 CUDA 可用，CPU 上回退 foreach（PyTorch 默认）
    use_fused = any(
        p.is_cuda for group in param_groups for p in group["params"]
    )
    return optim.AdamW(param_groups, fused=use_fused)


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
        ckpt_dir,
        epoch,
        best_f1,
        best_model_state,
        class_names,
        cfg,
        log_run_id,
):
    """轻量续训备份（每 N 轮 + 最后一轮），仅 model + optimizer + scheduler。"""
    total = cfg["teacher_epochs"]
    interval = cfg.get("training_backup_interval", 5)
    if epoch % interval != 0 and epoch != total - 1:
        return

    completed_epochs = epoch + 1
    path = os.path.join(
        ckpt_dir,
        f"teacher_backup_epoch_{epoch:02d}.pth",
    )
    payload = {
        "backup_version": TRAINING_BACKUP_VERSION,
        "kind": "teacher_training",
        "completed_epoch": completed_epochs,
        "next_epoch_index": completed_epochs,
        "best_f1": best_f1,
        "best_metric": "val_ema_macro_f1",
        "best_model_state": best_model_state,
        "class_names": list(class_names),
        "model_name": cfg["teacher_model"],
        "num_classes": cfg["num_classes"],
        "total_epochs": total,
        "training_config": _teacher_resume_config(cfg),
        "model_state": unwrap_model(model).state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "log_run_id": log_run_id,
    }
    atomic_torch_save(payload, path)
    prune_training_backups(
        ckpt_dir,
        "teacher_backup_epoch_",
        cfg.get("training_backup_keep", 3),
    )
    print(f"  ✓ 训练周期备份: {path}")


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
        f"  ✓ Best EMA F1={best_f1:.4f} -> "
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

    return teacher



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
    if "ema_state" in backup:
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

    单阶段 Cosine 训练：Warmup → Cosine(eta_min=5e-6)，全程 CE + MixUp + EMA。
    无 DRW 过采样、无阶段分割，对齐 ConvNeXt 官方训练风格。
    """
    cfg = CONFIG
    device = torch.device(cfg["device"])
    ckpt_dir = cfg["teacher_ckpt_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    best_ckpt = os.path.join(ckpt_dir, "best.pth")
    total = cfg["teacher_epochs"]
    mixup_alpha = cfg.get("mixup_alpha", 0.1)
    best_f1 = 0.0
    best_model_state = None
    start_epoch = 0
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
        if backup.get("best_metric") != "val_ema_macro_f1":
            raise RuntimeError("训练周期备份的最佳指标口径与当前代码不一致")
        if backup.get("total_epochs") != total:
            raise RuntimeError("训练周期备份的轮数与当前配置不一致")
        if backup.get("training_config") != _teacher_resume_config(cfg):
            raise RuntimeError("训练周期备份的教师超参数与当前配置不一致")

    # ---- AMP 配置 ----
    use_amp = cfg["fp16"] and device.type == "cuda"
    amp_dtype_name = cfg.get("amp_dtype") or "float16"
    amp_dtype = getattr(torch, amp_dtype_name) if use_amp else None
    use_grad_scaler = cfg.get("use_grad_scaler", False) and use_amp
    scaler = torch.amp.GradScaler('cuda') if use_grad_scaler else None

    # ---- 数据 + 模型 + 损失 + 优化器 ----
    train_loader, val_loader, class_counts, class_names = create_dataloaders(
        img_size=cfg["teacher_img_size"],
        batch_size=cfg["teacher_batch_size"],
        val_crop_pct=cfg["teacher_crop_pct"],
    )
    teacher = _create_model(
        cfg,
        device,
        pretrained=(backup is None and cfg["teacher_pretrained"]),
    )

    criterion = _make_criterion(cfg, device)

    optimizer = _create_teacher_optimizer(cfg, teacher)
    warmup_ep = cfg.get("teacher_warmup_epochs", 2)
    if not 0 <= warmup_ep < total:
        raise ValueError("teacher_warmup_epochs 必须在 [0, total epochs) 内")
    if warmup_ep > 0:
        warmup = LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup_ep,
        )
        cosine = CosineAnnealingLR(
            optimizer,
            T_max=total - warmup_ep,
            eta_min=5e-6,
        )
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_ep],
        )
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=total, eta_min=5e-6)

    ema = EMA(teacher, decay=cfg.get("ema_decay", 0.99993))

    if backup is not None:
        start_epoch = int(backup["next_epoch_index"])
        best_f1 = float(backup["best_f1"])
        best_model_state = backup["best_model_state"]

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
            f"(next_epoch={start_epoch + 1}, "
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
    print(f"  Teacher Training: {total} epochs, single-stage Cosine")
    print(f"{'='*60}")
    print(f"Classes: {class_names}")
    print(f"Class distribution: {dict(zip(class_names, class_counts.astype(int)))}")
    print(f"Train: {len(train_loader.dataset)}, Val: {len(val_loader.dataset)}")
    print(
        f"LR: backbone={cfg['teacher_lr']}, head={cfg['teacher_head_lr']}; "
        f"MixUp α: {mixup_alpha}, AMP: {amp_name}{scaler_note}, "
        f"Warmup: {warmup_ep} ep\n"
    )

    # ---- 训练循环 ----
    for epoch in range(start_epoch, total):
        epoch_label = epoch

        teacher.train()
        train_loss = 0.0
        grad_norm_sum = 0.0
        grad_norm_max = 0.0
        grad_norm_steps = 0
        epoch_lrs = _optimizer_scope_lrs(optimizer)
        backbone_lr = epoch_lrs["backbone"]
        head_lr = epoch_lrs["head"]

        log_interval = cfg.get("log_interval", 1)
        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch_label}/{total-1}",
            miniters=log_interval,
            maxinterval=cfg.get("progress_max_interval", float("inf")),
        )
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if cfg.get("use_channels_last") and device.type == "cuda":
                images = images.to(memory_format=torch.channels_last)
            mixed_images, labels_a, labels_b, lam = mixup_data(images, labels, mixup_alpha)

            optimizer.zero_grad(set_to_none=True)
            with autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                logits = teacher(mixed_images)
                loss = lam * criterion(logits, labels_a) + (1 - lam) * criterion(logits, labels_b)
            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    teacher.parameters(),
                    max_norm=cfg.get("grad_clip_max_norm", 1.0),
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    teacher.parameters(),
                    max_norm=cfg.get("grad_clip_max_norm", 1.0),
                )
                optimizer.step()

            grad_norm_value = float(grad_norm.detach().cpu())
            grad_norm_sum += grad_norm_value
            if not np.isfinite(grad_norm_value):
                grad_norm_max = grad_norm_value
            elif np.isfinite(grad_norm_max):
                grad_norm_max = max(grad_norm_max, grad_norm_value)
            grad_norm_steps += 1
            ema.update(teacher)
            train_loss += loss.item()
            if batch_idx % log_interval == 0:
                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "grad": f"{grad_norm_value:.3f}",
                })

        scheduler.step()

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
        cloudy_precision = ema_val_metrics["per_class_precision"].get(
            "cloudy",
            0.0,
        )
        cloudy_recall = ema_val_metrics["per_class_recall"].get(
            "cloudy",
            0.0,
        )
        confusion_rates = {
            source_name: _confusion_rate(
                ema_val_metrics,
                source_name,
                "cloudy",
                class_names,
            )
            for source_name in ("sunny", "rainy", "foggy")
        }

        print(
            f"Epoch {epoch_label}: "
            f"Train Loss={avg_loss:.4f} | "
            f"LR={backbone_lr:.3e}/{head_lr:.3e} (backbone/head) | "
            f"GradNorm={avg_grad_norm:.3f}/{grad_norm_max:.3f}"
        )
        print(
            f"  Val EMA: Loss={ema_val_metrics['objective_loss']:.4f} | "
            f"F1={ema_val_metrics['f1_macro']:.4f} | "
            f"Acc={ema_val_metrics['accuracy']:.2f}%"
        )
        print(
            f"  Cloudy EMA: P={cloudy_precision:.4f} | "
            f"R={cloudy_recall:.4f} | "
            f"F1={ema_val_metrics['per_class_f1'].get('cloudy', 0.0):.4f} | "
            f"->cloudy sunny={confusion_rates['sunny']:.2%}, "
            f"rainy={confusion_rates['rainy']:.2%}, "
            f"foggy={confusion_rates['foggy']:.2%}"
        )

        logger.log_metrics("train", {
            "Objective_Loss": avg_loss,
            "Learning_Rate": backbone_lr,
            "Backbone_Learning_Rate": backbone_lr,
            "Head_Learning_Rate": head_lr,
            "Grad_Norm_Mean": avg_grad_norm,
            "Grad_Norm_Max": grad_norm_max,
        }, epoch_label)

        ema_log_metrics = {
            "Objective_Loss": ema_val_metrics["objective_loss"],
            "F1_Macro": ema_val_metrics["f1_macro"],
            "Acc": ema_val_metrics["accuracy"],
        }
        for cls_name, cls_f1 in ema_val_metrics["per_class_f1"].items():
            ema_log_metrics[f"F1_{cls_name}"] = cls_f1
        logger.log_metrics("val_ema", ema_log_metrics, epoch_label)

        logger.log_metrics("val_confusion", {
            "Sunny_to_Cloudy_Rate": confusion_rates["sunny"],
            "Rainy_to_Cloudy_Rate": confusion_rates["rainy"],
            "Foggy_to_Cloudy_Rate": confusion_rates["foggy"],
        }, epoch_label)
        logger.flush()

        ema_val_f1 = ema_val_metrics["f1_macro"]
        if ema_val_f1 > best_f1:
            best_f1 = ema_val_f1
            best_model_state = _capture_ema_model_state(teacher, ema)
            _save_best_state(
                best_model_state,
                [best_ckpt, cfg["teacher_ckpt"]],
                best_f1,
            )

        _save_training_backup(
            teacher,
            ema,
            optimizer,
            scheduler,
            ckpt_dir,
            epoch,
            best_f1,
            best_model_state,
            class_names,
            cfg,
            logger.run_id,
        )

    if best_model_state is None:
        raise RuntimeError("教师训练结束但未产生最佳模型权重")
    logger.close()

    _unwrap(teacher).load_state_dict(best_model_state)
    print(f"\n{'='*60}")
    print(f"✓ 教师训练完成 - Best EMA F1: {best_f1:.4f}")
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
