# ============ training/train_teacher.py ============
"""
教师模型训练脚本

优化策略（ConvNeXt V2 官方 finetune 结构语义 + 天气任务弱增强）：
  ① 前向路径: forward_features → forward_head(pre_logits=False)
               即 GAP → 预训练 LayerNorm → Linear(4, init×0.001)
  ② LLRD: group-wise layer decay=0.6，stem 几乎冻结
  ③ Per-step Warmup+Cosine 调度，所有参数组共享倍率
  ④ EMA decay=0.9999 每步更新；每轮同时验证 raw + EMA
  ⑤ MixUp α=0.1, CutMix=0, LabelSmoothing=0, RandomErasing=0
  ⑥ DropPath=0.1, WD=0.05（官方值）, grad_clip=5.0
  ⑦ BF16 autocast（RTX 5070 原生支持，无需 GradScaler）

输出：results/teacher_best.pth
"""
import math
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast
import numpy as np
from tqdm import tqdm

from config import CONFIG
from models.weather_classifier import WeatherClassifier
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
    smoothing = float(cfg.get("label_smoothing", 0.0))
    criterion = nn.CrossEntropyLoss(label_smoothing=smoothing).to(device)
    print(f"Classification loss: CrossEntropy(label_smoothing={smoothing})")
    return criterion


# ============================================================
# EMA (Exponential Moving Average)
# ============================================================
class EMA:
    """模型权重指数滑动平均。shadow = decay × shadow + (1-decay) × current"""

    def __init__(self, model, decay=0.9999):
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
                    value, alpha=1 - self.decay)
            else:
                self.shadow[name].copy_(value)

    def apply_shadow(self, model):
        model = unwrap_model(model)
        current_state = model.state_dict()
        for name, value in current_state.items():
            self._backup[name] = value.detach().clone()
            value.copy_(self.shadow[name])

    def restore(self, model):
        model = unwrap_model(model)
        current_state = model.state_dict()
        for name, value in current_state.items():
            value.copy_(self._backup[name])
        self._backup.clear()

    def state_dict(self):
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, state):
        self.decay = state["decay"]
        if set(state["shadow"]) != set(self.shadow):
            raise RuntimeError("EMA 参数名称与当前模型不匹配")
        self.shadow = {
            name: tensor.to(self.shadow[name].device)
            for name, tensor in state["shadow"].items()
        }
        self._backup.clear()


# ---- Parameter Name Normalization ----

_STRIP_PREFIXES = ("module.", "_orig_mod.", "backbone.")

def _normalize_param_name(name):
    """剥离模型包装前缀，得到规范化的参数名。

    WeatherClassifier 将 timm 模型存在 self.backbone 下，
    因此 timm 参数名均带 backbone. 前缀；
    DataParallel/torch.compile 还会叠加 module./_orig_mod.。
    这里循环剥离所有已知前缀，使得后续分组逻辑只需匹配规范名。
    """
    while True:
        stripped = name
        for prefix in _STRIP_PREFIXES:
            if name.startswith(prefix):
                stripped = name[len(prefix):]
                break
        if stripped == name:
            return name
        name = stripped


# ============================================================
# LLRD Optimizer — Layer-wise Learning Rate Decay
# ============================================================

def _get_num_layer_for_convnext(name, num_stage3_blocks=27, blocks_per_group=3):
    """
    为 ConvNeXt V2 参数分配 layer index (0 = 最靠近输出)。

    - Stage 3 (27 blocks): 每 blocks_per_group 个 block 编为一组 → 9 组
      按 block 序号递增 layer index（越靠近输出越小）
    - Stage 4 (3 blocks): 紧跟 Stage 3 之后
    - head: idx=-1 不参与层级衰减（单独处理）
    - 其他 Stage 按 stage 序号编排

    返回 (layer_idx, is_head)
    """
    if name.startswith("head."):
        return -1, True  # head 单独处理

    # Stage 4: stages.3 → 紧接 Stage 3 之后
    if "stages.3" in name:
        return 0, False  # 最靠近输出
    # Stage 3: stages.2.blocks.{N}  → 按 block N 分组
    if "stages.2" in name:
        # 提取 block 编号
        import re
        m = re.search(r'stages\.2\.blocks\.(\d+)', name)
        if m:
            block_idx = int(m.group(1))
            # 从最后一个 block 开始递减编号
            group_idx = (num_stage3_blocks - 1 - block_idx) // blocks_per_group
            return 1 + group_idx, False  # 1~9
        # stages.2.downsample 等非 block 参数归到 stage 3 层首
        return 1, False
    # Stage 2: stages.1
    if "stages.1" in name:
        return 10, False
    # Stage 1: stages.0
    if "stages.0" in name:
        return 11, False
    # Stem
    return 12, False


def _create_teacher_optimizer(cfg, teacher):
    """
    ConvNeXt V2 官方风格 LLRD AdamW。

    参数组结构：
      - head.fc.weight  : LR=teacher_head_lr, WD=0.05
      - head.fc.bias    : LR=teacher_head_lr, WD=0
      - head.norm.*     : LR=teacher_lr (骨干顶层), WD=0
      - backbone layers : LR=teacher_lr × layer_decay^(layer_idx/num_layers-1)
                          WD=0.05 (Conv/Linear weight) / 0 (bias/LN/GRN)
    """
    base_model = unwrap_model(teacher)
    if hasattr(base_model, "_orig_mod"):
        base_model = base_model._orig_mod

    head_lr = cfg.get("teacher_head_lr", 1.5e-4)
    backbone_top_lr = cfg["teacher_lr"]  # 3e-5
    wd = cfg["teacher_weight_decay"]     # 0.05

    # ---- LLRD 参数 ----
    layer_decay = cfg.get("teacher_layer_decay", 0.6)
    total_layers = 13  # stem(1) + stage0(1) + stage1(1) + stage2(9 groups) + stage3(1)
    layer_scales = {}
    for i in range(total_layers):
        layer_scales[i] = layer_decay ** i  # i=0 → 1.0, i=12 → 0.6^12

    # ---- 收集参数 ----
    groups = {
        "head_fc_weight": [],   # WD=0.05
        "head_fc_bias": [],     # WD=0
        "head_norm": [],        # WD=0
        "layer": {},            # {layer_idx: {"decay": [], "no_decay": []}}
    }

    for name, parameter in teacher.named_parameters():
        if not parameter.requires_grad:
            continue

        norm_name = _normalize_param_name(name)
        layer_idx, is_head = _get_num_layer_for_convnext(norm_name)

        # bias / 1D params (LN, GRN gamma/beta) → no weight decay
        no_decay = (parameter.ndim <= 1 or "bias" in norm_name
                    or "norm" in norm_name.lower() or "grn" in norm_name.lower())

        if is_head:
            if no_decay:
                if "norm" in name.lower():
                    groups["head_norm"].append(parameter)
                else:
                    groups["head_fc_bias"].append(parameter)
            else:
                groups["head_fc_weight"].append(parameter)
        else:
            if layer_idx not in groups["layer"]:
                groups["layer"][layer_idx] = {"decay": [], "no_decay": []}
            key = "no_decay" if no_decay else "decay"
            groups["layer"][layer_idx][key].append(parameter)

    # ---- 构建 optimizer param_groups ----
    param_groups = []

    # head.fc weight
    if groups["head_fc_weight"]:
        param_groups.append({
            "params": groups["head_fc_weight"],
            "lr": head_lr,
            "weight_decay": wd,
            "group_name": "head_fc_weight",
        })
    # head.fc bias
    if groups["head_fc_bias"]:
        param_groups.append({
            "params": groups["head_fc_bias"],
            "lr": head_lr,
            "weight_decay": 0.0,
            "group_name": "head_fc_bias",
        })
    # head.norm (pretrained final LayerNorm)
    if groups["head_norm"]:
        param_groups.append({
            "params": groups["head_norm"],
            "lr": backbone_top_lr,
            "weight_decay": 0.0,
            "group_name": "head_norm",
        })

    # backbone layers
    for layer_idx in sorted(groups["layer"].keys()):
        scale = layer_scales[layer_idx]
        layer_lr = backbone_top_lr * scale
        layer_data = groups["layer"][layer_idx]
        if layer_data["decay"]:
            param_groups.append({
                "params": layer_data["decay"],
                "lr": layer_lr,
                "weight_decay": wd,
                "group_name": f"layer_{layer_idx}_decay",
            })
        if layer_data["no_decay"]:
            param_groups.append({
                "params": layer_data["no_decay"],
                "lr": layer_lr,
                "weight_decay": 0.0,
                "group_name": f"layer_{layer_idx}_no_decay",
            })

    # 验证参数无遗漏、无重复
    all_ids = set()
    for group in param_groups:
        for p in group["params"]:
            pid = id(p)
            if pid in all_ids:
                raise RuntimeError(f"参数重复出现在多个 optimizer group 中")
            all_ids.add(pid)

    model_param_ids = {id(p) for p in teacher.parameters() if p.requires_grad}
    missing = model_param_ids - all_ids
    if missing:
        raise RuntimeError(f"{len(missing)} 个参数未分配到任何 optimizer group")

    use_fused = any(p.is_cuda for group in param_groups for p in group["params"])
    optimizer = optim.AdamW(param_groups, fused=use_fused)

    # 日志
    print(f"LLRD optimizer: {len(param_groups)} param groups, "
          f"layer_decay={layer_decay}, total_layers={total_layers}")
    for g in param_groups:
        print(f"  {g['group_name']}: lr={g['lr']:.2e}, wd={g['weight_decay']}, "
              f"params={len(g['params'])}")

    return optimizer


def _capture_layer_lrs(optimizer):
    """返回各参数组的当前 LR，用于日志。"""
    lrs = {}
    for g in optimizer.param_groups:
        name = g["group_name"]
        lrs[name] = g["lr"]
    return lrs


# ============================================================
# Per-Step LR Scheduler
# ============================================================

def _create_teacher_scheduler(optimizer, cfg, steps_per_epoch):
    """
    按 optimizer step 更新的 Warmup + Cosine 调度器。

    前 warmup_epochs 轮：0.1× → 1.0× 线性
    剩余轮：Cosine → min_lr
    所有参数组共享同一倍率，保持各组 LR 比例。
    """
    warmup_ep = cfg.get("teacher_warmup_epochs", 3)
    total_ep = cfg["teacher_epochs"]
    warmup_steps = int(warmup_ep * steps_per_epoch)
    total_steps = total_ep * steps_per_epoch
    min_lr = cfg.get("teacher_min_lr", 1e-6)
    base_lr = cfg["teacher_lr"]  # 顶层骨干 LR

    def lr_factor(step):
        if step < warmup_steps:
            return 0.1 + 0.9 * step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine_val = 0.5 * (1.0 + math.cos(math.pi * progress))
        # 将 min_lr_ratio 转为各组的倍率下限
        # 各组 min = group_peak_lr × (min_lr / 顶层峰值 LR)
        return cosine_val

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    # 单独叠加 min_lr 的逻辑：每组至少保留 (min_lr / base_lr) × group_peak_lr
    # 通过自定义 LambdaLR 返回 max(cosine_val, min_ratio_for_group)
    # 简化：用余弦衰减的 eta_min 统一设到 min_lr
    min_lr_ratio = min_lr / base_lr

    def lr_factor_with_min(step):
        factor = lr_factor(step)
        return max(factor, min_lr_ratio)

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_factor_with_min)

    print(f"Per-step scheduler: {warmup_steps} warmup + "
          f"{total_steps - warmup_steps} cosine steps, "
          f"min_lr_ratio={min_lr_ratio:.4f}")
    return scheduler


# ============================================================
# Evaluate
# ============================================================
@torch.no_grad()
def evaluate(model, loader, device, class_names, criterion=None, cfg=None):
    """GPU 侧累积混淆矩阵，返回完整指标。"""
    model.eval()
    num_classes = len(class_names)
    raw_confusion = torch.zeros(
        (num_classes, num_classes), device=device, dtype=torch.float64)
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
            indices, minlength=num_classes * num_classes).view(num_classes, num_classes)

    raw_metrics = _metrics_from_confusion(
        raw_confusion.cpu().numpy(), class_names)
    raw_metrics["objective_loss"] = (
        total_loss / total_samples
        if criterion is not None and total_samples > 0 else None)
    return raw_metrics


def _teacher_resume_config(cfg):
    keys = (
        "teacher_lr", "teacher_head_lr", "teacher_weight_decay",
        "teacher_img_size", "teacher_batch_size", "teacher_crop_pct",
        "teacher_warmup_epochs", "teacher_min_lr", "teacher_layer_decay",
        "teacher_drop_path_rate", "mixup_alpha", "label_smoothing",
        "ema_decay", "fp16", "amp_dtype", "use_grad_scaler",
    )
    return {key: cfg.get(key) for key in keys}


def _unwrap(model):
    return unwrap_model(model)


# ============================================================
# 训练备份
# ============================================================

def _capture_random_state():
    """捕获全局随机状态（用于训练备份）。"""
    import random
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all()
        if torch.cuda.is_available() else None,
    }


def _capture_dataloader_state(train_loader, val_loader):
    """捕获 DataLoader 的 generator 状态。"""
    state = {}
    for name, loader in [("train", train_loader), ("val", val_loader)]:
        if hasattr(loader, "generator") and loader.generator is not None:
            state[name] = loader.generator.get_state()
    return state if state else None


def _save_training_backup(
        model, ema, optimizer, scheduler, scaler,
        train_loader, val_loader, ckpt_dir, epoch,
        best_f1, best_model_state, class_names, cfg, log_run_id,
):
    """完整续训备份：EMA + 随机状态 + DataLoader + AMP scaler。"""
    total = cfg["teacher_epochs"]
    interval = cfg.get("training_backup_interval", 5)
    if epoch % interval != 0 and epoch != total - 1:
        return

    completed_epochs = epoch + 1
    path = os.path.join(ckpt_dir, f"teacher_backup_epoch_{epoch:02d}.pth")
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
        "ema_state": ema.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "random_state": _capture_random_state(),
        "dataloader_state": _capture_dataloader_state(train_loader, val_loader),
        "scaler_state": scaler.state_dict() if scaler else None,
        "log_run_id": log_run_id,
    }
    atomic_torch_save(payload, path)
    prune_training_backups(
        ckpt_dir, "teacher_backup_epoch_", cfg.get("training_backup_keep", 3))
    print(f"  ✓ 训练周期备份: {path} (含 EMA + RNG + DataLoader 状态)")


def _capture_ema_model_state(model, ema):
    ema.apply_shadow(model)
    try:
        return {
            name: value.detach().cpu().clone()
            for name, value in unwrap_model(model).state_dict().items()
        }
    finally:
        ema.restore(model)


def _save_best_state(state, paths, best_f1):
    for pth in paths:
        atomic_torch_save(state, pth)
    print(f"  ✓ Best EMA F1={best_f1:.4f} -> "
          + ", ".join(os.path.basename(p) for p in paths))


def _create_model(cfg, device, checkpoint_path=None, pretrained=None):
    if pretrained is None:
        pretrained = checkpoint_path is None and cfg["teacher_pretrained"]
    teacher = WeatherClassifier(
        model_name=cfg["teacher_model"],
        num_classes=cfg["num_classes"],
        pretrained=pretrained,
        drop_path_rate=cfg.get("teacher_drop_path_rate", 0.1),
    ).to(device)

    if cfg.get("use_channels_last") and device.type == "cuda":
        teacher = teacher.to(memory_format=torch.channels_last)

    if checkpoint_path and os.path.exists(checkpoint_path):
        teacher.load_state_dict(
            torch.load(checkpoint_path, weights_only=True, map_location=device))
        print(f"Loaded: {checkpoint_path}")

    if device.type == "cuda" and torch.cuda.device_count() > 1:
        print(f"启用 DataParallel: {torch.cuda.device_count()} 张 GPU")
        teacher = nn.DataParallel(teacher)

    return teacher


def _restore_teacher_training(
        backup, teacher, optimizer, scheduler, ema, scaler, class_names):
    if backup["class_names"] != list(class_names):
        raise RuntimeError(
            f"backup class_names={backup['class_names']}, "
            f"current={list(class_names)}")
    unwrap_model(teacher).load_state_dict(backup["model_state"])
    optimizer.load_state_dict(backup["optimizer_state"])
    scheduler.load_state_dict(backup["scheduler_state"])
    if "ema_state" in backup:
        ema.load_state_dict(backup["ema_state"])
    scaler_state = backup.get("scaler_state")
    if scaler_state is not None:
        if scaler is None:
            raise RuntimeError("备份含 GradScaler 但当前未启用")
        scaler.load_state_dict(scaler_state)
    restore_random_state(backup.get("random_state"))


# ============================================================
# 教师训练主函数
# ============================================================
def train_teacher(resume_path=None):
    """
    ConvNeXt V2 Base@384 教师训练。

    官方结构语义 + 天气任务弱增强：
      - LLRD group decay=0.6, 13 层分组
      - Per-step Warmup(0.1→1.0, 3ep) + Cosine(→1e-6, 27ep)
      - EMA 0.9999 每步更新；每轮同时验证 raw + EMA
      - MixUp α=0.1, DropPath=0.1, WD=0.05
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
        resume_path, device, "teacher_training"
    ) if resume_path else None
    if backup is None:
        seed_everything(cfg["seed"])
    if backup is not None:
        if backup.get("model_name") != cfg["teacher_model"]:
            raise RuntimeError(
                f"backup model={backup.get('model_name')}, "
                f"current={cfg['teacher_model']}")
        if backup.get("num_classes") != cfg["num_classes"]:
            raise RuntimeError("backup num_classes 不一致")
        if backup.get("best_metric") != "val_ema_macro_f1":
            raise RuntimeError("backup 最佳指标口径不一致")
        if backup.get("total_epochs") != total:
            raise RuntimeError("backup epochs 不一致")
        if backup.get("training_config") != _teacher_resume_config(cfg):
            raise RuntimeError("backup 教师超参数不一致")

    # ---- AMP 配置 ----
    use_amp = cfg["fp16"] and device.type == "cuda"
    amp_dtype_name = cfg.get("amp_dtype") or "float16"
    amp_dtype = getattr(torch, amp_dtype_name) if use_amp else None
    use_grad_scaler = cfg.get("use_grad_scaler", False) and use_amp
    scaler = torch.amp.GradScaler("cuda") if use_grad_scaler else None

    # ---- 数据 + 模型 + 优化器 ----
    train_loader, val_loader, class_counts, class_names = create_dataloaders(
        img_size=cfg["teacher_img_size"],
        batch_size=cfg["teacher_batch_size"],
        val_crop_pct=cfg["teacher_crop_pct"],
    )
    teacher = _create_model(
        cfg, device,
        pretrained=(backup is None and cfg["teacher_pretrained"]),
    )
    criterion = _make_criterion(cfg, device)
    optimizer = _create_teacher_optimizer(cfg, teacher)
    scheduler = _create_teacher_scheduler(
        optimizer, cfg, len(train_loader))
    ema = EMA(teacher, decay=cfg.get("ema_decay", 0.9999))

    if backup is not None:
        start_epoch = int(backup["next_epoch_index"])
        best_f1 = float(backup["best_f1"])
        best_model_state = backup["best_model_state"]
        _restore_teacher_training(
            backup, teacher, optimizer, scheduler, ema, scaler, class_names)
        restore_dataloader_state(
            backup.get("dataloader_state"), train_loader, val_loader)
        print(f"已恢复教师训练: next_epoch={start_epoch+1}, best_ema_f1={best_f1:.4f}")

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
    print(f"  Teacher: {cfg['teacher_model']} @ {cfg['teacher_img_size']}px")
    print(f"  Epochs: {total} | Batch: {cfg['teacher_batch_size']} | "
          f"Steps/epoch: {len(train_loader)}")
    print(f"  LLRD: layer_decay={cfg.get('teacher_layer_decay', 0.6)} | "
          f"DropPath={cfg.get('teacher_drop_path_rate', 0.1)}")
    print(f"  MixUp α={mixup_alpha} | EMA={cfg['ema_decay']} | "
          f"AMP: {amp_name}{scaler_note}")
    print(f"  Classes: {class_names}")
    print(f"  Train: {len(train_loader.dataset)}, Val: {len(val_loader.dataset)}")
    print(f"{'='*60}\n")

    # ---- 训练循环 ----
    global_step = start_epoch * len(train_loader)

    for epoch in range(start_epoch, total):
        epoch_label = epoch
        teacher.train()
        train_loss = 0.0
        grad_norm_sum = 0.0
        grad_norm_max = 0.0
        grad_norm_steps = 0
        clip_triggered = 0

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
            mixed_images, labels_a, labels_b, lam = mixup_data(
                images, labels, mixup_alpha)

            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = teacher(mixed_images)
                loss = lam * criterion(logits, labels_a) + \
                    (1 - lam) * criterion(logits, labels_b)
            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    teacher.parameters(),
                    max_norm=cfg.get("grad_clip_max_norm", 5.0),
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    teacher.parameters(),
                    max_norm=cfg.get("grad_clip_max_norm", 5.0),
                )
                optimizer.step()

            # Per-step scheduler + EMA
            scheduler.step()
            ema.update(teacher)
            global_step += 1

            grad_norm_value = float(grad_norm.detach().cpu())
            grad_norm_sum += grad_norm_value
            if not np.isfinite(grad_norm_value):
                grad_norm_max = grad_norm_value
            elif np.isfinite(grad_norm_max):
                grad_norm_max = max(grad_norm_max, grad_norm_value)
            grad_norm_steps += 1
            if grad_norm_value >= cfg.get("grad_clip_max_norm", 5.0) - 1e-6:
                clip_triggered += 1
            train_loss += loss.item()

            if batch_idx % log_interval == 0:
                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "grad": f"{grad_norm_value:.3f}",
                })

        avg_grad_norm = (
            grad_norm_sum / grad_norm_steps if grad_norm_steps > 0 else 0.0)
        clip_pct = clip_triggered / max(1, grad_norm_steps)

        # ---- 验证：先 raw 后 EMA ----
        raw_val_metrics = evaluate(
            teacher, val_loader, device, class_names, criterion=criterion, cfg=cfg)

        ema.apply_shadow(teacher)
        try:
            ema_val_metrics = evaluate(
                teacher, val_loader, device, class_names,
                criterion=criterion, cfg=cfg)
        finally:
            ema.restore(teacher)

        avg_loss = train_loss / len(train_loader)

        # ---- 日志: per-class metrics + confusion pairs ----
        confusion_rates = {}
        for src in ("sunny", "rainy"):
            confusion_rates[f"{src}_to_cloudy"] = _confusion_rate(
                ema_val_metrics, src, "cloudy", class_names)
        cloudy_to_sunny = _confusion_rate(
            ema_val_metrics, "cloudy", "sunny", class_names)
        cloudy_to_rainy = _confusion_rate(
            ema_val_metrics, "cloudy", "rainy", class_names)

        # 预测熵
        ema_f1 = ema_val_metrics["f1_macro"]
        raw_f1 = raw_val_metrics["f1_macro"]
        f1_gap = ema_f1 - raw_f1

        print(
            f"Epoch {epoch_label}: "
            f"Loss={avg_loss:.4f} | "
            f"GradNorm={avg_grad_norm:.3f}/{grad_norm_max:.3f} | "
            f"Clip={clip_pct:.1%}"
        )
        print(
            f"  Raw:  F1={raw_f1:.4f} Acc={raw_val_metrics['accuracy']:.2f}%  "
            f"EMA:  F1={ema_f1:.4f} Acc={ema_val_metrics['accuracy']:.2f}%  "
            f"(Δ={f1_gap:+.4f})"
        )
        print(
            f"  Per-class EMA F1: " +
            "  ".join(
                f"{c}={ema_val_metrics['per_class_f1'].get(c, 0):.4f}"
                for c in class_names))
        print(
            f"  Confusion: cloudy→sunny={cloudy_to_sunny:.2%} "
            f"cloudy→rainy={cloudy_to_rainy:.2%} | "
            f"sunny→cloudy={confusion_rates['sunny_to_cloudy']:.2%} "
            f"rainy→cloudy={confusion_rates['rainy_to_cloudy']:.2%}"
        )

        # ---- TensorBoard ----
        logger.log_metrics("train", {
            "Objective_Loss": avg_loss,
            "Grad_Norm_Mean": avg_grad_norm,
            "Grad_Norm_Max": grad_norm_max,
            "Clip_Ratio": clip_pct,
        }, epoch_label)

        ema_log = {
            "Objective_Loss": ema_val_metrics["objective_loss"],
            "F1_Macro": ema_f1,
            "Accuracy": ema_val_metrics["accuracy"],
            "F1_gap_vs_raw": f1_gap,
        }
        for c in class_names:
            ema_log[f"F1_{c}"] = ema_val_metrics["per_class_f1"].get(c, 0.0)
            ema_log[f"Precision_{c}"] = ema_val_metrics["per_class_precision"].get(c, 0.0)
            ema_log[f"Recall_{c}"] = ema_val_metrics["per_class_recall"].get(c, 0.0)
        logger.log_metrics("val_ema", ema_log, epoch_label)

        logger.log_metrics("val_raw", {
            "F1_Macro": raw_f1,
            "Accuracy": raw_val_metrics["accuracy"],
        }, epoch_label)

        logger.log_metrics("val_confusion", {
            "Cloudy_to_Sunny": cloudy_to_sunny,
            "Cloudy_to_Rainy": cloudy_to_rainy,
            "Sunny_to_Cloudy": confusion_rates["sunny_to_cloudy"],
            "Rainy_to_Cloudy": confusion_rates["rainy_to_cloudy"],
        }, epoch_label)
        logger.flush()

        # ---- 最佳模型保存 ----
        if ema_f1 > best_f1:
            best_f1 = ema_f1
            best_model_state = _capture_ema_model_state(teacher, ema)
            _save_best_state(
                best_model_state,
                [best_ckpt, cfg["teacher_ckpt"]],
                best_f1,
            )

        _save_training_backup(
            teacher, ema, optimizer, scheduler, scaler,
            train_loader, val_loader, ckpt_dir, epoch,
            best_f1, best_model_state, class_names, cfg, logger.run_id,
        )

    if best_model_state is None:
        raise RuntimeError("教师训练结束但未产生最佳模型权重")
    logger.close()

    # 加载最佳权重到 CPU，避免占用 GPU 显存（蒸馏阶段会从磁盘重新加载教师）
    _unwrap(teacher).load_state_dict(
        {k: v.cpu() for k, v in best_model_state.items()})
    teacher = teacher.cpu()

    # 显式释放训练过程中占用的 GPU 资源
    del train_loader, val_loader, optimizer, scheduler, ema, best_model_state
    if scaler is not None:
        del scaler

    # 强制 PyTorch 回收 CUDA 缓存（释放碎片化显存给下一个训练阶段）
    if device.type == "cuda":
        torch.cuda.empty_cache()
        print("  GPU 显存已释放")

    print(f"\n{'='*60}")
    print(f"✓ 教师训练完成 - Best EMA F1: {best_f1:.4f}")
    print(f"{'='*60}")
    return teacher


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="训练教师模型")
    parser.add_argument(
        "--resume", default=None,
        help="从 teacher_backup_epoch_XX.pth 继续训练")
    args = parser.parse_args()
    train_teacher(resume_path=args.resume)
