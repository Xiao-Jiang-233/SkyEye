# ============ models/distill_wrapper.py ============
"""
知识蒸馏训练器

支持两种蒸馏模式：
1. DKD：解耦目标类 TCKD 与非目标类 NCKD
2. 中间层特征蒸馏：MSE(proj(feat_S), feat_T)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.amp import autocast
import os
import numpy as np
from tqdm.auto import tqdm

from config import CONFIG
from utils.checkpoint import (
    TRAINING_BACKUP_VERSION,
    atomic_torch_save,
    load_training_backup,
    prune_training_backups,
    restore_dataloader_state,
    restore_random_state,
    unwrap_model,
)
from utils.logger import TrainLogger
from utils.metrics import confusion_rate, metrics_from_confusion


def _target_class_mask(logits, labels):
    return torch.zeros_like(logits, dtype=torch.bool).scatter_(
        1,
        labels.unsqueeze(1),
        True,
    )


def _collapse_target_probabilities(probabilities, target_mask):
    target_probability = (probabilities * target_mask).sum(
        dim=1,
        keepdim=True,
    )
    other_probability = (
        probabilities * ~target_mask
    ).sum(dim=1, keepdim=True)
    return torch.cat(
        [target_probability, other_probability],
        dim=1,
    )


def decoupled_kd_loss(
        student_logits,
        teacher_logits,
        labels,
        temperature=4.0,
        alpha=1.0,
        beta=4.0):
    """计算 DKD：目标类蒸馏 TCKD + 非目标类蒸馏 NCKD。"""
    if temperature <= 0:
        raise ValueError("DKD temperature 必须大于 0")

    student_logits = student_logits.float()
    teacher_logits = teacher_logits.detach().float()
    target_mask = _target_class_mask(student_logits, labels)
    scale = temperature * temperature

    student_probabilities = F.softmax(
        student_logits / temperature,
        dim=1,
    )
    teacher_probabilities = F.softmax(
        teacher_logits / temperature,
        dim=1,
    )
    student_binary = _collapse_target_probabilities(
        student_probabilities,
        target_mask,
    )
    teacher_binary = _collapse_target_probabilities(
        teacher_probabilities,
        target_mask,
    )
    tckd_loss = F.kl_div(
        student_binary.clamp_min(1e-12).log(),
        teacher_binary,
        reduction="batchmean",
    ) * scale

    masked_student_logits = (
        student_logits / temperature
    ).masked_fill(target_mask, -1e9)
    masked_teacher_logits = (
        teacher_logits / temperature
    ).masked_fill(target_mask, -1e9)
    nckd_loss = F.kl_div(
        F.log_softmax(masked_student_logits, dim=1),
        F.softmax(masked_teacher_logits, dim=1),
        reduction="batchmean",
    ) * scale
    return alpha * tckd_loss + beta * nckd_loss


class FeatureProjector(nn.Module):
    """
    1×1 卷积投影层：将 Student 的特征通道数映射到 Teacher 的通道数
    用于中间层特征对齐
    """

    def __init__(self, student_channels, teacher_channels):
        super().__init__()
        self.proj = nn.Conv2d(student_channels, teacher_channels, kernel_size=1)

    def forward(self, student_feat):
        return self.proj(student_feat)


class DistillationTrainer:
    """
    知识蒸馏训练器

    组合损失 = CE + warmup × (α × TCKD + β × NCKD)
             + feature_weight × MSE(feat_S, feat_T)

    Args:
        teacher: nn.Module — 教师模型（已训练，将被冻结）
        student: nn.Module — 学生模型（待训练）
        device: torch.device
        cfg: dict — CONFIG 字典
    """

    def __init__(self, teacher, student, device, cfg=None, class_names=None):
        self.teacher = teacher
        self.student = student
        self.device = device
        self.cfg = cfg or CONFIG
        self.class_names = class_names  # 避免 evaluate 中链式耦合 loader.dataset.dataset.classes

        # 自适应 AMP
        self.use_amp = self.cfg["fp16"] and self.device.type == "cuda"
        amp_dtype_name = self.cfg.get("amp_dtype") or "float16"
        self.amp_dtype = getattr(torch, amp_dtype_name) if self.use_amp else None
        self.use_grad_scaler = self.cfg.get("use_grad_scaler", False) and self.use_amp
        self.scaler = torch.amp.GradScaler('cuda') if self.use_grad_scaler else None

        # 冻结教师
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad = False

        teacher_model = unwrap_model(teacher)
        student_model = unwrap_model(student)
        if hasattr(student_model, "_orig_mod"):
            student_model = student_model._orig_mod
        self.teacher_stage_info = {
            stage["reduction"]: stage
            for stage in teacher_model.get_stage_info()
        }
        self.student_stage_info = {
            stage["reduction"]: stage
            for stage in student_model.get_stage_info()
        }
        requested_reductions = self.cfg.get(
            "kd_feature_reductions",
            [8, 16, 32],
        )
        self.kd_reductions = [
            reduction
            for reduction in requested_reductions
            if reduction in self.teacher_stage_info
            and reduction in self.student_stage_info
        ]
        if not self.kd_reductions:
            raise RuntimeError(
                "Teacher/Student 没有可对齐的 KD 特征缩放层"
            )

        self.proj_layers = nn.ModuleList([
            FeatureProjector(
                self.student_stage_info[reduction]["channels"],
                self.teacher_stage_info[reduction]["channels"],
            ).to(device)
            for reduction in self.kd_reductions
        ])
        self._optimizer_parameters = (
            list(self.student.parameters())
            + list(self.proj_layers.parameters())
        )

        print(f"Feature KD reductions: {self.kd_reductions}")
        print(
            "Teacher channels: "
            f"{[self.teacher_stage_info[r]['channels'] for r in self.kd_reductions]}"
        )
        print(
            "Student channels: "
            f"{[self.student_stage_info[r]['channels'] for r in self.kd_reductions]}"
        )

    def _resume_config(self):
        """影响蒸馏优化轨迹、恢复时必须一致的配置。"""
        keys = (
            "dkd_temperature",
            "dkd_alpha",
            "dkd_beta",
            "dkd_weight",
            "dkd_ce_weight",
            "dkd_warmup_epochs",
            "kd_feature_weight",
            "kd_feature_reductions",
            "feature_schedule",
            "feature_warmup_epochs",
            "feature_decay_epochs",
            "kd_lr",
            "kd_epochs",
            "teacher_model",
            "student_model",
            "teacher_img_size",
            "student_img_size",
            "kd_batch_size",
            "kd_lr_warmup_epochs",
            "label_smoothing",
            "fp16",
            "amp_dtype",
            "use_grad_scaler",
        )
        return {key: self.cfg.get(key) for key in keys}

    def _student_images(self, teacher_images):
        """从同一增强视野生成 Student 分辨率输入。"""
        target_size = self.cfg["student_img_size"]
        if teacher_images.shape[-2:] == (target_size, target_size):
            return teacher_images
        return F.interpolate(
            teacher_images,
            size=(target_size, target_size),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )

    def _aligned_features(self, teacher_feats, student_feats):
        teacher_list = []
        student_list = []
        for reduction in self.kd_reductions:
            teacher_key = self.teacher_stage_info[reduction]["key"]
            student_key = self.student_stage_info[reduction]["key"]
            teacher_list.append(teacher_feats[teacher_key])
            student_list.append(student_feats[student_key])
        return teacher_list, student_list

    def _dkd_scale(self, epoch):
        """短训练周期内线性启用 DKD，epoch 从 1 开始。"""
        warmup_epochs = self.cfg.get("dkd_warmup_epochs", 4)
        if warmup_epochs <= 0:
            return 1.0
        return min(max(epoch, 0) / warmup_epochs, 1.0)

    def _feature_weight_scale(self, epoch):
        """动态特征损失权重调度。

        支持四种模式（cfg["feature_schedule"]）：
          - "constant"      : 始终 1.0
          - "warmup"        : 前 warmup_epochs 轮线性从 0 → 1
          - "decay"         : 最后 decay_epochs 轮线性从 1 → 0
          - "warmup_decay"  : warmup + decay 叠加
        """
        schedule = self.cfg.get("feature_schedule", "constant")
        if schedule == "constant":
            return 1.0

        total = self.cfg["kd_epochs"]
        scale = 1.0

        if "warmup" in schedule:
            wu = self.cfg.get("feature_warmup_epochs", 5)
            if wu > 0:
                scale = min(scale, max(epoch - 1, 0) / wu)

        if "decay" in schedule:
            de = self.cfg.get("feature_decay_epochs", 5)
            if de > 0:
                decay_start = total - de
                if epoch > decay_start:
                    decay_scale = max(0.0, (total - epoch) / de)
                    scale = min(scale, decay_scale)

        return scale

    def distillation_loss(
            self,
            student_logits,
            teacher_logits,
            labels,
            dkd_scale=1.0):
        """
        计算 CE + DKD logits 蒸馏损失。

        DKD 将目标类知识和非目标类关系知识解耦，避免标准 KL 中二者
        相互抑制。训练初期通过 dkd_scale 线性启用。

        Args:
            student_logits: Tensor (B, C)
            teacher_logits: Tensor (B, C)
            labels: Tensor (B,)

        Returns:
            Tensor: 蒸馏损失标量
        """
        hard_loss = F.cross_entropy(
            student_logits, labels,
            label_smoothing=self.cfg["label_smoothing"],
        )
        dkd_loss = decoupled_kd_loss(
            student_logits,
            teacher_logits,
            labels,
            temperature=self.cfg["dkd_temperature"],
            alpha=self.cfg["dkd_alpha"],
            beta=self.cfg["dkd_beta"],
        )
        return (
            self.cfg.get("dkd_ce_weight", 1.0) * hard_loss
            + dkd_scale * self.cfg.get("dkd_weight", 1.0) * dkd_loss
        )

    def feature_loss(self, student_feats, teacher_feats):
        """
        计算中间层特征对齐损失

        Args:
            student_feats: list[Tensor] — 学生中间层特征
            teacher_feats: list[Tensor] — 教师中间层特征

        Returns:
            Tensor: 特征 MSE 损失（取各 stage 均值）
        """
        if len(self.proj_layers) == 0:
            return torch.tensor(0.0, device=self.device)  # 无投影层时跳过特征蒸馏

        feat_loss = 0.0
        for s_feat, t_feat, proj in zip(student_feats, teacher_feats, self.proj_layers):
            projected = proj(s_feat)
            teacher_target = t_feat.detach()
            if teacher_target.shape[2:] != projected.shape[2:]:
                teacher_target = F.interpolate(
                    teacher_target,
                    size=projected.shape[2:],
                    mode="bilinear",
                    align_corners=False,
                )
            feat_loss += F.mse_loss(projected, teacher_target)
        return feat_loss / len(self.proj_layers)

    def train_step(self, images, labels, optimizer, epoch=1):
        """
        单步蒸馏训练（自适应 AMP：bfloat16 或 float16 + GradScaler）

        CE-only 模式（dkd_weight=0 且 kd_feature_weight=0）：跳过 Teacher forward，
        仅用 CE loss 训练 Student。Feature weight 通过 _feature_weight_scale 动态调度。

        Returns:
            tuple: (total_loss, kd_loss, feat_loss, preds, grad_norm)
        """
        images = images.to(self.device, non_blocking=True)
        labels = labels.to(self.device, non_blocking=True)
        student_images = self._student_images(images)
        if self.cfg.get("use_channels_last") and self.device.type == "cuda":
            images = images.to(memory_format=torch.channels_last)
            student_images = student_images.to(
                memory_format=torch.channels_last,
            )

        is_ce_only = (
            self.cfg.get("dkd_weight", 1.0) == 0.0
            and self.cfg.get("kd_feature_weight", 0.1) == 0.0
        )

        with autocast(
            self.device.type,
            dtype=self.amp_dtype,
            enabled=self.use_amp,
        ):
            if is_ce_only:
                # CE-only：不加载 Teacher，仅交叉熵
                student_logits = self.student(student_images)
                kd_loss = F.cross_entropy(
                    student_logits, labels,
                    label_smoothing=self.cfg["label_smoothing"],
                )
                feat_loss = torch.tensor(0.0, device=self.device)
                total_loss = kd_loss
            else:
                # 获取 Teacher 输出（无梯度）
                with torch.no_grad():
                    teacher_logits, teacher_feats = self.teacher(
                        images,
                        return_features=True,
                    )

                student_logits, student_feats = self.student(
                    student_images,
                    return_features=True,
                )
                teacher_feat_list, student_feat_list = self._aligned_features(
                    teacher_feats,
                    student_feats,
                )

                # 组合损失
                kd_loss = self.distillation_loss(
                    student_logits,
                    teacher_logits,
                    labels,
                    dkd_scale=self._dkd_scale(epoch),
                )
                feat_loss = self.feature_loss(student_feat_list, teacher_feat_list)

                # 动态 feature weight
                feat_weight = (
                    self.cfg["kd_feature_weight"]
                    * self._feature_weight_scale(epoch)
                )
                total_loss = kd_loss + feat_weight * feat_loss

        # 反向传播
        optimizer.zero_grad(set_to_none=True)
        if self.scaler:
            self.scaler.scale(total_loss).backward()
            self.scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self._optimizer_parameters,
                max_norm=self.cfg.get("grad_clip_max_norm", 1.0),
            )
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            total_loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self._optimizer_parameters,
                max_norm=self.cfg.get("grad_clip_max_norm", 1.0),
            )
            optimizer.step()

        preds = student_logits.detach().argmax(dim=1)
        return (
            total_loss.item(),
            kd_loss.item(),
            feat_loss.item(),
            preds,
            float(grad_norm.detach().cpu()),
        )

    def train(self, train_loader, val_loader, resume_path=None):
        """
        完整蒸馏训练循环

        每个 epoch 保存完整训练周期备份，每轮刷新 TensorBoard。
        训练侧记录增强样本指标，验证侧记录 raw 指标。
        最佳学生仅按 Val Macro F1 选择。

        Args:
            train_loader: DataLoader
            val_loader: DataLoader

        Returns:
            nn.Module: 蒸馏完成的学生模型（已加载最佳权重）
        """
        ckpt_dir = self.cfg.get("distill_ckpt_dir", "results/checkpoints/distill")
        os.makedirs(ckpt_dir, exist_ok=True)
        best_ckpt_path = self.cfg.get(
            "distilled_ckpt",
            "results/checkpoints/distill/student_distilled_best.pth",
        )

        # 优化器（student + projection layers）
        optimizer = optim.AdamW(
            self._optimizer_parameters,
            lr=self.cfg["kd_lr"],
            weight_decay=self.cfg.get("kd_weight_decay", 1e-4),
            fused=self.device.type == "cuda",
        )

        # DKD 预热轮数验证
        dkd_warmup = self.cfg.get("dkd_warmup_epochs", 4)
        if not 0 <= dkd_warmup <= self.cfg["kd_epochs"]:
            raise ValueError(
                "dkd_warmup_epochs 必须在 [0, kd_epochs] 内"
            )

        # 调度器：Linear warmup → CosineAnnealing
        warmup_epochs = self.cfg.get("kd_lr_warmup_epochs", 2)
        if not 0 <= warmup_epochs < self.cfg["kd_epochs"]:
            raise ValueError(
                "kd_lr_warmup_epochs 必须在 [0, kd_epochs) 内"
            )
        if warmup_epochs > 0:
            warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs)
            cosine = CosineAnnealingLR(optimizer, T_max=self.cfg["kd_epochs"] - warmup_epochs)
            scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])
        else:
            scheduler = CosineAnnealingLR(optimizer, T_max=self.cfg["kd_epochs"])

        best_f1 = 0.0
        best_student_state = None
        start_epoch = 0
        backup = None
        resume_path = resume_path or self.cfg.get("distill_resume_backup")
        if resume_path:
            backup = load_training_backup(
                resume_path,
                self.device,
                "distill_training",
            )
            if backup["class_names"] != list(self.class_names):
                raise RuntimeError(
                    "蒸馏训练周期备份类别顺序与当前数据不一致: "
                    f"backup={backup['class_names']}, "
                    f"current={list(self.class_names)}"
                )
            if backup.get("model_name") != self.cfg["student_model"]:
                raise RuntimeError(
                    "蒸馏训练周期备份学生架构不匹配: "
                    f"backup={backup.get('model_name')}, "
                    f"current={self.cfg['student_model']}"
                )
            if backup.get("num_classes") != self.cfg["num_classes"]:
                raise RuntimeError("蒸馏训练周期备份类别数与当前配置不一致")
            if backup.get("total_epochs") != self.cfg["kd_epochs"]:
                raise RuntimeError(
                    "蒸馏训练周期备份总轮数与当前配置不一致"
                )
            if backup.get("best_metric") != "val_macro_f1":
                raise RuntimeError(
                    "蒸馏训练周期备份的最佳指标口径与当前代码不一致"
                )
            if backup.get("training_config") != self._resume_config():
                raise RuntimeError(
                    "蒸馏训练周期备份的超参数与当前配置不一致"
                )

            unwrap_model(self.student).load_state_dict(
                backup["student_state"]
            )
            unwrap_model(self.teacher).load_state_dict(
                backup["teacher_state"]
            )
            self.proj_layers.load_state_dict(backup["projector_state"])
            optimizer.load_state_dict(backup["optimizer_state"])
            scheduler.load_state_dict(backup["scheduler_state"])

            scaler_state = backup.get("scaler_state")
            if scaler_state is not None:
                if self.scaler is None:
                    raise RuntimeError(
                        "备份包含 GradScaler 状态，但当前蒸馏未启用 GradScaler"
                    )
                self.scaler.load_state_dict(scaler_state)

            restore_random_state(backup.get("random_state"))
            restore_dataloader_state(
                backup.get("dataloader_state"),
                train_loader,
                val_loader,
            )
            start_epoch = int(backup["next_epoch_index"])
            best_f1 = float(backup["best_f1"])
            best_student_state = backup["best_student_state"]
            print(
                f"已恢复蒸馏训练周期备份: {resume_path} "
                f"(next_epoch={start_epoch + 1}, "
                f"best_f1={best_f1:.4f})"
            )

        log_dir = self.cfg.get("distill_log_dir", "results/tb_results/distill")
        logger = TrainLogger(
            log_dir=log_dir,
            use_tb=self.cfg["use_tb"],
            run_id=backup.get("log_run_id") if backup else None,
            purge_step=(start_epoch + 1) if backup else None,
        )

        for epoch in range(start_epoch, self.cfg["kd_epochs"]):
            global_epoch = epoch + 1
            dkd_scale = self._dkd_scale(global_epoch)

            # --- Train ---
            self.student.train()
            self.proj_layers.train()
            train_total_sum = 0.0
            train_kd_sum = 0.0
            train_feature_sum = 0.0
            train_samples = 0
            grad_norm_sum = 0.0
            grad_norm_max = 0.0
            grad_norm_steps = 0
            epoch_lr = optimizer.param_groups[0]["lr"]

            log_interval = self.cfg.get("log_interval", 1)
            pbar = tqdm(
                train_loader,
                desc=f"KD Epoch {global_epoch}/{self.cfg['kd_epochs']}",
                miniters=log_interval,
                maxinterval=self.cfg.get(
                    "progress_max_interval",
                    float("inf"),
                ),
            )
            for batch_idx, (images, labels) in enumerate(pbar):
                total, kd, feat, _preds, grad_norm = self.train_step(
                    images,
                    labels,
                    optimizer,
                    epoch=global_epoch,
                )
                batch_size = labels.size(0)
                train_total_sum += total * batch_size
                train_kd_sum += kd * batch_size
                train_feature_sum += feat * batch_size
                train_samples += batch_size

                grad_norm_sum += grad_norm
                if not np.isfinite(grad_norm):
                    grad_norm_max = grad_norm
                elif np.isfinite(grad_norm_max):
                    grad_norm_max = max(grad_norm_max, grad_norm)
                grad_norm_steps += 1

                if batch_idx % log_interval == 0:
                    pbar.set_postfix({
                        "total": f"{total:.4f}",
                        "kd": f"{kd:.4f}",
                        "feat": f"{feat:.4f}",
                        "grad": f"{grad_norm:.3f}",
                    })

            scheduler.step()

            # --- Validate ---
            val_metrics = self.evaluate(val_loader, epoch=global_epoch)
            train_total = train_total_sum / train_samples
            train_kd = train_kd_sum / train_samples
            train_feature = train_feature_sum / train_samples
            avg_grad_norm = grad_norm_sum / grad_norm_steps

            cloudy_precision = val_metrics["per_class_precision"].get(
                "cloudy",
                0.0,
            )
            cloudy_recall = val_metrics["per_class_recall"].get(
                "cloudy",
                0.0,
            )
            confusion_rates = {
                source_name: confusion_rate(
                    val_metrics,
                    source_name,
                    "cloudy",
                    self.class_names,
                )
                for source_name in ("sunny", "rainy", "foggy")
            }

            print(
                f"KD Epoch {global_epoch}: "
                f"Train Objective={train_total:.4f} | "
                f"DKD+CE={train_kd:.4f} | "
                f"DKD Scale={dkd_scale:.2f} | "
                f"Feature={train_feature:.4f} | "
                f"LR={epoch_lr:.3e} | "
                f"GradNorm={avg_grad_norm:.3f}/{grad_norm_max:.3f}"
            )
            print(
                f"  Val: Objective={val_metrics['objective_loss']:.4f} | "
                f"DKD+CE={val_metrics['kd_loss']:.4f} | "
                f"Feature={val_metrics['feature_loss']:.4f} | "
                f"F1={val_metrics['f1_macro']:.4f} | "
                f"Acc={val_metrics['accuracy']:.2f}%"
            )
            print(
                f"  Cloudy: P={cloudy_precision:.4f} | "
                f"R={cloudy_recall:.4f} | "
                f"F1={val_metrics['per_class_f1'].get('cloudy', 0.0):.4f} | "
                f"->cloudy sunny={confusion_rates['sunny']:.2%}, "
                f"rainy={confusion_rates['rainy']:.2%}, "
                f"foggy={confusion_rates['foggy']:.2%}"
            )

            feat_w_scale = self._feature_weight_scale(global_epoch)
            logger.log_metrics("train", {
                "Objective_Loss": train_total,
                "DKD_CE_Loss": train_kd,
                "DKD_Scale": dkd_scale,
                "Feature_Loss": train_feature,
                "Feature_Weight_Scale": feat_w_scale,
                "Learning_Rate": epoch_lr,
                "Grad_Norm_Mean": avg_grad_norm,
                "Grad_Norm_Max": grad_norm_max,
            }, global_epoch)

            raw_log_metrics = {
                "Objective_Loss": val_metrics["objective_loss"],
                "DKD_CE_Loss": val_metrics["kd_loss"],
                "Feature_Loss": val_metrics["feature_loss"],
                "F1_Macro": val_metrics["f1_macro"],
                "Acc": val_metrics["accuracy"],
                "Cloudy_Precision": cloudy_precision,
                "Cloudy_Recall": cloudy_recall,
            }
            for cls_name, cls_f1 in val_metrics["per_class_f1"].items():
                raw_log_metrics[f"F1_{cls_name}"] = cls_f1
            logger.log_metrics("val", raw_log_metrics, global_epoch)

            logger.log_metrics("val_confusion", {
                "Sunny_to_Cloudy_Rate": confusion_rates["sunny"],
                "Rainy_to_Cloudy_Rate": confusion_rates["rainy"],
                "Foggy_to_Cloudy_Rate": confusion_rates["foggy"],
            }, global_epoch)
            logger.flush()

            # 保存最佳
            val_f1 = val_metrics["f1_macro"]
            if val_f1 > best_f1:
                best_f1 = val_f1
                best_student_state = {
                    name: value.detach().cpu().clone()
                    for name, value in unwrap_model(
                        self.student
                    ).state_dict().items()
                }
                atomic_torch_save(
                    best_student_state,
                    best_ckpt_path,
                )
                print(
                    "  Best distilled student saved! "
                    f"F1={best_f1:.4f}"
                )

            # 轻量续训备份（每 N 轮 + 最后一轮）
            interval = self.cfg.get("training_backup_interval", 5)
            if epoch % interval == 0 or epoch == self.cfg["kd_epochs"] - 1:
                backup_path = os.path.join(
                    ckpt_dir,
                    f"distill_backup_epoch_{epoch:02d}.pth",
                )
                atomic_torch_save({
                    "backup_version": TRAINING_BACKUP_VERSION,
                    "kind": "distill_training",
                    "completed_epoch": global_epoch,
                    "next_epoch_index": global_epoch,
                    "best_f1": best_f1,
                    "best_metric": "val_macro_f1",
                    "best_student_state": best_student_state,
                    "class_names": list(self.class_names),
                    "model_name": self.cfg["student_model"],
                    "num_classes": self.cfg["num_classes"],
                    "total_epochs": self.cfg["kd_epochs"],
                    "training_config": self._resume_config(),
                    "student_state": unwrap_model(self.student).state_dict(),
                    "projector_state": self.proj_layers.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "log_run_id": logger.run_id,
                }, backup_path)
                prune_training_backups(
                    ckpt_dir,
                    "distill_backup_epoch_",
                    self.cfg.get("training_backup_keep", 3),
                )
            prune_training_backups(
                ckpt_dir,
                "distill_backup_epoch_",
                self.cfg.get("training_backup_keep", 3),
            )
            print(f"  训练周期备份: {backup_path}")

        logger.close()

        # 加载最佳权重
        if best_student_state is None:
            raise RuntimeError("蒸馏训练结束但未产生最佳学生权重")
        s = unwrap_model(self.student)
        s.load_state_dict(best_student_state)
        return self.student

    @torch.no_grad()
    def evaluate(self, loader, epoch=None):
        """一次师生前向返回 raw 指标与 raw 蒸馏损失。GPU 侧累计混淆矩阵。

        CE-only 模式：跳过 Teacher，仅 CE loss。
        """
        self.teacher.eval()
        self.student.eval()
        self.proj_layers.eval()
        num_classes = len(self.class_names)
        raw_confusion = torch.zeros(
            (num_classes, num_classes),
            device=self.device,
            dtype=torch.float64,
        )
        total_loss_sum = 0.0
        kd_loss_sum = 0.0
        feature_loss_sum = 0.0
        total_samples = 0

        is_ce_only = (
            self.cfg.get("dkd_weight", 1.0) == 0.0
            and self.cfg.get("kd_feature_weight", 0.1) == 0.0
        )

        # 动态 feature weight（与 train_step 口径一致）
        _epoch = epoch or self.cfg["kd_epochs"]
        feat_weight = (
            self.cfg["kd_feature_weight"]
            * self._feature_weight_scale(_epoch)
        )

        for images, labels in loader:
            images = images.to(self.device, non_blocking=True)
            student_images = self._student_images(images)
            if self.cfg.get("use_channels_last") and self.device.type == "cuda":
                images = images.to(memory_format=torch.channels_last)
                student_images = student_images.to(
                    memory_format=torch.channels_last,
                )
            labels_device = labels.to(self.device, non_blocking=True)
            with autocast(
                self.device.type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                if is_ce_only:
                    student_logits = self.student(student_images)
                    kd_loss = F.cross_entropy(
                        student_logits, labels_device,
                        label_smoothing=self.cfg["label_smoothing"],
                    )
                    feat_loss = torch.tensor(0.0, device=self.device)
                    total_loss = kd_loss
                else:
                    teacher_logits, teacher_feats = self.teacher(
                        images,
                        return_features=True,
                    )
                    student_logits, student_feats = self.student(
                        student_images,
                        return_features=True,
                    )
                    teacher_feat_list, student_feat_list = self._aligned_features(
                        teacher_feats,
                        student_feats,
                    )
                    kd_loss = self.distillation_loss(
                        student_logits,
                        teacher_logits,
                        labels_device,
                    )
                    feat_loss = self.feature_loss(
                        student_feat_list,
                        teacher_feat_list,
                    )
                    total_loss = kd_loss + feat_weight * feat_loss

            batch_size = labels_device.size(0)
            total_loss_sum += total_loss.item() * batch_size
            kd_loss_sum += kd_loss.item() * batch_size
            feature_loss_sum += feat_loss.item() * batch_size
            total_samples += batch_size

            preds = student_logits.argmax(dim=1)
            indices = labels_device * num_classes + preds
            raw_confusion += torch.bincount(
                indices, minlength=num_classes * num_classes,
            ).view(num_classes, num_classes)

        raw_metrics = metrics_from_confusion(
            raw_confusion.cpu().numpy(),
            self.class_names,
        )
        raw_metrics.update({
            "objective_loss": total_loss_sum / total_samples,
            "kd_loss": kd_loss_sum / total_samples,
            "feature_loss": feature_loss_sum / total_samples,
        })
        return raw_metrics
