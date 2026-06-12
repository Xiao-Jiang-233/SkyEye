# ============ models/distill_wrapper.py ============
"""
知识蒸馏训练器

支持两种蒸馏模式：
1. 软标签蒸馏：KL(soft_student, soft_teacher) × T²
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
from tqdm import tqdm

from config import CONFIG
from utils.checkpoint import (
    TRAINING_BACKUP_VERSION,
    atomic_torch_save,
    capture_dataloader_state,
    capture_random_state,
    load_training_backup,
    prune_training_backups,
    restore_dataloader_state,
    restore_random_state,
    unwrap_model,
)
from utils.logger import TrainLogger
from utils.logit_bias import build_logit_bias
from utils.metrics import confusion_rate, metrics_from_confusion


class FeatureProjector(nn.Module):
    """
    1×1 卷积投影层：将 Student 的特征通道数映射到 Teacher 的通道数
    用于中间层特征对齐
    """

    def __init__(self, student_channels, teacher_channels):
        super().__init__()
        self.proj = nn.Conv2d(student_channels, teacher_channels, kernel_size=1)

    def forward(self, student_feat, teacher_shape):
        # 空间对齐
        if student_feat.shape[2:] != teacher_shape[2:]:
            student_feat = F.adaptive_avg_pool2d(
                student_feat, output_size=teacher_shape[2:]
            )
        return self.proj(student_feat)


class DistillationTrainer:
    """
    知识蒸馏训练器

    组合损失 = α × KL(soft_S, soft_T) × T² + (1-α) × CE(S, labels) + β × MSE(feat_S, feat_T)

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

        # 获取中间层通道信息（兼容 DataParallel 包装）
        teacher_model = teacher.module if isinstance(teacher, nn.DataParallel) else teacher
        student_model = student.module if isinstance(student, nn.DataParallel) else student
        self.teacher_channels = teacher_model.get_stage_channels()
        self.student_channels = student_model.get_stage_channels()
        self.kd_indices = self._get_kd_indices()

        # 选择关键 stage 用于特征蒸馏（取最后 N 个 stage）
        n_stages = min(len(self.teacher_channels), len(self.student_channels))
        self.proj_layers = nn.ModuleList([
            FeatureProjector(
                self.student_channels[-(n_stages - i)],
                self.teacher_channels[-(n_stages - i)],
            ).to(device)
            for i in range(n_stages)
        ])
        self._optimizer_parameters = (
            list(self.student.parameters())
            + list(self.proj_layers.parameters())
        )

        print(f"Feature KD stages: {n_stages}")
        print(f"KD block indices: {self.kd_indices}")
        print(f"Teacher channels: {self.teacher_channels}")
        print(f"Student channels: {self.student_channels}")

    def _resume_config(self):
        """影响蒸馏优化轨迹、恢复时必须一致的配置。"""
        keys = (
            "kd_temperature",
            "kd_alpha",
            "kd_feature_weight",
            "kd_lr",
            "kd_epochs",
            "warmup_epochs",
            "label_smoothing",
            "fp16",
            "amp_dtype",
            "use_grad_scaler",
        )
        return {key: self.cfg.get(key) for key in keys}

    def _get_kd_indices(self):
        """从 timm feature_info 解析 KD 使用的 block 索引，用于对齐 hook 特征。

        timm feature_info 中 module 字段格式为 'blocks.N'，从中提取 N 作为索引。
        B4 features_only=False 时 entries 无 'index' 字段，需从 module 字符串解析。
        """
        info = getattr(self.teacher.backbone, 'feature_info', None)
        if info is None:
            return list(range(len(self.teacher_channels)))
        if hasattr(info, 'info'):
            info = info.info

        indices = []
        for i, entry in enumerate(info):
            # 优先使用显式 index 字段
            if 'index' in entry:
                indices.append(entry['index'])
            elif 'module' in entry:
                # 从 'blocks.N' 解析 N
                parts = entry['module'].split('.')
                try:
                    indices.append(int(parts[-1]))
                except (ValueError, IndexError):
                    indices.append(i)
            else:
                indices.append(i)

        n = min(len(self.teacher_channels), len(self.student_channels))
        return indices[-n:]

    def distillation_loss(self, student_logits, teacher_logits, labels):
        """
        计算蒸馏损失

        KL 散度软标签损失 + 交叉熵硬标签损失

        Args:
            student_logits: Tensor (B, C)
            teacher_logits: Tensor (B, C)
            labels: Tensor (B,)

        Returns:
            Tensor: 蒸馏损失标量
        """
        T = self.cfg["kd_temperature"]
        alpha = self.cfg["kd_alpha"]

        # KL 散度软标签损失（T² 缩放保证梯度量级与 CE 一致）
        soft_loss = F.kl_div(
            F.log_softmax(student_logits / T, dim=1),
            F.softmax(teacher_logits / T, dim=1),
            reduction='batchmean',
        ) * (T * T)

        # 交叉熵硬标签损失
        hard_loss = F.cross_entropy(
            student_logits, labels,
            label_smoothing=self.cfg["label_smoothing"],
        )

        return alpha * soft_loss + (1 - alpha) * hard_loss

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
            projected = proj(s_feat, t_feat.shape)
            feat_loss += F.mse_loss(projected, t_feat.detach())
        return feat_loss / len(self.proj_layers)

    def train_step(self, images, labels, optimizer):
        """
        单步蒸馏训练（自适应 AMP：bfloat16 或 float16 + GradScaler）

        Returns:
            tuple: (total_loss, kd_loss, feat_loss, preds, grad_norm)
        """
        images, labels = images.to(self.device), labels.to(self.device)
        # channels_last (NHWC): 减少 tensor core 访存，+10-20% 吞吐
        if self.cfg.get("use_channels_last") and self.device.type == "cuda":
            images = images.to(memory_format=torch.channels_last)

        # 获取 Teacher 输出（无梯度）
        with torch.no_grad():
            teacher_logits, teacher_feats = self.teacher(images, return_features=True)

        # 获取 Student 输出
        with autocast(
            self.device.type,
            dtype=self.amp_dtype,
            enabled=self.use_amp,
        ):
            student_logits, student_feats = self.student(images, return_features=True)

            # 按 feature_info 索引选取特征（跳过通道重复的 block）
            all_teacher = list(teacher_feats.values())
            all_student = list(student_feats.values())
            teacher_feat_list = [all_teacher[i] for i in self.kd_indices]
            student_feat_list = [all_student[i] for i in self.kd_indices]

            # 组合损失
            kd_loss = self.distillation_loss(student_logits, teacher_logits, labels)
            feat_loss = self.feature_loss(student_feat_list, teacher_feat_list)
            total_loss = kd_loss + self.cfg["kd_feature_weight"] * feat_loss

        # 反向传播
        optimizer.zero_grad()
        if self.scaler:
            self.scaler.scale(total_loss).backward()
            self.scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self._optimizer_parameters,
                max_norm=1.0,
            )
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            total_loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self._optimizer_parameters,
                max_norm=1.0,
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
        训练侧记录增强样本指标，验证侧同时记录 raw/biased 指标。
        最佳学生仅按 Val Raw Macro F1 选择。

        Args:
            train_loader: DataLoader
            val_loader: DataLoader

        Returns:
            nn.Module: 蒸馏完成的学生模型（已加载最佳权重）
        """
        ckpt_dir = self.cfg.get("distill_ckpt_dir", "results/checkpoints/distill")
        os.makedirs(ckpt_dir, exist_ok=True)

        # 优化器（student + projection layers）
        optimizer = optim.AdamW(
            self._optimizer_parameters,
            lr=self.cfg["kd_lr"],
            weight_decay=1e-4,
        )

        # 调度器：Linear warmup → CosineAnnealing
        warmup_epochs = self.cfg.get("warmup_epochs", 2)
        if warmup_epochs > 0:
            warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs)
            cosine = CosineAnnealingLR(optimizer, T_max=self.cfg["kd_epochs"] - warmup_epochs)
            scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])
        else:
            scheduler = CosineAnnealingLR(optimizer, T_max=self.cfg["kd_epochs"])

        best_raw_f1 = 0.0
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
            if backup.get("best_metric") != "val_raw_macro_f1":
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
            best_raw_f1 = float(backup["best_f1"])
            best_student_state = backup["best_student_state"]
            print(
                f"已恢复蒸馏训练周期备份: {resume_path} "
                f"(next_epoch={start_epoch + 1}, "
                f"best_raw_f1={best_raw_f1:.4f})"
            )

        logger = TrainLogger(
            log_dir="results/tb_results/distill",
            use_tb=self.cfg["use_tb"],
            run_id=backup.get("log_run_id") if backup else None,
            purge_step=(start_epoch + 1) if backup else None,
        )

        for epoch in range(start_epoch, self.cfg["kd_epochs"]):
            global_epoch = epoch + 1

            # --- Train ---
            self.student.train()
            self.proj_layers.train()
            train_total_sum = 0.0
            train_kd_sum = 0.0
            train_feature_sum = 0.0
            train_samples = 0
            train_confusion = np.zeros(
                (len(self.class_names), len(self.class_names)),
                dtype=np.float64,
            )
            grad_norm_sum = 0.0
            grad_norm_max = 0.0
            grad_norm_steps = 0
            epoch_lr = optimizer.param_groups[0]["lr"]

            pbar = tqdm(train_loader, desc=f"KD Epoch {global_epoch}/{self.cfg['kd_epochs']}")
            for images, labels in pbar:
                total, kd, feat, preds, grad_norm = self.train_step(
                    images,
                    labels,
                    optimizer,
                )
                batch_size = labels.size(0)
                train_total_sum += total * batch_size
                train_kd_sum += kd * batch_size
                train_feature_sum += feat * batch_size
                train_samples += batch_size

                labels_numpy = labels.numpy()
                preds_numpy = preds.cpu().numpy()
                np.add.at(
                    train_confusion,
                    (labels_numpy, preds_numpy),
                    1,
                )
                grad_norm_sum += grad_norm
                if not np.isfinite(grad_norm):
                    grad_norm_max = grad_norm
                elif np.isfinite(grad_norm_max):
                    grad_norm_max = max(grad_norm_max, grad_norm)
                grad_norm_steps += 1

                pbar.set_postfix({
                    "total": f"{total:.4f}",
                    "kd": f"{kd:.4f}",
                    "feat": f"{feat:.4f}",
                    "grad": f"{grad_norm:.3f}",
                })

            scheduler.step()

            # --- Validate ---
            val_metrics = self.evaluate(val_loader)
            train_metrics = metrics_from_confusion(
                train_confusion,
                self.class_names,
            )
            train_total = train_total_sum / train_samples
            train_kd = train_kd_sum / train_samples
            train_feature = train_feature_sum / train_samples
            avg_grad_norm = grad_norm_sum / grad_norm_steps

            raw_metrics = val_metrics["raw"]
            biased_metrics = val_metrics["biased"]
            cloudy_precision = raw_metrics["per_class_precision"].get(
                "cloudy",
                0.0,
            )
            cloudy_recall = raw_metrics["per_class_recall"].get(
                "cloudy",
                0.0,
            )
            confusion_rates = {
                source_name: confusion_rate(
                    raw_metrics,
                    source_name,
                    "cloudy",
                    self.class_names,
                )
                for source_name in ("sunny", "rainy", "foggy")
            }

            print(
                f"KD Epoch {global_epoch}: "
                f"Train Objective={train_total:.4f} | "
                f"KD={train_kd:.4f} | Feature={train_feature:.4f} | "
                f"Augmented F1={train_metrics['f1_macro']:.4f} | "
                f"LR={epoch_lr:.3e} | "
                f"GradNorm={avg_grad_norm:.3f}/{grad_norm_max:.3f}"
            )
            print(
                f"  Val Raw: Objective={raw_metrics['objective_loss']:.4f} | "
                f"KD={raw_metrics['kd_loss']:.4f} | "
                f"Feature={raw_metrics['feature_loss']:.4f} | "
                f"F1={raw_metrics['f1_macro']:.4f} | "
                f"Acc={raw_metrics['accuracy']:.2f}% | "
                f"Biased F1={biased_metrics['f1_macro']:.4f} | "
                f"Acc={biased_metrics['accuracy']:.2f}%"
            )
            print(
                f"  Cloudy Raw: P={cloudy_precision:.4f} | "
                f"R={cloudy_recall:.4f} | "
                f"F1={raw_metrics['per_class_f1'].get('cloudy', 0.0):.4f} | "
                f"->cloudy sunny={confusion_rates['sunny']:.2%}, "
                f"rainy={confusion_rates['rainy']:.2%}, "
                f"foggy={confusion_rates['foggy']:.2%}"
            )

            logger.log_metrics("train", {
                "Objective_Loss": train_total,
                "KD_Loss": train_kd,
                "Feature_Loss": train_feature,
                "Augmented_F1_Macro": train_metrics["f1_macro"],
                "Learning_Rate": epoch_lr,
                "Grad_Norm_Mean": avg_grad_norm,
                "Grad_Norm_Max": grad_norm_max,
            }, global_epoch)

            raw_log_metrics = {
                "Objective_Loss": raw_metrics["objective_loss"],
                "KD_Loss": raw_metrics["kd_loss"],
                "Feature_Loss": raw_metrics["feature_loss"],
                "F1_Macro": raw_metrics["f1_macro"],
                "Acc": raw_metrics["accuracy"],
                "Cloudy_Precision": cloudy_precision,
                "Cloudy_Recall": cloudy_recall,
            }
            for cls_name, cls_f1 in raw_metrics["per_class_f1"].items():
                raw_log_metrics[f"F1_{cls_name}"] = cls_f1
            logger.log_metrics("val_raw", raw_log_metrics, global_epoch)

            biased_log_metrics = {
                "F1_Macro": biased_metrics["f1_macro"],
                "Acc": biased_metrics["accuracy"],
            }
            for cls_name, cls_f1 in biased_metrics["per_class_f1"].items():
                biased_log_metrics[f"F1_{cls_name}"] = cls_f1
            logger.log_metrics(
                "val_biased",
                biased_log_metrics,
                global_epoch,
            )
            logger.log_metrics("val_confusion_raw", {
                "Sunny_to_Cloudy_Rate": confusion_rates["sunny"],
                "Rainy_to_Cloudy_Rate": confusion_rates["rainy"],
                "Foggy_to_Cloudy_Rate": confusion_rates["foggy"],
            }, global_epoch)
            logger.flush()

            # 保存最佳
            raw_val_f1 = raw_metrics["f1_macro"]
            if raw_val_f1 > best_raw_f1:
                best_raw_f1 = raw_val_f1
                best_student_state = {
                    name: value.detach().cpu().clone()
                    for name, value in unwrap_model(
                        self.student
                    ).state_dict().items()
                }
                atomic_torch_save(
                    best_student_state,
                    self.cfg["distilled_ckpt"],
                )
                print(
                    "  Best distilled student saved! "
                    f"Raw F1={best_raw_f1:.4f}"
                )

            # 完整训练周期备份
            backup_path = os.path.join(
                ckpt_dir,
                f"distill_backup_epoch_{global_epoch:02d}.pth",
            )
            atomic_torch_save({
                "backup_version": TRAINING_BACKUP_VERSION,
                "kind": "distill_training",
                "completed_epoch": global_epoch,
                "next_epoch_index": global_epoch,
                "best_f1": best_raw_f1,
                "best_metric": "val_raw_macro_f1",
                "best_student_state": best_student_state,
                "class_names": list(self.class_names),
                "model_name": self.cfg["student_model"],
                "num_classes": self.cfg["num_classes"],
                "total_epochs": self.cfg["kd_epochs"],
                "training_config": self._resume_config(),
                "student_state": unwrap_model(self.student).state_dict(),
                "teacher_state": unwrap_model(self.teacher).state_dict(),
                "projector_state": self.proj_layers.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": (
                    self.scaler.state_dict()
                    if self.scaler is not None
                    else None
                ),
                "random_state": capture_random_state(),
                "dataloader_state": capture_dataloader_state(
                    train_loader,
                    val_loader,
                ),
                "log_run_id": logger.run_id,
            }, backup_path)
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
    def evaluate(self, loader):
        """一次师生前向返回 raw/biased 指标与 raw 蒸馏损失。"""
        self.teacher.eval()
        self.student.eval()
        self.proj_layers.eval()
        logit_bias = build_logit_bias(
            self.class_names,
            self.cfg,
            "student",
            device=self.device,
        )
        num_classes = len(self.class_names)
        raw_confusion = np.zeros(
            (num_classes, num_classes),
            dtype=np.float64,
        )
        biased_confusion = np.zeros_like(raw_confusion)
        total_loss_sum = 0.0
        kd_loss_sum = 0.0
        feature_loss_sum = 0.0
        total_samples = 0

        for images, labels in loader:
            images = images.to(self.device)
            # channels_last (NHWC): 与训练时保持一致的 tensor core 路径
            if self.cfg.get("use_channels_last") and self.device.type == "cuda":
                images = images.to(memory_format=torch.channels_last)
            labels_device = labels.to(self.device)
            teacher_logits, teacher_feats = self.teacher(
                images,
                return_features=True,
            )

            with autocast(
                self.device.type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                student_logits, student_feats = self.student(
                    images,
                    return_features=True,
                )
                all_teacher = list(teacher_feats.values())
                all_student = list(student_feats.values())
                teacher_feat_list = [
                    all_teacher[i]
                    for i in self.kd_indices
                ]
                student_feat_list = [
                    all_student[i]
                    for i in self.kd_indices
                ]
                kd_loss = self.distillation_loss(
                    student_logits,
                    teacher_logits,
                    labels_device,
                )
                feat_loss = self.feature_loss(
                    student_feat_list,
                    teacher_feat_list,
                )
                total_loss = (
                    kd_loss
                    + self.cfg["kd_feature_weight"] * feat_loss
                )

            batch_size = labels_device.size(0)
            total_loss_sum += total_loss.item() * batch_size
            kd_loss_sum += kd_loss.item() * batch_size
            feature_loss_sum += feat_loss.item() * batch_size
            total_samples += batch_size

            raw_preds = student_logits.argmax(dim=1).cpu().numpy()
            biased_preds = (
                student_logits - logit_bias.unsqueeze(0)
            ).argmax(dim=1).cpu().numpy()
            labels_numpy = labels.numpy()
            np.add.at(raw_confusion, (labels_numpy, raw_preds), 1)
            np.add.at(
                biased_confusion,
                (labels_numpy, biased_preds),
                1,
            )

        raw_metrics = metrics_from_confusion(
            raw_confusion,
            self.class_names,
        )
        biased_metrics = metrics_from_confusion(
            biased_confusion,
            self.class_names,
        )
        raw_metrics.update({
            "objective_loss": total_loss_sum / total_samples,
            "kd_loss": kd_loss_sum / total_samples,
            "feature_loss": feature_loss_sum / total_samples,
        })
        return {
            "raw": raw_metrics,
            "biased": biased_metrics,
        }
