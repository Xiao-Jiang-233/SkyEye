# ============ training/distill_student.py ============
"""
知识蒸馏与学生纯 CE 微调入口脚本

流程：加载 Teacher → DKD + Feature 蒸馏 → 最佳学生纯 CE 微调
输出：results/checkpoints/distill/student_distilled_best.pth（蒸馏）
      results/student_best.pth（蒸馏与 CE 微调全局最佳）
"""
import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from config import CONFIG
from models.weather_efficientnet import WeatherEfficientNet
from models.distill_wrapper import DistillationTrainer
from data.dataset import create_dataloaders
from training.train_teacher import evaluate
from utils.checkpoint import atomic_torch_save, seed_everything, unwrap_model
from utils.logger import TrainLogger


def _cpu_state_dict(model):
    """复制可独立保存的 CPU 权重，避免后续训练原地修改最佳状态。"""
    return {
        name: value.detach().cpu().clone()
        for name, value in unwrap_model(model).state_dict().items()
    }


def fine_tune_student_ce(
    student,
    train_loader,
    val_loader,
    device,
    class_names,
    cfg=None,
):
    """从最佳蒸馏权重开始纯 CE 微调，仅在 Macro F1 提升时覆盖正式权重。"""
    cfg = cfg or CONFIG
    epochs = int(cfg.get("student_ce_finetune_epochs", 5))
    if epochs <= 0:
        return student

    distilled_checkpoint_path = cfg["distilled_ckpt"]
    final_checkpoint_path = cfg.get(
        "student_ckpt",
        "results/student_best.pth",
    )
    if not os.path.isfile(distilled_checkpoint_path):
        raise FileNotFoundError(
            f"最佳蒸馏学生不存在: {distilled_checkpoint_path}"
        )

    model = unwrap_model(student)
    model.load_state_dict(torch.load(
        distilled_checkpoint_path,
        map_location=device,
        weights_only=True,
    ))

    criterion = nn.CrossEntropyLoss(label_smoothing=0.0).to(device)
    lr = float(cfg.get("student_ce_finetune_lr", 1e-5))
    optimizer = optim.AdamW(
        student.parameters(),
        lr=lr,
        weight_decay=float(cfg.get("kd_weight_decay", 1e-4)),
    )
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=lr * 0.1,
    )

    use_amp = bool(cfg.get("fp16", False) and device.type == "cuda")
    amp_dtype_name = cfg.get("amp_dtype") or "float16"
    amp_dtype = getattr(torch, amp_dtype_name) if use_amp else None
    use_scaler = bool(cfg.get("use_grad_scaler", False) and use_amp)
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None
    parameters = [p for p in student.parameters() if p.requires_grad]

    baseline = evaluate(
        student,
        val_loader,
        device,
        class_names,
        criterion=criterion,
        cfg=cfg,
    )
    best_f1 = float(baseline["f1_macro"])
    best_state = _cpu_state_dict(student)
    best_stage = "distillation"
    atomic_torch_save(best_state, final_checkpoint_path)
    print(
        f"CE fine-tune baseline: F1={best_f1:.4f} | "
        f"Acc={baseline['accuracy']:.2f}%"
    )

    logger = TrainLogger(
        log_dir=cfg.get(
            "student_ce_log_dir",
            "results/tb_results/student_ce_finetune",
        ),
        use_tb=cfg.get("use_tb", False),
    )
    try:
        for epoch in range(1, epochs + 1):
            student.train()
            train_loss_sum = 0.0
            train_samples = 0
            grad_norm_sum = 0.0
            grad_norm_max = 0.0
            epoch_lr = optimizer.param_groups[0]["lr"]
            pbar = tqdm(
                train_loader,
                desc=f"CE Fine-tune {epoch}/{epochs}",
                miniters=cfg.get("log_interval", 1),
                maxinterval=cfg.get("progress_max_interval", float("inf")),
            )

            for images, labels in pbar:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                if cfg.get("use_channels_last") and device.type == "cuda":
                    images = images.to(memory_format=torch.channels_last)

                optimizer.zero_grad(set_to_none=True)
                with autocast(
                    device.type,
                    dtype=amp_dtype,
                    enabled=use_amp,
                ):
                    logits = student(images)
                    loss = criterion(logits, labels)

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        parameters,
                        max_norm=cfg.get("grad_clip_max_norm", 1.0),
                    )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        parameters,
                        max_norm=cfg.get("grad_clip_max_norm", 1.0),
                    )
                    optimizer.step()

                batch_size = labels.size(0)
                train_loss_sum += loss.item() * batch_size
                train_samples += batch_size
                grad_norm_value = float(grad_norm.detach().cpu())
                grad_norm_sum += grad_norm_value
                grad_norm_max = max(grad_norm_max, grad_norm_value)

            val_metrics = evaluate(
                student,
                val_loader,
                device,
                class_names,
                criterion=criterion,
                cfg=cfg,
            )
            scheduler.step()

            train_loss = train_loss_sum / train_samples
            avg_grad_norm = grad_norm_sum / len(train_loader)
            val_f1 = float(val_metrics["f1_macro"])
            print(
                f"CE Fine-tune {epoch}/{epochs}: "
                f"Train Loss={train_loss:.4f} | "
                f"Val Loss={val_metrics['objective_loss']:.4f} | "
                f"F1={val_f1:.4f} | "
                f"Acc={val_metrics['accuracy']:.2f}% | "
                f"LR={epoch_lr:.3e}"
            )

            logger.log_metrics("train", {
                "CE_Loss": train_loss,
                "Learning_Rate": epoch_lr,
                "Grad_Norm_Mean": avg_grad_norm,
                "Grad_Norm_Max": grad_norm_max,
            }, epoch)
            logger.log_metrics("val", {
                "CE_Loss": val_metrics["objective_loss"],
                "F1_Macro": val_f1,
                "Acc": val_metrics["accuracy"],
            }, epoch)
            logger.flush()

            if val_f1 > best_f1:
                best_f1 = val_f1
                best_state = _cpu_state_dict(student)
                best_stage = f"ce_finetune_epoch_{epoch}"
                atomic_torch_save(best_state, final_checkpoint_path)
                print(f"  Best student updated! F1={best_f1:.4f}")
    finally:
        logger.close()

    model.load_state_dict(best_state)
    print(
        f"CE fine-tune complete. Best F1={best_f1:.4f} "
        f"from {best_stage}. Final model: {final_checkpoint_path}"
    )
    return student


def train_student(resume_path=None):
    """执行知识蒸馏，并从最佳蒸馏权重继续 5 轮纯 CE 微调。"""
    cfg = CONFIG
    device = torch.device(cfg["device"])
    resume_path = resume_path or cfg.get("distill_resume_backup")
    print(f"Using device: {device}")
    if resume_path is None:
        seed_everything(cfg["seed"])

    # 1) 加载训练好的教师模型
    print(f"Loading teacher: {cfg['teacher_model']} ...")
    teacher = WeatherEfficientNet(
        model_name=cfg["teacher_model"],
        num_classes=cfg["num_classes"],
        pretrained=False,  # 使用自己训练的权重
    ).to(device)
    if cfg.get("use_channels_last") and device.type == "cuda":
        teacher = teacher.to(memory_format=torch.channels_last)
    if resume_path is None:
        if not os.path.isfile(cfg["teacher_ckpt"]):
            raise FileNotFoundError(
                f"教师模型不存在: {cfg['teacher_ckpt']}，请先完成教师训练"
            )
        teacher.load_state_dict(torch.load(
            cfg["teacher_ckpt"],
            map_location=device,
            weights_only=True,
        ))
    else:
        print("Teacher weights will be restored from the training backup.")
    teacher.eval()
    print("Teacher model ready and frozen.")

    # 2) 创建学生模型
    print(f"Creating student: {cfg['student_model']} ...")
    student = WeatherEfficientNet(
        model_name=cfg["student_model"],
        num_classes=cfg["num_classes"],
        pretrained=(resume_path is None),
    ).to(device)
    if cfg.get("use_channels_last") and device.type == "cuda":
        student = student.to(memory_format=torch.channels_last)
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        print(f"启用 DataParallel: {torch.cuda.device_count()} 张 GPU")
        student = torch.nn.DataParallel(student)
    print("Student model created.")

    # 3) 数据加载
    train_loader, val_loader, _, class_names = create_dataloaders(
        img_size=cfg["teacher_img_size"],
        batch_size=cfg["kd_batch_size"],
        val_crop_pct=cfg["student_crop_pct"],
    )

    # 4) 蒸馏训练
    trainer = DistillationTrainer(teacher, student, device, cfg, class_names=class_names)
    distilled_student = trainer.train(
        train_loader,
        val_loader,
        resume_path=resume_path,
    )

    print(
        "Distillation complete. Intermediate model saved to "
        f"{cfg['distilled_ckpt']}"
    )

    # 5) 释放 Teacher/Projector 与 384px loader，再以学生分辨率进行纯 CE 微调。
    del trainer, teacher, train_loader, val_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()
    seed_everything(cfg["seed"])
    ce_train_loader, ce_val_loader, _, ce_class_names = create_dataloaders(
        img_size=cfg["student_img_size"],
        batch_size=cfg["kd_batch_size"],
        val_crop_pct=cfg["student_crop_pct"],
    )
    return fine_tune_student_ce(
        distilled_student,
        ce_train_loader,
        ce_val_loader,
        device,
        ce_class_names,
        cfg,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="蒸馏并微调学生模型")
    parser.add_argument(
        "--resume",
        default=None,
        help="从 distill_backup_epoch_XX.pth 训练周期备份继续",
    )
    args = parser.parse_args()
    train_student(resume_path=args.resume)
