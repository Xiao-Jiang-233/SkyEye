# ============ training/distill_student.py ============
"""
知识蒸馏入口脚本

流程：加载 Teacher → 创建 Student → 初始化 DistillationTrainer → 训练
输出：results/student_distilled_best.pth
"""
import os

import torch

from config import CONFIG
from models.weather_efficientnet import WeatherEfficientNet
from models.distill_wrapper import DistillationTrainer
from data.dataset import create_dataloaders
from utils.checkpoint import seed_everything


def run_distillation(resume_path=None):
    """执行完整知识蒸馏流程"""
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
    if cfg.get("use_torch_compile") and device.type == "cuda":
        print("Compiling student model with torch.compile (mode='reduce-overhead')...")
        student = torch.compile(student, mode="reduce-overhead")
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

    print(f"Distillation complete. Model saved to {cfg['distilled_ckpt']}")
    return distilled_student


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="训练蒸馏学生模型")
    parser.add_argument(
        "--resume",
        default=None,
        help="从 distill_backup_epoch_XX.pth 训练周期备份继续",
    )
    args = parser.parse_args()
    run_distillation(resume_path=args.resume)
