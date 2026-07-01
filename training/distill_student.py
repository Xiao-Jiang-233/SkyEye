# ============ training/distill_student.py ============
"""
知识蒸馏入口脚本

流程：加载 Teacher → DKD + Feature 蒸馏 → 输出最佳学生
输出：results/student_best.pth

支持两种数据源：
- 平台数据集 (datasets/官方数据集/)：stratified split + class_weight
- SkyEye 数据管线：5-step pipeline (向后兼容)
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from sklearn.model_selection import StratifiedShuffleSplit

from config import CONFIG
from models.weather_classifier import WeatherClassifier
from models.distill_wrapper import DistillationTrainer
from data.augmentations import get_train_transforms, get_val_transforms
from utils.checkpoint import seed_everything


class Teacher384Wrapper(nn.Module):
    """跨分辨率蒸馏：将 224 输入上采样到 384 后通过教师。"""

    def __init__(self, teacher):
        super().__init__()
        self.teacher = teacher

    def forward(self, x, return_features=False):
        x_384 = F.interpolate(x, size=(384, 384),
                              mode="bilinear", align_corners=False)
        return self.teacher(x_384, return_features=return_features)

    def eval(self):
        self.teacher.eval()
        return self

    def parameters(self):
        return self.teacher.parameters()

    def get_stage_info(self):
        return self.teacher.get_stage_info()


def _build_platform_loaders(cfg):
    """从平台数据集加载，stratified split + class_weight。"""
    data_root = cfg.get("platform_data_root", "datasets/官方数据集")
    img_size = cfg["student_img_size"]
    batch_size = cfg["kd_batch_size"]
    seed = cfg["seed"]

    full_set = ImageFolder(data_root)
    class_names = full_set.classes
    targets = np.array(full_set.targets, dtype=np.int64)

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    train_idx, val_idx = next(sss.split(np.zeros(len(targets)), targets))

    train_set = _TransformedSubset(full_set, train_idx, get_train_transforms(
        img_size,
        magnitude=cfg.get("kd_randaug_magnitude", 9),
        random_erasing_prob=cfg.get("kd_random_erasing_prob", 0.0),
    ))
    val_set = _TransformedSubset(full_set, val_idx, get_val_transforms(img_size))

    train_targets = targets[train_idx]
    class_counts = np.bincount(train_targets, minlength=len(class_names))
    class_weights = torch.tensor(
        len(train_targets) / (len(class_names) * class_counts),
        dtype=torch.float32,
    )

    nw = cfg["num_workers"]
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=nw, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                            num_workers=nw, pin_memory=True)

    print(f"Platform data: {data_root}")
    print(f"  Train: {len(train_idx)}  Val: {len(val_idx)}")
    print(f"  Class counts: {dict(zip(class_names, class_counts.astype(int)))}")
    print(f"  Class weights: {[f'{w:.3f}' for w in class_weights.tolist()]}")
    return train_loader, val_loader, class_weights, class_names


class _TransformedSubset(torch.utils.data.Dataset):
    def __init__(self, dataset, indices, transform):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img, label = self.dataset[self.indices[idx]]
        return self.transform(img), label


def train_student(resume_path=None):
    """执行知识蒸馏，按 Val Macro F1 选择最佳学生。"""
    cfg = CONFIG
    device = torch.device(cfg["device"])
    resume_path = resume_path or cfg.get("distill_resume_backup")
    print(f"Using device: {device}")
    if resume_path is None:
        seed_everything(cfg["seed"])

    # 1) 加载训练好的教师模型
    print(f"Loading teacher: {cfg['teacher_model']} ...")
    teacher = WeatherClassifier(
        model_name=cfg["teacher_model"],
        num_classes=cfg["num_classes"],
        pretrained=False,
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
    teacher.eval()
    print("Teacher model ready and frozen.")

    # 2) 创建学生模型
    print(f"Creating student: {cfg['student_model']} ...")
    student = WeatherClassifier(
        model_name=cfg["student_model"],
        num_classes=cfg["num_classes"],
        pretrained=(resume_path is None),
        drop_path_rate=cfg.get("student_drop_path_rate", 0.1),
    ).to(device)
    if cfg.get("use_channels_last") and device.type == "cuda":
        student = student.to(memory_format=torch.channels_last)
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        print(f"启用 DataParallel: {torch.cuda.device_count()} 张 GPU")
        student = torch.nn.DataParallel(student)
    print("Student model created.")

    # 3) 数据加载
    platform_root = cfg.get("platform_data_root")
    if platform_root and os.path.isdir(platform_root):
        # 平台数据集模式：stratified split + class_weight
        train_loader, val_loader, class_weights, class_names = _build_platform_loaders(cfg)
    else:
        # SkyEye 数据管线模式（向后兼容）
        from data.dataset import create_dataloaders
        train_loader, val_loader, _, class_names = create_dataloaders(
            img_size=cfg["teacher_img_size"],
            batch_size=cfg["kd_batch_size"],
            val_crop_pct=cfg["student_crop_pct"],
        )
        class_weights = None

    # 4) 跨分辨率包装：Teacher@384, Student@224
    if cfg["student_img_size"] != cfg["teacher_img_size"]:
        print(f"Cross-resolution KD: Student@{cfg['student_img_size']} → Teacher@{cfg['teacher_img_size']}")
        teacher = Teacher384Wrapper(teacher)

    # 5) 蒸馏训练
    trainer = DistillationTrainer(
        teacher, student, device, cfg,
        class_names=class_names,
        class_weights=class_weights.to(device) if class_weights is not None else None,
    )
    distilled_student = trainer.train(
        train_loader,
        val_loader,
        resume_path=resume_path,
    )

    print(
        "Distillation complete. Best model saved to "
        f"{cfg['distilled_ckpt']}"
    )
    return distilled_student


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
