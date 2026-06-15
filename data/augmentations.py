# ============ data/augmentations.py ============
"""train/val 数据增强策略"""
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode


def get_train_transforms(img_size):
    """
    训练集增强：随机裁剪 + 水平翻转 + RandAugment + 归一化

    - RandomResizedCrop scale=(0.85, 1.0)：保留至少 85% 原图，避免裁剪掉雾/云/雨痕
    - BICUBIC 插值：对 384px 教师和 256px 学生均适用
    - RandAugment magnitude=9：对标 ConvNeXt 训练配方（Liu et al., CVPR 2022）

    Args:
        img_size: int — 输入尺寸（教师 384，学生 256，由调用方显式传入）

    Returns:
        transforms.Compose
    """
    return transforms.Compose([
        transforms.RandomResizedCrop(
            img_size,
            scale=(0.85, 1.0),
            interpolation=InterpolationMode.BICUBIC,
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def get_val_transforms(img_size, crop_pct=1.0):
    """
    验证集/推理增强：Resize + CenterCrop + 归一化

    Args:
        img_size: int — 输入尺寸（由调用方显式传入）
        crop_pct: float — CenterCrop 裁剪比例

    Returns:
        transforms.Compose
    """
    return transforms.Compose([
        transforms.Resize(
            int(round(img_size / crop_pct)),
            interpolation=InterpolationMode.BICUBIC,
        ),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
