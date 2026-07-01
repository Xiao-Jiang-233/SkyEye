# ============ data/augmentations.py ============
"""train/val 数据增强策略"""
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode


def get_train_transforms(img_size, magnitude=9, random_erasing_prob=0.0):
    """
    训练集增强：随机裁剪 + 水平翻转 + RandAugment + RandomErasing + 归一化

    - RandomResizedCrop scale=(0.85, 1.0)：保留至少 85% 原图，避免裁剪掉雾/云/雨痕
    - BICUBIC 插值：对 384px 教师和 256px 学生均适用
    - RandAugment magnitude=9：对标 ConvNeXt 训练配方（Liu et al., CVPR 2022）
    - RandomErasing：强制模型关注局部纹理（雨丝/水渍），区分多云 vs 雨天
    - 小数据集建议 magnitude=12~15，更强正则

    Args:
        img_size: int — 输入尺寸（教师 384，学生 256，由调用方显式传入）
        magnitude: int — RandAugment 强度，默认 9
        random_erasing_prob: float — RandomErasing 概率，默认 0.0（关闭）

    Returns:
        transforms.Compose
    """
    transform_list = [
        transforms.RandomResizedCrop(
            img_size,
            scale=(0.75, 1.0),
            interpolation=InterpolationMode.BICUBIC,
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandAugment(num_ops=2, magnitude=magnitude),
        transforms.ToTensor(),
    ]
    if random_erasing_prob > 0:
        transform_list.append(
            transforms.RandomErasing(
                p=random_erasing_prob,
                scale=(0.02, 0.15),
                ratio=(0.3, 3.3),
            )
        )
    transform_list.append(
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
    )
    return transforms.Compose(transform_list)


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
