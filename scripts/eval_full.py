"""评估训练好的模型

默认在完整 15% holdout 上评估原始模型。
使用 --full 可在全部 60k 上评估（含训练样本，仅用于调试）。

用法：
    python scripts/eval_full.py                                    # 默认 checkpoint
    python scripts/eval_full.py --full                             # 全部 60k（含训练样本）
    python scripts/eval_full.py results/student_best.pth --model convnextv2_tiny.fcmae_ft_in22k_in1k_384 --img-size 384
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import numpy as np
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from tqdm import tqdm
from sklearn.metrics import f1_score, classification_report, confusion_matrix

from config import CONFIG
from models.weather_classifier import WeatherClassifier
from data.augmentations import get_val_transforms


def main():
    parser = argparse.ArgumentParser(description="评估训练好的模型")
    parser.add_argument(
        "checkpoint", nargs="?", default=CONFIG["teacher_ckpt"],
        help=f"模型 checkpoint 路径（默认: {CONFIG['teacher_ckpt']}）",
    )
    parser.add_argument(
        "--model", "-m", default=None,
        help="模型架构（默认: teacher checkpoint 用 teacher_model，否则用 student_model）",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=None,
        help="评估输入尺寸（默认按 teacher/student 配置选择）",
    )
    parser.add_argument(
        "--full", action="store_true",
        help="在全部 60k 上评估（含训练样本，仅用于调试；默认仅在 15%% holdout 上评估）",
    )
    args = parser.parse_args()

    # 自动推断模型架构
    if args.model:
        model_name = args.model
    elif "student" in args.checkpoint.lower():
        model_name = CONFIG["student_model"]
    else:
        model_name = CONFIG["teacher_model"]

    cfg = CONFIG
    is_student = model_name == cfg["student_model"]
    img_size = args.img_size or (
        cfg["student_img_size"]
        if is_student
        else cfg["teacher_img_size"]
    )
    crop_pct = (
        cfg["student_crop_pct"]
        if is_student
        else cfg["teacher_crop_pct"]
    )
    eval_batch_size = (
        cfg["kd_batch_size"]
        if is_student
        else cfg["teacher_batch_size"]
    )
    device = torch.device(cfg["device"])
    print(f"Device: {device}")

    # 加载模型
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Architecture: {model_name}")
    model = WeatherClassifier(
        model_name=model_name,
        num_classes=cfg["num_classes"],
        pretrained=False,
    ).to(device)
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location=device))
    model.eval()

    # 数据集：默认用测试集（Kaggle + 补充），--full 用训练+测试全集
    from data.dataset import prepare_test_data, prepare_data

    if args.full:
        data_root = prepare_data()
        test_root = prepare_test_data()
        # 合并两个 ImageFolder 的图片
        from torch.utils.data import ConcatDataset
        train_ds = ImageFolder(data_root, transform=get_val_transforms(img_size, crop_pct=crop_pct))
        test_ds = ImageFolder(test_root, transform=get_val_transforms(img_size, crop_pct=crop_pct))
        eval_dataset = ConcatDataset([train_ds, test_ds])
        class_names = train_ds.classes
        label = f"全量 {len(train_ds)}+{len(test_ds)}={len(eval_dataset)} 张"
    else:
        test_root = prepare_test_data()
        eval_dataset = ImageFolder(
            test_root,
            transform=get_val_transforms(img_size, crop_pct=crop_pct),
        )
        class_names = eval_dataset.classes
        label = f"Test {len(eval_dataset)} 张"
    print(f"Dataset: {len(eval_dataset)} images, {len(class_names)} classes: {class_names}")

    # Windows 全量评估需 num_workers=0（共享内存限制）
    nw = 0
    loader = DataLoader(eval_dataset, batch_size=eval_batch_size, shuffle=False,
                        num_workers=nw, pin_memory=torch.cuda.is_available())
    print(f"Evaluating: {label} (num_workers={nw})")

    # 推理
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in tqdm(
            loader,
            desc="Evaluating",
            miniters=CONFIG.get("log_interval", 1),
            maxinterval=CONFIG.get("progress_max_interval", float("inf")),
        ):
            images = images.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy() if isinstance(labels, torch.Tensor) else labels)

    # 指标
    label_indices = np.arange(len(class_names))
    macro_f1 = f1_score(
        all_labels,
        all_preds,
        labels=label_indices,
        average='macro',
        zero_division=0,
    )
    per_class_f1 = f1_score(
        all_labels,
        all_preds,
        labels=label_indices,
        average=None,
        zero_division=0,
    )
    acc = (np.array(all_preds) == np.array(all_labels)).mean() * 100

    # 从路径提取模型名用于显示
    display_name = Path(args.checkpoint).stem

    print(f"\n{'='*60}")
    print(f"  {model_name} @ {display_name} — {label}评估")
    print(f"{'='*60}")
    print(f"  Macro F1:    {macro_f1:.4f}")
    print(f"  Accuracy:    {acc:.2f}%")
    print(f"{'='*60}")
    print(f"  Per-Class F1:")
    for name, f1 in zip(class_names, per_class_f1):
        filled = int(f1 * 20)
        bar = "[" + "#" * filled + "-" * (20 - filled) + "]"
        print(f"    {name:<12s}: {f1:.4f}  {bar}")
    print(f"{'='*60}")

    # 分类报告
    print(
        "\n"
        + classification_report(
            all_labels,
            all_preds,
            labels=label_indices,
            target_names=class_names,
            digits=4,
            zero_division=0,
        )
    )

    # 混淆矩阵
    cm = confusion_matrix(all_labels, all_preds, labels=label_indices)
    print("Confusion Matrix (行=真实, 列=预测):")
    header = "        " + "".join(f"{n:>7s}" for n in class_names)
    print(header)
    for i, name in enumerate(class_names):
        row = "".join(f"{v:7d}" for v in cm[i])
        print(f"  {name:<6s}{row}")


if __name__ == "__main__":
    main()
