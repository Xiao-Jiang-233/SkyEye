"""评估训练好的模型

默认应用对应模型的 bias，并仅在独立 evaluation split 上评估。
使用 --bias-profile none 时默认在完整 15% holdout 上评估原始模型。
使用 --full 可在全部 60k 上评估（含训练样本，仅用于调试）。

用法：
    python scripts/eval_full.py                                    # bias 独立 evaluation（推荐）
    python scripts/eval_full.py --bias-profile none                # raw 完整 holdout
    python scripts/eval_full.py --full                             # 全部 60k（含训练样本）
    python scripts/eval_full.py results/student_distilled_best.pth --model efficientnet_b0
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
from models.weather_efficientnet import WeatherEfficientNet
from data.augmentations import get_val_transforms
from data.dataset import prepare_data
from utils.data_split import (
    split_bias_holdout_indices,
    split_train_val_indices,
)
from utils.logit_bias import (
    build_logit_bias,
    get_logit_bias_config,
    infer_bias_profile,
)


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
        help="在全部 60k 上评估（含训练样本，仅用于调试；默认仅在 15% holdout 上评估）",
    )
    parser.add_argument(
        "--bias-profile",
        choices=["teacher", "student", "none"],
        default=None,
        help="应用哪套 bias；默认根据模型架构自动推断",
    )
    parser.add_argument(
        "--bias-split",
        choices=["full", "calibration", "evaluation"],
        default=None,
        help=(
            "holdout 评估范围；默认在应用 bias 时用 evaluation，"
            "关闭 bias 时用 full"
        ),
    )
    args = parser.parse_args()

    # 自动推断模型架构
    if args.model:
        model_name = args.model
    elif "student" in args.checkpoint.lower():
        model_name = CONFIG["student_model"]
    else:
        model_name = CONFIG["teacher_model"]
    bias_profile = (
        args.bias_profile
        or infer_bias_profile(model_name, args.checkpoint)
    )
    bias_split = args.bias_split or (
        "full" if bias_profile == "none" else "evaluation"
    )

    cfg = CONFIG
    is_student = model_name == cfg["student_model"] or bias_profile == "student"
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
    model = WeatherEfficientNet(
        model_name=model_name,
        num_classes=cfg["num_classes"],
        pretrained=False,
    ).to(device)
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location=device))
    model.eval()

    # 数据集
    data_root = prepare_data()
    full_dataset = ImageFolder(
        data_root,
        transform=get_val_transforms(img_size, crop_pct=crop_pct),
    )
    class_names = full_dataset.classes
    print(f"Dataset: {len(full_dataset)} images, {len(class_names)} classes: {class_names}")

    if args.full:
        eval_dataset = full_dataset
        label = f"全量 {len(full_dataset)} 张"
    else:
        if bias_split == "full":
            _, eval_indices = split_train_val_indices(
                full_dataset.targets,
                cfg["val_split"],
                cfg["seed"],
            )
        else:
            calibration_indices, evaluation_indices = (
                split_bias_holdout_indices(
                    full_dataset.targets,
                    cfg["val_split"],
                    cfg["seed"],
                    cfg["bias_calibration_fraction"],
                    cfg["bias_split_seed"],
                )
            )
            eval_indices = (
                calibration_indices
                if bias_split == "calibration"
                else evaluation_indices
            )
        eval_dataset = Subset(full_dataset, eval_indices)
        label = (
            f"Val {bias_split} {len(eval_indices)} 张"
            f"（总 holdout={cfg['val_split']:.0%}）"
        )

    # Windows 全量评估需 num_workers=0（共享内存限制）
    nw = 0
    loader = DataLoader(eval_dataset, batch_size=eval_batch_size, shuffle=False,
                        num_workers=nw, pin_memory=torch.cuda.is_available())
    print(f"Evaluating: {label} (num_workers={nw})")

    # 推理（方案 A：logit bias，与 train_teacher.evaluate 一致）
    all_preds, all_labels = [], []
    bias_cfg = (
        {}
        if bias_profile == "none"
        else get_logit_bias_config(cfg, bias_profile)
    )
    logit_bias = (
        torch.zeros(cfg["num_classes"], device=device)
        if bias_profile == "none"
        else build_logit_bias(
            class_names,
            cfg,
            bias_profile,
            device=device,
        )
    )
    print(f"Logit bias profile: {bias_profile}, values={bias_cfg}")

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluating"):
            images = images.to(device)
            logits = model(images)
            if bias_cfg:
                logits = logits - logit_bias.unsqueeze(0)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy() if isinstance(labels, torch.Tensor) else labels)

    # 指标
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    per_class_f1 = f1_score(all_labels, all_preds, average=None)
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
    print(f"\n{classification_report(all_labels, all_preds, target_names=class_names, digits=4)}")

    # 混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    print("Confusion Matrix (行=真实, 列=预测):")
    header = "        " + "".join(f"{n:>7s}" for n in class_names)
    print(header)
    for i, name in enumerate(class_names):
        row = "".join(f"{v:7d}" for v in cm[i])
        print(f"  {name:<6s}{row}")


if __name__ == "__main__":
    main()
