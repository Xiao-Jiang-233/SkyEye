# ============ scripts/collect_hard_samples.py ============
"""
用教师模型收集 holdout 上的错分样本和低 margin 样本，辅助错误分析。

输出：
  - results/error_analysis/all_samples.json    全部样本的预测详情
  - results/error_analysis/misclassified.json   错分样本（含路径、真实/预测标签、概率）
  - results/error_analysis/low_margin.json      低 margin 样本（正确分类但不确信的）
  - 终端打印汇总统计（混淆对、margin 分布、各类别难度）

用法：
    python scripts/collect_hard_samples.py                              # 默认 margin=0.15
    python scripts/collect_hard_samples.py --margin 0.20                # 自定义阈值
    python scripts/collect_hard_samples.py --output results/my_analysis # 自定义输出目录
    python scripts/collect_hard_samples.py --top-n 50                   # 每类保存 top-N 最难的
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from tqdm import tqdm

from config import CONFIG
from models.weather_classifier import WeatherClassifier
from data.augmentations import get_val_transforms


def softmax(logits: np.ndarray) -> np.ndarray:
    """稳定 softmax，避免 exp 溢出。"""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=-1, keepdims=True)


def collect_samples(checkpoint_path, margin_threshold, output_dir, top_n, use_full=False):
    """
    在数据集上跑教师模型推理，收集每条样本的预测详情，
    然后按错分 / 低 margin 分类保存。

    Args:
        use_full: True 时使用全部数据（含训练集），False 时仅 holdout
    """
    device = torch.device(CONFIG["device"])
    print(f"Device: {device}")

    # ========== 1. 加载教师模型 ==========
    print(f"\n{'='*60}")
    print(f"Loading teacher model: {CONFIG['teacher_model']}")
    print(f"Checkpoint: {checkpoint_path}")
    model = WeatherClassifier(
        model_name=CONFIG["teacher_model"],
        num_classes=CONFIG["num_classes"],
        pretrained=False,
    ).to(device)
    state = torch.load(checkpoint_path, weights_only=True, map_location=device)
    model.load_state_dict(state)
    model.eval()
    print(f"Model loaded ({sum(p.numel() for p in model.parameters()):,} params)")

    # ========== 2. 准备数据 ==========
    from data.dataset import prepare_test_data, prepare_data

    if use_full:
        train_root = prepare_data()
        test_root = prepare_test_data()
        from torch.utils.data import ConcatDataset
        train_ds = ImageFolder(train_root, transform=get_val_transforms(
            CONFIG["teacher_img_size"], crop_pct=CONFIG["teacher_crop_pct"]))
        test_ds = ImageFolder(test_root, transform=get_val_transforms(
            CONFIG["teacher_img_size"], crop_pct=CONFIG["teacher_crop_pct"]))
        eval_dataset = ConcatDataset([train_ds, test_ds])
        class_names = train_ds.classes
        label = f"Full dataset ({len(eval_dataset)} images)"
    else:
        test_root = prepare_test_data()
        eval_dataset = ImageFolder(
            test_root,
            transform=get_val_transforms(
                CONFIG["teacher_img_size"], crop_pct=CONFIG["teacher_crop_pct"]),
        )
        class_names = eval_dataset.classes
        label = f"Test set ({len(eval_dataset)} images)"
    batch_size = CONFIG["teacher_batch_size"]
    print(f"Dataset: {len(eval_dataset)} images, classes: {class_names}")
    print(f"Evaluation set: {label}")

    # 全量模式使用更大 batch 加速（避免显存溢出）
    if use_full:
        batch_size = min(CONFIG["teacher_batch_size"] * 4, 32)

    loader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    # ========== 3. 逐样本推理 + 收集元数据 ==========
    all_samples = []
    global_offset = 0  # DataLoader batch 内偏移

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Collecting samples"):
            images = images.to(device)
            logits = model(images).cpu().numpy()
            probs = softmax(logits)
            preds = probs.argmax(axis=1)

            for b in range(len(images)):
                # 还原文件路径
                if use_full:
                    img_path, _ = full_dataset.samples[global_offset]
                else:
                    global_idx = eval_indices[global_offset]
                    img_path, _ = full_dataset.samples[global_idx]

                prob_vec = probs[b]
                sorted_idx = np.argsort(prob_vec)[::-1]
                top1_cls = int(sorted_idx[0])
                top1_prob = float(prob_vec[top1_cls])
                top2_cls = int(sorted_idx[1])
                top2_prob = float(prob_vec[top2_cls])
                true_cls = int(labels[b])
                margin = top1_prob - top2_prob
                is_correct = top1_cls == true_cls

                all_samples.append({
                    "path": img_path,
                    "true_class": class_names[true_cls],
                    "true_idx": true_cls,
                    "pred_class": class_names[top1_cls],
                    "pred_idx": top1_cls,
                    "is_correct": is_correct,
                    "margin": round(margin, 6),
                    "top1_prob": round(top1_prob, 6),
                    "top2_class": class_names[top2_cls],
                    "top2_prob": round(top2_prob, 6),
                    "probs": {class_names[i]: round(float(prob_vec[i]), 6)
                              for i in range(len(class_names))},
                })
                global_offset += 1

    print(f"\nCollected {len(all_samples)} samples")

    # ========== 4. 分类整理 ==========
    misclassified = [s for s in all_samples if not s["is_correct"]]
    low_margin_correct = [s for s in all_samples
                          if s["is_correct"] and s["margin"] < margin_threshold]
    # 正确 + 高置信（作为参照）
    confident_correct = [s for s in all_samples
                         if s["is_correct"] and s["margin"] >= margin_threshold]

    # 错分样本中按 margin 分：高置信错分（可能的标签噪声）vs 低 margin 错分
    mis_high_conf = [s for s in misclassified if s["margin"] >= margin_threshold]
    mis_low_margin = [s for s in misclassified if s["margin"] < margin_threshold]

    # ========== 5. 保存结果 ==========
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def save_json(data, filename):
        path = output_dir / filename
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"  Saved: {path} ({len(data)} entries)")

    save_json(all_samples, "all_samples.json")
    save_json(misclassified, "misclassified.json")
    save_json(low_margin_correct, "low_margin.json")
    save_json(mis_high_conf, "misclassified_high_confidence.json")
    save_json(mis_low_margin, "misclassified_low_margin.json")

    # 各类别 top-N 最难样本（按 margin 升序，margin 越小越难）
    hardest_by_class = {}
    for cls_name in class_names:
        cls_samples = [s for s in all_samples if s["true_class"] == cls_name]
        cls_samples.sort(key=lambda s: s["margin"])
        hardest_by_class[cls_name] = cls_samples[:top_n]
    save_json(hardest_by_class, f"hardest_per_class_top{top_n}.json")

    # ========== 6. 终端汇总 ==========
    _print_summary(
        class_names, all_samples, misclassified,
        low_margin_correct, confident_correct,
        mis_high_conf, mis_low_margin,
        margin_threshold,
    )


def _print_summary(class_names, all_samples, misclassified,
                   low_margin_correct, confident_correct,
                   mis_high_conf, mis_low_margin, margin_threshold):
    """打印可读的错误分析摘要。"""
    total = len(all_samples)
    n_mis = len(misclassified)
    n_low_ok = len(low_margin_correct)
    n_conf_ok = len(confident_correct)
    n_mis_high = len(mis_high_conf)
    n_mis_low = len(mis_low_margin)

    print(f"\n{'='*60}")
    print(f"  教师模型错误分析报告")
    print(f"{'='*60}")
    print(f"  总样本数:        {total}")
    print(f"  正确:            {total - n_mis} ({100*(total-n_mis)/total:.1f}%)")
    print(f"    高置信正确:    {n_conf_ok} (margin >= {margin_threshold})")
    print(f"    低置信正确:    {n_low_ok} (margin < {margin_threshold})")
    print(f"  错分:            {n_mis} ({100*n_mis/total:.1f}%)")
    print(f"    高置信错分:    {n_mis_high} [!!] 可能的标签噪声")
    print(f"    低置信错分:    {n_mis_low} -- 模型不确定区域")

    # --- 混淆对 ---
    if n_mis > 0:
        print(f"\n{'─'*60}")
        print(f"  混淆矩阵（错分样本）")
        print(f"{'─'*60}")
        confusion_pairs = {}
        for s in misclassified:
            pair = (s["true_class"], s["pred_class"])
            confusion_pairs[pair] = confusion_pairs.get(pair, 0) + 1

        # 按频次降序
        header = f"  {'真实':>10s} → {'预测':>10s}  {'数量':>6s}  {'占比':>8s}"
        print(header)
        print("  " + "-" * len(header))
        for (true, pred), count in sorted(confusion_pairs.items(),
                                           key=lambda x: -x[1]):
            ratio = 100 * count / n_mis
            print(f"  {true:>10s} → {pred:>10s}  {count:>6d}  {ratio:>7.1f}%")

    # --- 各类别难度 ---
    print(f"\n{'─'*60}")
    print(f"  各类别 accuracy / 平均 margin")
    print(f"{'─'*60}")
    print(f"  {'类别':>10s}  {'样本数':>6s}  {'正确率':>8s}  {'平均margin':>10s}")
    print("  " + "-" * 45)
    for cls_name in class_names:
        cls_samples = [s for s in all_samples if s["true_class"] == cls_name]
        n_cls = len(cls_samples)
        n_correct = sum(1 for s in cls_samples if s["is_correct"])
        avg_margin = np.mean([s["margin"] for s in cls_samples])
        acc = 100 * n_correct / n_cls if n_cls else 0
        print(f"  {cls_name:>10s}  {n_cls:>6d}  {acc:>7.1f}%  {avg_margin:>10.4f}")

    # --- margin 分布 ---
    margins = [s["margin"] for s in all_samples]
    print(f"\n{'─'*60}")
    print(f"  Margin 分布（全量 {total} 样本）")
    print(f"{'─'*60}")
    for low, high, label in [
        (0.0, 0.05, "margin < 0.05  (极不确信)"),
        (0.05, 0.10, "margin < 0.10"),
        (0.10, margin_threshold, f"margin < {margin_threshold}"),
        (margin_threshold, 0.50, f"margin ≥ {margin_threshold} (高置信)"),
    ]:
        count = sum(1 for m in margins if low <= m < high)
        err_in_band = sum(1 for s in all_samples
                          if low <= s["margin"] < high and not s["is_correct"])
        ratio = 100 * count / total
        err_rate = 100 * err_in_band / count if count else 0
        bar = "#" * int(ratio / 2)
        print(f"  {label:<30s} {count:>5d} ({ratio:>5.1f}%)  错分率={err_rate:.1f}%  {bar}")

    # --- 高置信错分样本示例 ---
    if n_mis_high > 0:
        print(f"\n{'─'*60}")
        print(f"  [!!] 高置信错分 TOP 10 (margin >= {margin_threshold}, 可能标签噪声)")
        print(f"{'─'*60}")
        mis_high_conf.sort(key=lambda s: -s["margin"])
        for i, s in enumerate(mis_high_conf[:10]):
            fname = Path(s["path"]).name
            print(f"  {i+1:2d}. [{s['true_class']}→{s['pred_class']}] "
                  f"margin={s['margin']:.4f}  top1={s['top1_prob']:.4f}  "
                  f"file={fname}")


def main():
    parser = argparse.ArgumentParser(
        description="收集教师模型的错分样本和低 margin 样本",
    )
    parser.add_argument(
        "--checkpoint", "-c",
        default=CONFIG["teacher_ckpt"],
        help=f"教师模型 checkpoint（默认: {CONFIG['teacher_ckpt']}）",
    )
    parser.add_argument(
        "--margin", "-m",
        type=float,
        default=0.15,
        help="低 margin 阈值，top1 - top2 < 此值视为不确信（默认: 0.15）",
    )
    parser.add_argument(
        "--output", "-o",
        default="results/error_analysis",
        help="输出目录（默认: results/error_analysis）",
    )
    parser.add_argument(
        "--top-n", "-n",
        type=int,
        default=50,
        help="每类保存最难样本数（默认: 50）",
    )
    parser.add_argument(
        "--full", action="store_true",
        help="全量模式：在全部数据（含训练集）上跑，用于数据清理",
    )
    args = parser.parse_args()

    # 全量模式自动切换输出目录
    output_dir = args.output
    if args.full and output_dir == "results/error_analysis":
        output_dir = "results/error_analysis_full"

    collect_samples(
        checkpoint_path=args.checkpoint,
        margin_threshold=args.margin,
        output_dir=output_dir,
        top_n=args.top_n,
        use_full=args.full,
    )


if __name__ == "__main__":
    main()
