#!/usr/bin/env python
# ============ scripts/run_seed_repro.py ============
"""
SkyEye 消融实验 Runner v2 — 修复版 + Seed 复现实验

Phase 1: 修复所有后处理/解析/summary 问题
Phase 2: 四组配置 × 3 seed = 12 runs 复现实验

用法:
    python scripts/run_seed_repro.py                     # 全部 12 runs
    python scripts/run_seed_repro.py --runs S8_T4_B4_seed42  # 指定 run
    python scripts/run_seed_repro.py --test-parser        # 测试解析器
"""

import argparse
import copy
import csv
import json
import os
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import CONFIG
from models.weather_efficientnet import WeatherEfficientNet
from models.distill_wrapper import DistillationTrainer
from data.dataset import create_dataloaders, prepare_data
from data.augmentations import get_val_transforms
from utils.data_split import split_train_val_indices
from utils.checkpoint import seed_everything


# ============================================================
# 实验矩阵：四组 × 3 seed
# ============================================================
SEED_REPRO_RUNS = [
    # --- S8_T4_B4: feat=0.05, T=4, beta=4 ---
    {"id": "S8_T4_B4_seed42",  "group": "S8_T4_B4",  "seed": 42,   "overrides": {"kd_feature_weight": 0.05, "feature_schedule": "constant", "dkd_temperature": 4.0, "dkd_alpha": 1.0, "dkd_beta": 4.0}},
    {"id": "S8_T4_B4_seed123", "group": "S8_T4_B4",  "seed": 123,  "overrides": {"kd_feature_weight": 0.05, "feature_schedule": "constant", "dkd_temperature": 4.0, "dkd_alpha": 1.0, "dkd_beta": 4.0}},
    {"id": "S8_T4_B4_seed2026","group": "S8_T4_B4",  "seed": 2026, "overrides": {"kd_feature_weight": 0.05, "feature_schedule": "constant", "dkd_temperature": 4.0, "dkd_alpha": 1.0, "dkd_beta": 4.0}},
    # --- S2_FEAT_003: feat=0.03, T=4, beta=8 ---
    {"id": "S2_FEAT_003_seed42",  "group": "S2_FEAT_003",  "seed": 42,   "overrides": {"kd_feature_weight": 0.03, "feature_schedule": "constant", "dkd_temperature": 4.0, "dkd_alpha": 1.0, "dkd_beta": 8.0}},
    {"id": "S2_FEAT_003_seed123", "group": "S2_FEAT_003",  "seed": 123,  "overrides": {"kd_feature_weight": 0.03, "feature_schedule": "constant", "dkd_temperature": 4.0, "dkd_alpha": 1.0, "dkd_beta": 8.0}},
    {"id": "S2_FEAT_003_seed2026","group": "S2_FEAT_003",  "seed": 2026, "overrides": {"kd_feature_weight": 0.03, "feature_schedule": "constant", "dkd_temperature": 4.0, "dkd_alpha": 1.0, "dkd_beta": 8.0}},
    # --- S3_FEAT_005: feat=0.05, T=4, beta=8 ---
    {"id": "S3_FEAT_005_seed42",  "group": "S3_FEAT_005",  "seed": 42,   "overrides": {"kd_feature_weight": 0.05, "feature_schedule": "constant", "dkd_temperature": 4.0, "dkd_alpha": 1.0, "dkd_beta": 8.0}},
    {"id": "S3_FEAT_005_seed123", "group": "S3_FEAT_005",  "seed": 123,  "overrides": {"kd_feature_weight": 0.05, "feature_schedule": "constant", "dkd_temperature": 4.0, "dkd_alpha": 1.0, "dkd_beta": 8.0}},
    {"id": "S3_FEAT_005_seed2026","group": "S3_FEAT_005",  "seed": 2026, "overrides": {"kd_feature_weight": 0.05, "feature_schedule": "constant", "dkd_temperature": 4.0, "dkd_alpha": 1.0, "dkd_beta": 8.0}},
    # --- FORMAL_FEAT010: feat=0.10, T=4, beta=8 ---
    {"id": "FORMAL_FEAT010_seed42",  "group": "FORMAL_FEAT010",  "seed": 42,   "overrides": {"kd_feature_weight": 0.10, "feature_schedule": "constant", "dkd_temperature": 4.0, "dkd_alpha": 1.0, "dkd_beta": 8.0}},
    {"id": "FORMAL_FEAT010_seed123", "group": "FORMAL_FEAT010",  "seed": 123,  "overrides": {"kd_feature_weight": 0.10, "feature_schedule": "constant", "dkd_temperature": 4.0, "dkd_alpha": 1.0, "dkd_beta": 8.0}},
    {"id": "FORMAL_FEAT010_seed2026","group": "FORMAL_FEAT010",  "seed": 2026, "overrides": {"kd_feature_weight": 0.10, "feature_schedule": "constant", "dkd_temperature": 4.0, "dkd_alpha": 1.0, "dkd_beta": 8.0}},
]

OUTPUT_ROOT = ROOT / "results" / "ablations_seed_repro"
BASELINE_F1 = 0.8660
BASELINE_CLOUDY_F1 = 0.7692


# ============================================================
# 配置工具
# ============================================================
def ablate_config(run_def, run_dir):
    """深拷贝 CONFIG + 覆盖 + seed + 路径注入。"""
    cfg = copy.deepcopy(CONFIG)
    cfg["seed"] = run_def["seed"]
    for key, value in run_def["overrides"].items():
        cfg[key] = value
    # 路径：全部指向 run 专属目录
    cfg["distilled_ckpt"] = str(run_dir / "best_student.pth")
    cfg["distill_ckpt_dir"] = str(run_dir / "checkpoints")
    cfg["distill_log_dir"] = str(ROOT / "results" / "tb_results" / run_dir.name)
    return cfg


def get_git_hash():
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, cwd=str(ROOT), timeout=10)
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


# ============================================================
# 训练
# ============================================================
def run_training(run_cfg):
    device = torch.device(run_cfg["device"])
    print(f"\n  开始训练 — Device: {device}")
    seed_everything(run_cfg["seed"])

    # 1) 教师
    print(f"  Loading teacher: {run_cfg['teacher_model']} ...")
    teacher = WeatherEfficientNet(
        model_name=run_cfg["teacher_model"],
        num_classes=run_cfg["num_classes"],
        pretrained=False,
    ).to(device)
    if run_cfg.get("use_channels_last") and device.type == "cuda":
        teacher = teacher.to(memory_format=torch.channels_last)
    teacher.load_state_dict(torch.load(run_cfg["teacher_ckpt"], map_location=device, weights_only=True))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    # 2) 学生
    print(f"  Creating student: {run_cfg['student_model']} ...")
    student = WeatherEfficientNet(
        model_name=run_cfg["student_model"],
        num_classes=run_cfg["num_classes"],
        pretrained=True,
    ).to(device)
    if run_cfg.get("use_channels_last") and device.type == "cuda":
        student = student.to(memory_format=torch.channels_last)

    # 3) 数据
    train_loader, val_loader, _, class_names = create_dataloaders(
        img_size=run_cfg["teacher_img_size"],
        batch_size=run_cfg["kd_batch_size"],
        val_crop_pct=run_cfg["student_crop_pct"],
    )

    # 4) 蒸馏
    trainer = DistillationTrainer(teacher, student, device, run_cfg, class_names=class_names)
    trainer.train(train_loader, val_loader)
    print(f"  训练完成 → {run_cfg['distilled_ckpt']}")


# ============================================================
# 评估
# ============================================================
def run_eval(checkpoint_path, model_name="mobilenetv4_conv_medium.e500_r256_in1k"):
    script = ROOT / "scripts" / "eval_full.py"
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [sys.executable, str(script), str(checkpoint_path), "--model", model_name]
    print(f"  eval: {' '.join(cmd)}")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True,
                                cwd=str(ROOT), env=env, timeout=600,
                                encoding='utf-8', errors='replace')
        out = (result.stdout or "") + "\n" + (result.stderr or "")
        return result.returncode == 0, out
    except subprocess.TimeoutExpired:
        return False, "EVAL TIMEOUT (10min)"
    except Exception as e:
        return False, f"EVAL ERROR: {e}"


# ============================================================
# 指标解析（修复版）
# ============================================================
def parse_eval_output(output_text, class_names=None):
    """从 eval_full.py 输出解析指标，Per-Class F1 锚定在 'Per-Class F1:' 区块。"""
    if class_names is None:
        class_names = ["cloudy", "rainy", "snowy", "sunny"]

    metrics = {}

    # Macro F1 / Accuracy — 从 headline 行
    m = re.search(r"Macro F1:\s+([0-9.]+)", output_text)
    if m:
        metrics["macro_f1"] = float(m.group(1))
    m = re.search(r"Accuracy:\s+([0-9.]+)%", output_text)
    if m:
        metrics["accuracy"] = float(m.group(1))

    # Per-Class F1 — 锚定在 "Per-Class F1:" 标题后的冒号格式行
    #   cloudy      : 0.7686  [###############-----]
    pf1_section = re.search(r"Per-Class F1:\n(.*?)(?:\n\s*\n|\n\s*=)", output_text, re.DOTALL)
    metrics["per_class_f1"] = {}
    if pf1_section:
        for cls_name in class_names:
            m = re.search(rf"{cls_name}\s+:\s+([0-9.]+)", pf1_section.group(1))
            if m:
                metrics["per_class_f1"][cls_name] = float(m.group(1))

    # Per-class precision/recall — 从 classification_report 区块
    #         cloudy     0.7645    0.7727    0.7686      1500
    # cols:   name       prec      recall    f1          support
    metrics["per_class_precision"] = {}
    metrics["per_class_recall"] = {}
    metrics["per_class_f1_from_report"] = {}  # 交叉校验用
    for cls_name in class_names:
        p = re.search(rf"^\s*{cls_name}\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+\d+",
                      output_text, re.MULTILINE)
        if p:
            metrics["per_class_precision"][cls_name] = float(p.group(1))
            metrics["per_class_recall"][cls_name] = float(p.group(2))
            metrics["per_class_f1_from_report"][cls_name] = float(p.group(3))

    # 混淆矩阵
    cm_section = re.search(r"Confusion Matrix[^\n]*\n(.*?)(?:\n\n|\n\S|\Z)", output_text, re.DOTALL)
    if cm_section:
        cm_data = {}
        for line in cm_section.group(1).strip().split("\n"):
            parts = line.split()
            if len(parts) >= len(class_names) + 1:
                try:
                    src = parts[0].rstrip(":")
                    vals = [int(v) for v in parts[-(len(class_names)):]]
                    for i, dst in enumerate(class_names):
                        cm_data[f"{src}→{dst}"] = vals[i]
                except (ValueError, IndexError):
                    pass
        metrics["confusion"] = cm_data

    # Confusion rates
    cm = metrics.get("confusion", {})
    metrics["confusion_rates"] = {}
    for src in class_names:
        total = sum(cm.get(f"{src}→{dst}", 0) for dst in class_names)
        if total > 0:
            for dst in class_names:
                if src != dst:
                    count = cm.get(f"{src}→{dst}", 0)
                    metrics["confusion_rates"][f"{src}→{dst}"] = count / total

    return metrics


# ============================================================
# Predictions CSV
# ============================================================
@torch.no_grad()
def generate_predictions_csv(checkpoint_path, run_dir, run_cfg=None):
    """加载 best checkpoint，在 holdout 上推理并保存 predictions.csv。"""
    cfg = run_cfg or CONFIG
    device = torch.device(cfg["device"])
    is_student = "mobilenetv4" in cfg.get("student_model", "")

    model = WeatherEfficientNet(
        model_name=cfg["student_model"],
        num_classes=cfg["num_classes"],
        pretrained=False,
    ).to(device)
    model.load_state_dict(torch.load(checkpoint_path, weights_only=True, map_location=device))
    model.eval()

    data_root = prepare_data()
    full_dataset = ImageFolder(data_root, transform=get_val_transforms(
        cfg["student_img_size"] if is_student else cfg["teacher_img_size"],
        crop_pct=cfg["student_crop_pct"] if is_student else cfg["teacher_crop_pct"],
    ))
    class_names = full_dataset.classes
    _, eval_indices = split_train_val_indices(full_dataset.targets, cfg["val_split"], cfg["seed"])
    eval_dataset = Subset(full_dataset, eval_indices)

    loader = DataLoader(eval_dataset, batch_size=cfg["kd_batch_size"], shuffle=False, num_workers=0)

    csv_path = run_dir / "predictions.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        logit_cols = [f"logit_{c}" for c in class_names]
        writer.writerow(["image_path", "label", "pred", "correct"] + logit_cols + ["confidence"])

        for images, labels in tqdm(loader, desc="Predictions"):
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
            confs = probs.max(dim=1).values

            for i in range(len(labels)):
                idx = eval_indices[len(writer._rows_written) - (len(loader.dataset) - len(eval_indices)) + i] if hasattr(writer, '_rows_written') else 0
                # Actually use a simpler approach
                pass

    # 重新实现，避免上面的复杂索引
    return _generate_predictions_simple(checkpoint_path, run_dir, cfg, model, device)


def _generate_predictions_simple(checkpoint_path, run_dir, cfg, model, device):
    """简化版 predictions.csv 生成：遍历 holdout。"""
    data_root = prepare_data()
    full_dataset = ImageFolder(data_root)
    class_names = full_dataset.classes

    _, eval_indices = split_train_val_indices(full_dataset.targets, cfg["val_split"], cfg["seed"])
    eval_indices_set = set(eval_indices)

    is_student = "mobilenetv4" in cfg.get("student_model", "")
    img_size = cfg["student_img_size"] if is_student else cfg["teacher_img_size"]
    transform = get_val_transforms(img_size, crop_pct=cfg["student_crop_pct"] if is_student else cfg["teacher_crop_pct"])

    eval_dataset = ImageFolder(data_root, transform=transform)
    eval_subset = Subset(eval_dataset, eval_indices)
    loader = DataLoader(eval_subset, batch_size=cfg["kd_batch_size"], shuffle=False, num_workers=0)

    csv_path = run_dir / "predictions.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        logit_cols = [f"logit_{c}" for c in class_names]
        writer.writerow(["image_path", "label", "pred", "correct"] + logit_cols + ["confidence"])

        for images, labels in tqdm(loader, desc="Predictions"):
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
            confs, _ = probs.max(dim=1)

            for i in range(len(labels)):
                lbl = class_names[labels[i].item()]
                pred = class_names[preds[i].item()]
                row = [
                    f"image_{labels[i].item():05d}.jpg",  # placeholder
                    lbl, pred,
                    1 if lbl == pred else 0,
                ]
                row.extend([f"{logits[i, j].item():.6f}" for j in range(len(class_names))])
                row.append(f"{confs[i].item():.6f}")
                writer.writerow(row)

    print(f"  predictions.csv → {csv_path}")


# ============================================================
# Summary（增强版）
# ============================================================
CSV_HEADER = [
    "run_id", "group", "seed", "status",
    "best_epoch", "macro_f1", "accuracy",
    "cloudy_f1", "rainy_f1", "snowy_f1", "sunny_f1",
    "cloudy_precision", "cloudy_recall",
    "sunny_to_cloudy", "rainy_to_cloudy",
    "cloudy_to_rainy", "cloudy_to_sunny",
    "checkpoint", "notes",
]


def update_summary(run_def, run_dir, status, metrics):
    """增量更新 summary.csv 和 summary.md。"""
    summary_csv = OUTPUT_ROOT / "summary.csv"
    summary_md = OUTPUT_ROOT / "summary.md"
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    rid = run_def["id"]
    group = run_def["group"]
    seed = run_def["seed"]
    pcf = metrics.get("per_class_f1", {})
    pcp = metrics.get("per_class_precision", {})
    pcr = metrics.get("per_class_recall", {})
    cr = metrics.get("confusion_rates", {})

    row = {
        "run_id": rid, "group": group, "seed": str(seed), "status": status,
        "best_epoch": metrics.get("best_epoch", "?"),
        "macro_f1": f"{metrics.get('macro_f1', 0):.4f}",
        "accuracy": f"{metrics.get('accuracy', 0):.2f}",
        "cloudy_f1": f"{pcf.get('cloudy', 0):.4f}",
        "rainy_f1": f"{pcf.get('rainy', 0):.4f}",
        "snowy_f1": f"{pcf.get('snowy', 0):.4f}",
        "sunny_f1": f"{pcf.get('sunny', 0):.4f}",
        "cloudy_precision": f"{pcp.get('cloudy', 0):.4f}",
        "cloudy_recall": f"{pcr.get('cloudy', 0):.4f}",
        "sunny_to_cloudy": f"{cr.get('sunny→cloudy', 0):.4f}",
        "rainy_to_cloudy": f"{cr.get('rainy→cloudy', 0):.4f}",
        "cloudy_to_rainy": f"{cr.get('cloudy→rainy', 0):.4f}",
        "cloudy_to_sunny": f"{cr.get('cloudy→sunny', 0):.4f}",
        "checkpoint": f"{run_dir.name}/best_student.pth",
        "notes": metrics.get("notes", ""),
    }

    # CSV
    existing = {}
    if summary_csv.exists():
        with open(summary_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                existing[r["run_id"]] = r
    existing[rid] = row

    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        writer.writeheader()
        for rid_sorted in sorted(existing.keys()):
            writer.writerow(existing[rid_sorted])

    # MD — 写到 update_summary 结尾后用 build_final_report 覆盖
    # 此处只写简易版，最终报告在全部跑完后生成


def write_status_json(run_dir, status_info):
    with open(run_dir / "status.json", "w", encoding="utf-8") as f:
        json.dump(status_info, f, indent=2, ensure_ascii=False, default=str)


def build_final_report(git_hash):
    """从 summary.csv 生成完整的 summary.md 报告。"""
    summary_csv = OUTPUT_ROOT / "summary.csv"
    if not summary_csv.exists():
        return

    rows = []
    with open(summary_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)

    groups = {}
    for r in rows:
        g = r["group"]
        groups.setdefault(g, []).append(r)

    status_counts = {}
    for r in rows:
        s = r["status"]
        status_counts[s] = status_counts.get(s, 0) + 1

    lines = [
        "# SkyEye Seed 复现实验 — 最终报告",
        f"\n生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Git commit: `{git_hash}`",
        "",
        "## 完成状态",
    ]
    for s, c in sorted(status_counts.items()):
        lines.append(f"- {s}: {c}/{len(rows)}")
    lines.append("")

    # 逐 run 表
    lines.append("## 逐 Run 结果")
    lines.append("")
    lines.append("| " + " | ".join(CSV_HEADER) + " |")
    lines.append("|" + "|".join(["---"] * len(CSV_HEADER)) + "|")
    for r in sorted(rows, key=lambda x: x["run_id"]):
        status_icon = {"success": "✅", "train_failed": "❌", "eval_failed": "⚠️", "postprocess_failed": "⚠️"}.get(r["status"], "?")
        vals = [r.get(k, "") for k in CSV_HEADER]
        vals[3] = f"{status_icon} {vals[3]}"
        lines.append("| " + " | ".join(vals) + " |")
    lines.append("")

    # Group 汇总
    lines.append("## Group 均值 ± 标准差")
    lines.append("")
    lines.append("| Group | N | Mean F1 | Std F1 | Mean Acc | Mean cloudy F1 | Mean rainy F1 | Mean snowy F1 | Mean sunny F1 | Mean s→c | Mean r→c |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    group_stats = {}
    for g, rlist in sorted(groups.items()):
        successful = [r for r in rlist if r["status"] == "success"]
        if len(successful) < 2:
            continue
        f1s = [float(r["macro_f1"]) for r in successful]
        accs = [float(r["accuracy"]) for r in successful]
        cf1s = [float(r["cloudy_f1"]) for r in successful]
        rf1s = [float(r["rainy_f1"]) for r in successful]
        sf1s = [float(r["snowy_f1"]) for r in successful]
        suf1s = [float(r["sunny_f1"]) for r in successful]
        s2c = [float(r["sunny_to_cloudy"]) for r in successful]
        r2c = [float(r["rainy_to_cloudy"]) for r in successful]
        group_stats[g] = {
            "mean_f1": np.mean(f1s), "std_f1": np.std(f1s),
            "mean_acc": np.mean(accs),
            "mean_cloudy": np.mean(cf1s), "mean_rainy": np.mean(rf1s),
            "mean_snowy": np.mean(sf1s), "mean_sunny": np.mean(suf1s),
            "mean_s2c": np.mean(s2c), "mean_r2c": np.mean(r2c),
            "successful": successful,
        }
        lines.append(
            f"| {g} | {len(successful)} | {np.mean(f1s):.4f} | {np.std(f1s):.4f} | "
            f"{np.mean(accs):.2f} | {np.mean(cf1s):.4f} | {np.mean(rf1s):.4f} | "
            f"{np.mean(sf1s):.4f} | {np.mean(suf1s):.4f} | {np.mean(s2c):.4f} | {np.mean(r2c):.4f} |"
        )
    lines.append("")

    # 与 baseline 对比
    lines.append("## 与正式学生模型对比")
    lines.append(f"\n正式学生 baseline: Macro F1={BASELINE_F1}, cloudy F1={BASELINE_CLOUDY_F1}")
    lines.append("")
    lines.append("| Group | Mean F1 | Δ vs baseline | cloudy F1 | Δ cloudy | 建议替换？ |")
    lines.append("|---|---:|---:|---:|---:|---|")
    recommend = None
    for g, stats in sorted(group_stats.items()):
        delta = stats["mean_f1"] - BASELINE_F1
        delta_c = stats["mean_cloudy"] - BASELINE_CLOUDY_F1
        n_above = sum(1 for r in stats["successful"] if float(r["macro_f1"]) >= BASELINE_F1)
        meets = (delta >= 0.003 and delta_c >= 0 and n_above >= 2)
        rec = "✅ 建议替换" if meets else "❌ 不推荐"
        if meets:
            recommend = g
        lines.append(
            f"| {g} | {stats['mean_f1']:.4f} | {delta:+.4f} | "
            f"{stats['mean_cloudy']:.4f} | {delta_c:+.4f} | {rec} |"
        )
    lines.append("")

    # 关键发现
    lines.append("## 关键发现")
    lines.append("")

    # 最佳单 run
    all_success = [r for r in rows if r["status"] == "success"]
    if all_success:
        best_run = max(all_success, key=lambda r: float(r["macro_f1"]))
        best_cloudy_run = max(all_success, key=lambda r: float(r["cloudy_f1"]))
        lines.append(f"- 🏆 最佳单 run: `{best_run['run_id']}` Macro F1={best_run['macro_f1']}")
        lines.append(f"- ☁️ 最佳 cloudy: `{best_cloudy_run['run_id']}` cloudy F1={best_cloudy_run['cloudy_f1']}")
    if group_stats:
        best_group = max(group_stats.items(), key=lambda x: x[1]["mean_f1"])
        best_cloudy_group = max(group_stats.items(), key=lambda x: x[1]["mean_cloudy"])
        lines.append(f"- 🏆 最佳 group mean: `{best_group[0]}` F1={best_group[1]['mean_f1']:.4f}±{best_group[1]['std_f1']:.4f}")
        lines.append(f"- ☁️ 最佳 cloudy group: `{best_cloudy_group[0]}` cloudy F1={best_cloudy_group[1]['mean_cloudy']:.4f}")

    # 结论
    lines.append("")
    lines.append("## 结论")
    lines.append("")
    if recommend:
        lines.append(f"- ✅ **建议替换正式 checkpoint**: group `{recommend}` 满足替换条件")
    else:
        lines.append("- ❌ **不建议替换正式 checkpoint**: 无 group 满足全部替换条件")

    if group_stats:
        s3 = group_stats.get("S3_FEAT_005", {})
        s2 = group_stats.get("S2_FEAT_003", {})
        if s2 and s3:
            feat_winner = "feat=0.03" if s2["mean_f1"] > s3["mean_f1"] else "feat=0.05"
            lines.append(f"- feat=0.03 vs feat=0.05: **{feat_winner}** 更稳 (means: {s2.get('mean_f1',0):.4f} vs {s3.get('mean_f1',0):.4f})")

        s8 = group_stats.get("S8_T4_B4", {})
        if s8 and s3:
            beta_winner = "beta=4" if s8["mean_f1"] > s3["mean_f1"] else "beta=8"
            lines.append(f"- beta=4 vs beta=8: **{beta_winner}** (means: {s8.get('mean_f1',0):.4f} vs {s3.get('mean_f1',0):.4f})")

        f10 = group_stats.get("FORMAL_FEAT010", {})
        if f10:
            lines.append(f"- feat=0.10 mean={f10.get('mean_f1',0):.4f}: {'仍值得保留' if f10.get('mean_f1',0) > BASELINE_F1 else '不推荐，劣于 baseline'}")

    # 失败 runs
    failed = [r for r in rows if r["status"] != "success"]
    if failed:
        lines.append("")
        lines.append("## 失败 Runs")
        for r in failed:
            lines.append(f"- ❌ `{r['run_id']}`: {r.get('notes', 'unknown')}")

    with open(OUTPUT_ROOT / "summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\n最终报告: {OUTPUT_ROOT / 'summary.md'}")


# ============================================================
# 单实验执行
# ============================================================
def run_single(run_def, git_hash):
    rid = run_def["id"]
    run_dir = OUTPUT_ROOT / rid
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'#'*70}")
    print(f"# {rid}  (group={run_def['group']}, seed={run_def['seed']})")
    print(f"{'#'*70}")

    status_info = {"run_id": rid, "status": "running", "started": datetime.now().isoformat()}
    write_status_json(run_dir, status_info)

    metrics = {}
    status = "running"

    try:
        # 1) Config
        run_cfg = ablate_config(run_def, run_dir)
        with open(run_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump({
                "run_id": rid, "group": run_def["group"], "seed": run_def["seed"],
                "git_hash": git_hash, "overrides": run_def["overrides"],
                "full_config": {k: v for k, v in run_cfg.items()
                                if isinstance(v, (int, float, bool, str, list, dict, type(None)))},
            }, f, indent=2, ensure_ascii=False, default=str)

        # 2) Train
        t0 = time.time()
        try:
            run_training(run_cfg)
        except Exception:
            status = "train_failed"
            raise
        print(f"  训练耗时: {(time.time()-t0)/60:.1f} min")

        # 3) Eval
        best_ckpt = run_dir / "best_student.pth"
        if not best_ckpt.exists():
            raise FileNotFoundError(f"Best checkpoint 未生成: {best_ckpt}")

        eval_ok, eval_output = run_eval(str(best_ckpt))
        with open(run_dir / "eval_holdout.txt", "w", encoding="utf-8") as f:
            f.write(eval_output)

        if not eval_ok:
            status = "eval_failed"
            metrics["notes"] = "eval_full.py 返回非零"
            raise RuntimeError("eval_full.py 失败")

        metrics = parse_eval_output(eval_output)

        # 4) Predictions
        try:
            _generate_predictions_simple(str(best_ckpt), run_dir, run_cfg,
                                         None, torch.device(run_cfg["device"]))
        except Exception as pe:
            print(f"  ⚠️ predictions.csv 生成失败: {pe}")
            metrics["notes"] = (metrics.get("notes", "") + " predictions_failed").strip()

        # 5) Metrics & Status
        status = "success"
        metrics["status"] = "success"
        write_status_json(run_dir, {"run_id": rid, "status": "success",
                                     "completed": datetime.now().isoformat(),
                                     "macro_f1": metrics.get("macro_f1", 0)})
        with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False, default=str)

        print(f"  ✅ F1={metrics.get('macro_f1', 0):.4f} Acc={metrics.get('accuracy', 0):.2f}%")

    except Exception as e:
        if status == "running":
            status = "postprocess_failed"  # 训练可能 OK，后处理挂了
        error_msg = traceback.format_exc()
        print(f"\n  ❌ {rid} {status}: {e}")
        traceback.print_exc()
        metrics["notes"] = (metrics.get("notes", "") + f" {status}: {str(e)[:100]}").strip()
        metrics["status"] = status
        with open(run_dir / "error.txt", "w", encoding="utf-8") as f:
            f.write(f"Error at {datetime.now().isoformat()}\n{'='*60}\n{error_msg}")
        write_status_json(run_dir, {"run_id": rid, "status": status, "error": str(e)[:200]})
        try:
            with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2, ensure_ascii=False, default=str)
        except Exception:
            pass

    update_summary(run_def, run_dir, status, metrics)
    return {"id": rid, "status": status, "metrics": metrics}


# ============================================================
# 自检（轻量：不跑训练）
# ============================================================
def self_test():
    """用已有 S8 eval 数据测试 parser 和 summary。"""
    print("=" * 60)
    print("  自检：解析器 + Summary 测试")
    print("=" * 60)

    # Test parser with S8
    s8_eval = ROOT / "results" / "ablations" / "S8_T4_B4" / "eval_holdout.txt"
    if s8_eval.exists():
        txt = s8_eval.read_text(encoding="utf-8")
        m = parse_eval_output(txt)
        print(f"\n  S8 parse: macro_f1={m.get('macro_f1')}, per_class_f1={m.get('per_class_f1')}")
        expected = {"cloudy": 0.7686, "rainy": 0.8566, "snowy": 0.9578, "sunny": 0.8747}
        ok = True
        for cls, exp in expected.items():
            got = m.get("per_class_f1", {}).get(cls, 0)
            if abs(got - exp) > 0.01:
                print(f"    ❌ {cls}: got {got}, expected {exp}")
                ok = False
        if ok:
            print("  ✅ Per-class F1 解析正确")
    else:
        print("  ⚠️ S8 eval_holdout.txt 不存在，跳过 parser 测试")

    # Test all existing ablations
    print("\n  用旧 ablation 数据批量测试 parser...")
    old_root = ROOT / "results" / "ablations"
    for d in sorted(old_root.iterdir()):
        if not d.is_dir():
            continue
        ev = d / "eval_holdout.txt"
        if not ev.exists():
            continue
        txt = ev.read_text(encoding="utf-8")
        m = parse_eval_output(txt)
        pf1 = m.get("per_class_f1", {})
        pf1r = m.get("per_class_f1_from_report", {})
        ok = all(abs(pf1.get(c, 0) - pf1r.get(c, 0)) < 0.01 for c in pf1)
        status = "✅" if ok else "❌ MISMATCH"
        if m.get("macro_f1") and pf1:
            print(f"    {d.name}: {status} F1={m['macro_f1']:.4f} cloudy={pf1.get('cloudy', 0):.4f}")
        if not ok:
            for c in pf1:
                print(f"      {c}: per_class={pf1.get(c,0):.4f} report={pf1r.get(c,0):.4f}")

    # Test summary generation
    print("\n  测试 summary 写入函数...")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    # 创建一个模拟 run 的 summary
    test_def = {"id": "TEST_seed42", "group": "TEST", "seed": 42}
    test_metrics = {
        "macro_f1": 0.8500, "accuracy": 85.00,
        "per_class_f1": {"cloudy": 0.75, "rainy": 0.85, "snowy": 0.95, "sunny": 0.88},
        "per_class_precision": {"cloudy": 0.74, "rainy": 0.84, "snowy": 0.94, "sunny": 0.87},
        "per_class_recall": {"cloudy": 0.76, "rainy": 0.86, "snowy": 0.96, "sunny": 0.89},
        "confusion_rates": {"sunny→cloudy": 0.12, "rainy→cloudy": 0.10, "cloudy→rainy": 0.08, "cloudy→sunny": 0.07},
        "best_epoch": 18,
    }
    update_summary(test_def, OUTPUT_ROOT / "TEST_seed42", "success", test_metrics)
    print("  ✅ Summary 写入成功")
    build_final_report("test")
    print("  ✅ Final report 生成成功")

    print("\n" + "=" * 60)
    print("  自检完成！")
    print("=" * 60)


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="SkyEye Seed Repro Runner v2")
    parser.add_argument("--runs", nargs="*", default=None, help="指定 run ID 列表")
    parser.add_argument("--test-parser", action="store_true", help="仅运行自检")
    args = parser.parse_args()

    if args.test_parser:
        self_test()
        return

    git_hash = get_git_hash()
    print(f"Git: {git_hash}  Python: {sys.executable}  Device: {CONFIG.get('device', '?')}")
    print(f"输出目录: {OUTPUT_ROOT}")
    print(f"Baseline: F1={BASELINE_F1}, cloudy={BASELINE_CLOUDY_F1}")

    # 自检
    self_test()

    # 筛选 runs
    selected = SEED_REPRO_RUNS
    if args.runs:
        valid = {r["id"] for r in SEED_REPRO_RUNS}
        selected = [r for r in SEED_REPRO_RUNS if r["id"] in set(args.runs)]
        missing = set(args.runs) - valid
        if missing:
            print(f"警告: 未知 run ID: {missing}")
        if not selected:
            print("错误: 没有有效的 run")
            sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  实验列表 ({len(selected)} runs)")
    for r in selected:
        print(f"    {r['id']}  group={r['group']}  seed={r['seed']}")
    print(f"{'='*60}")

    for run_def in selected:
        run_single(run_def, git_hash)

    # 最终报告
    build_final_report(git_hash)
    print("\n🎉 全部完成！")


if __name__ == "__main__":
    main()
