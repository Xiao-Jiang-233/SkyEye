#!/usr/bin/env python
# ============ scripts/run_kd_ablations.py ============
"""
SkyEye 学生蒸馏消融实验 — 长时间无人驻守实验主控脚本

按实验矩阵依次运行 11 个消融实验（S0-S10），每个实验：
  1. 独立保存 config / checkpoint / metrics / eval 结果
  2. 训练结束后用 eval_full.py 独立评估 best checkpoint
  3. 失败时记录 error.txt，继续下一 run
  4. 逐 run 增量更新 summary.csv 和 summary.md

用法：
    python scripts/run_kd_ablations.py                    # 全部实验
    python scripts/run_kd_ablations.py --runs S0 S1 S2     # 指定 run
    python scripts/run_kd_ablations.py --start-from S3     # 从指定 run 开始
"""

import argparse
import copy
import json
import os
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

# 项目根目录
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
from config import CONFIG
from models.weather_efficientnet import WeatherEfficientNet
from models.distill_wrapper import DistillationTrainer
from data.dataset import create_dataloaders
from utils.checkpoint import seed_everything


# ============================================================
# 实验矩阵定义
# ============================================================

# Phase 1: 独立实验（S0-S7）
PHASE1_RUNS = [
    {
        "id": "S0_CE_ONLY",
        "desc": "纯 CE baseline（无 Teacher）",
        "overrides": {
            "dkd_weight": 0.0,
            "kd_feature_weight": 0.0,
            "dkd_ce_weight": 1.0,
            "feature_schedule": "constant",
        },
    },
    {
        "id": "S1_DKD_ONLY",
        "desc": "DKD only（无 Feature loss）",
        "overrides": {
            "dkd_weight": 1.0,
            "dkd_ce_weight": 1.0,
            "dkd_temperature": 4.0,
            "dkd_alpha": 1.0,
            "dkd_beta": 8.0,
            "kd_feature_weight": 0.0,
            "feature_schedule": "constant",
        },
    },
    {
        "id": "S2_FEAT_003",
        "desc": "DKD + Feature weight=0.03 constant",
        "overrides": {
            "dkd_weight": 1.0,
            "dkd_ce_weight": 1.0,
            "dkd_temperature": 4.0,
            "dkd_alpha": 1.0,
            "dkd_beta": 8.0,
            "kd_feature_weight": 0.03,
            "feature_schedule": "constant",
        },
    },
    {
        "id": "S3_FEAT_005",
        "desc": "DKD + Feature weight=0.05 constant",
        "overrides": {
            "dkd_weight": 1.0,
            "dkd_ce_weight": 1.0,
            "dkd_temperature": 4.0,
            "dkd_alpha": 1.0,
            "dkd_beta": 8.0,
            "kd_feature_weight": 0.05,
            "feature_schedule": "constant",
        },
    },
    {
        "id": "S4_FEAT_010",
        "desc": "DKD + Feature weight=0.10 constant",
        "overrides": {
            "dkd_weight": 1.0,
            "dkd_ce_weight": 1.0,
            "dkd_temperature": 4.0,
            "dkd_alpha": 1.0,
            "dkd_beta": 8.0,
            "kd_feature_weight": 0.10,
            "feature_schedule": "constant",
        },
    },
    {
        "id": "S5_FEAT005_WARM5",
        "desc": "DKD + Feature weight=0.05 warmup 5 epoch",
        "overrides": {
            "dkd_weight": 1.0,
            "dkd_ce_weight": 1.0,
            "dkd_temperature": 4.0,
            "dkd_alpha": 1.0,
            "dkd_beta": 8.0,
            "kd_feature_weight": 0.05,
            "feature_schedule": "warmup",
            "feature_warmup_epochs": 5,
        },
    },
    {
        "id": "S6_FEAT005_DECAY5",
        "desc": "DKD + Feature weight=0.05 decay last 5 epoch",
        "overrides": {
            "dkd_weight": 1.0,
            "dkd_ce_weight": 1.0,
            "dkd_temperature": 4.0,
            "dkd_alpha": 1.0,
            "dkd_beta": 8.0,
            "kd_feature_weight": 0.05,
            "feature_schedule": "decay",
            "feature_decay_epochs": 5,
        },
    },
    {
        "id": "S7_FEAT005_WARM5_DECAY5",
        "desc": "DKD + Feature weight=0.05 warmup+decay 5 epoch",
        "overrides": {
            "dkd_weight": 1.0,
            "dkd_ce_weight": 1.0,
            "dkd_temperature": 4.0,
            "dkd_alpha": 1.0,
            "dkd_beta": 8.0,
            "kd_feature_weight": 0.05,
            "feature_schedule": "warmup_decay",
            "feature_warmup_epochs": 5,
            "feature_decay_epochs": 5,
        },
    },
]


def build_phase2_runs(best_feat_weight, best_feat_schedule, best_feat_warmup, best_feat_decay):
    """根据 Phase 1 结果构建 S8-S10 DKD 参数实验。"""
    base = {
        "dkd_weight": 1.0,
        "dkd_ce_weight": 1.0,
        "kd_feature_weight": best_feat_weight,
        "feature_schedule": best_feat_schedule,
    }
    if best_feat_warmup is not None:
        base["feature_warmup_epochs"] = best_feat_warmup
    if best_feat_decay is not None:
        base["feature_decay_epochs"] = best_feat_decay

    return [
        {
            "id": "S8_T4_B4",
            "desc": f"DKD T=4 β=4 + best feature ({best_feat_schedule} {best_feat_weight})",
            "overrides": {**base, "dkd_temperature": 4.0, "dkd_alpha": 1.0, "dkd_beta": 4.0},
        },
        {
            "id": "S9_T3_B6",
            "desc": f"DKD T=3 β=6 + best feature ({best_feat_schedule} {best_feat_weight})",
            "overrides": {**base, "dkd_temperature": 3.0, "dkd_alpha": 1.0, "dkd_beta": 6.0},
        },
        {
            "id": "S10_T5_B6",
            "desc": f"DKD T=5 β=6 + best feature ({best_feat_schedule} {best_feat_weight})",
            "overrides": {**base, "dkd_temperature": 5.0, "dkd_alpha": 1.0, "dkd_beta": 6.0},
        },
    ]


# ============================================================
# 辅助函数
# ============================================================

def get_git_hash():
    """获取当前 HEAD commit hash（短格式）。"""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, cwd=str(ROOT),
            timeout=10,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return "unknown"


def ablate_config(run_overrides, run_dir):
    """构建实验专用配置（深拷贝基础 CONFIG + 覆盖 + 路径注入）。"""
    cfg = copy.deepcopy(CONFIG)

    # 应用实验覆盖
    for key, value in run_overrides.items():
        cfg[key] = value

    # 注入 run 专属路径
    cfg["distilled_ckpt"] = str(run_dir / "best_student.pth")
    cfg["distill_ckpt_dir"] = str(run_dir / "checkpoints")
    cfg["distill_log_dir"] = str(ROOT / "results" / "tb_results" / run_dir.name)

    return cfg


def run_training(run_cfg, run_dir):
    """使用实验配置执行蒸馏训练。返回 (success, best_f1, best_epoch, metrics_dict)。"""
    device = torch.device(run_cfg["device"])
    print(f"\n{'='*60}")
    print(f"  开始训练 — Device: {device}")
    print(f"{'='*60}")

    seed_everything(run_cfg["seed"])

    # 1) 加载教师
    print(f"Loading teacher: {run_cfg['teacher_model']} ...")
    teacher = WeatherEfficientNet(
        model_name=run_cfg["teacher_model"],
        num_classes=run_cfg["num_classes"],
        pretrained=False,
    ).to(device)
    if run_cfg.get("use_channels_last") and device.type == "cuda":
        teacher = teacher.to(memory_format=torch.channels_last)

    if not os.path.isfile(run_cfg["teacher_ckpt"]):
        raise FileNotFoundError(f"教师 checkpoint 不存在: {run_cfg['teacher_ckpt']}")
    teacher.load_state_dict(torch.load(
        run_cfg["teacher_ckpt"], map_location=device, weights_only=True,
    ))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    print("Teacher loaded and frozen.")

    # 2) 创建学生
    print(f"Creating student: {run_cfg['student_model']} ...")
    student = WeatherEfficientNet(
        model_name=run_cfg["student_model"],
        num_classes=run_cfg["num_classes"],
        pretrained=True,
    ).to(device)
    if run_cfg.get("use_channels_last") and device.type == "cuda":
        student = student.to(memory_format=torch.channels_last)
    print("Student created.")

    # 3) 数据加载
    train_loader, val_loader, _, class_names = create_dataloaders(
        img_size=run_cfg["teacher_img_size"],
        batch_size=run_cfg["kd_batch_size"],
        val_crop_pct=run_cfg["student_crop_pct"],
    )

    # 4) 蒸馏训练
    trainer = DistillationTrainer(teacher, student, device, run_cfg, class_names=class_names)
    trainer.train(train_loader, val_loader)

    # 训练结束后，best checkpoint 已保存到 run_cfg["distilled_ckpt"]
    print(f"\n训练完成！Best checkpoint → {run_cfg['distilled_ckpt']}")
    return True


def run_eval(checkpoint_path, model_name="mobilenetv4_conv_medium.e500_r256_in1k"):
    """调用 eval_full.py 做独立 holdout 评估，返回 (success, output_text)。"""
    script = ROOT / "scripts" / "eval_full.py"
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    cmd = [
        sys.executable,
        str(script),
        str(checkpoint_path),
        "--model", model_name,
    ]
    print(f"  评估命令: {' '.join(cmd)}")
    try:
        result = subprocess.run(
            cmd,
            capture_output=True, text=True,
            cwd=str(ROOT), env=env,
            timeout=600,  # 10 分钟超时
            encoding='utf-8', errors='replace',
        )
        output = (result.stdout or "") + "\n" + (result.stderr or "")
        return result.returncode == 0, output
    except subprocess.TimeoutExpired:
        return False, "EVAL TIMEOUT (10min)"
    except Exception as e:
        return False, f"EVAL ERROR: {e}"


def parse_eval_output(output_text, class_names=None):
    """从 eval_full.py 输出中解析关键指标。"""
    if class_names is None:
        class_names = ["cloudy", "rainy", "snowy", "sunny"]

    metrics = {}
    # Macro F1
    m = re.search(r"Macro F1:\s+([0-9.]+)", output_text)
    if m:
        metrics["macro_f1"] = float(m.group(1))

    # Accuracy
    m = re.search(r"Accuracy:\s+([0-9.]+)%", output_text)
    if m:
        metrics["accuracy"] = float(m.group(1))

    # Per-Class F1 — 锚定在 "Per-Class F1:" 标题后的冒号格式行
    pf1_section = re.search(r"Per-Class F1:\n(.*?)(?:\n\s*\n|\n\s*=)", output_text, re.DOTALL)
    metrics["per_class_f1"] = {}
    if pf1_section:
        for cls_name in class_names:
            m = re.search(rf"{cls_name}\s+:\s+([0-9.]+)", pf1_section.group(1))
            if m:
                metrics["per_class_f1"][cls_name] = float(m.group(1))

    # Per-class precision/recall (from classification_report, multiline anchored)
    metrics["per_class_precision"] = {}
    metrics["per_class_recall"] = {}
    for cls_name in class_names:
        p = re.search(rf"^\s*{cls_name}\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+\d+",
                      output_text, re.MULTILINE)
        if p:
            metrics["per_class_precision"][cls_name] = float(p.group(1))
            metrics["per_class_recall"][cls_name] = float(p.group(2))

    # Confusion matrix parsing
    cm_section = re.search(r"Confusion Matrix.*?\n(.*?)(?:\n\n|\Z)", output_text, re.DOTALL)
    if cm_section:
        cm_lines = cm_section.group(1).strip().split("\n")
        # Try to build confusion dict
        cm_data = {}
        for line in cm_lines:
            parts = line.split()
            if len(parts) >= 5:  # class_name + 4 values
                try:
                    src = parts[0].rstrip(":")
                    vals = [int(v) for v in parts[-4:]]
                    for i, dst in enumerate(class_names):
                        cm_data[f"{src}→{dst}"] = vals[i]
                except (ValueError, IndexError):
                    pass
        metrics["confusion"] = cm_data

    return metrics


def compute_confusion_rates(metrics, class_names):
    """从混淆矩阵计算 confusion rates。"""
    cm = metrics.get("confusion", {})
    rates = {}
    for src in class_names:
        total = sum(cm.get(f"{src}→{dst}", 0) for dst in class_names)
        if total > 0:
            for dst in class_names:
                if src != dst:
                    count = cm.get(f"{src}→{dst}", 0)
                    rates[f"{src}→{dst}"] = count / total
    return rates


def update_summary(run_id, run_dir, status, metrics, eval_output, git_hash):
    """更新 summary.csv 和 summary.md。"""
    summary_csv = ROOT / "results" / "ablations" / "summary.csv"
    summary_md = ROOT / "results" / "ablations" / "summary.md"

    # 提取指标
    mf1 = metrics.get("macro_f1", 0)
    acc = metrics.get("accuracy", 0)
    per_cls = metrics.get("per_class_f1", {})
    cloudy_f1 = per_cls.get("cloudy", 0)
    rainy_f1 = per_cls.get("rainy", 0)
    snowy_f1 = per_cls.get("snowy", 0)
    sunny_f1 = per_cls.get("sunny", 0)

    # 从 update_summary 调用者处获取 confusion rates
    # 这里简化处理

    # CSV
    csv_header = "Run ID,Status,Best Epoch,Macro F1,Acc,cloudy F1,rainy F1,snowy F1,sunny F1,Checkpoint,Notes"
    csv_row = (
        f"{run_id},{status},{metrics.get('best_epoch', '?')},"
        f"{mf1:.4f},{acc:.2f},{cloudy_f1:.4f},{rainy_f1:.4f},"
        f"{snowy_f1:.4f},{sunny_f1:.4f},"
        f"{run_dir.name}/best_student.pth,{metrics.get('notes', '')}"
    )

    # 读取现有 CSV，更新或追加
    existing = {}
    if summary_csv.exists():
        with open(summary_csv, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("Run ID"):
                    continue
                parts = line.strip().split(",", 1)
                if parts:
                    existing[parts[0]] = line.strip()

    existing[run_id] = csv_row
    with open(summary_csv, "w", encoding="utf-8") as f:
        f.write(csv_header + "\n")
        # 按 run_id 排序
        for rid in sorted(existing.keys()):
            f.write(existing[rid] + "\n")

    # MD
    md_lines = [
        "# SkyEye 学生蒸馏消融实验 — 结果汇总",
        f"\n生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Git commit: `{git_hash}`",
        "",
        "| Run ID | Status | Best Epoch | Macro F1 | Acc | cloudy F1 | rainy F1 | snowy F1 | sunny F1 | sunny→cloudy | rainy→cloudy | Notes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for rid in sorted(existing.keys()):
        # Re-parse the CSV row to build MD row
        parts = existing[rid].split(",")
        if len(parts) >= 10:
            md_lines.append(
                f"| {parts[0]} | {parts[1]} | {parts[2]} | {parts[3]} | {parts[4]} | "
                f"{parts[5]} | {parts[6]} | {parts[7]} | {parts[8]} | - | - | {parts[9] if len(parts) > 9 else ''} |"
            )

    with open(summary_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")


def save_metrics_json(run_dir, metrics, eval_output):
    """保存完整的 metrics.json。"""
    metrics_path = run_dir / "metrics.json"
    data = {
        "run_id": run_dir.name,
        "timestamp": datetime.now().isoformat(),
        **metrics,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


def save_eval_output(run_dir, eval_output):
    """保存 eval_full.py 的完整输出。"""
    eval_path = run_dir / "eval_holdout.txt"
    with open(eval_path, "w", encoding="utf-8") as f:
        f.write(eval_output)


def save_error(run_dir, error_msg):
    """保存错误信息。"""
    error_path = run_dir / "error.txt"
    with open(error_path, "w", encoding="utf-8") as f:
        f.write(f"Error at {datetime.now().isoformat()}\n")
        f.write("=" * 60 + "\n")
        f.write(error_msg)


def pick_best_feature_config(phase1_results):
    """从 S2-S7 结果中选出 Macro F1 最高的 feature 配置。"""
    best_run = None
    best_f1 = 0.0
    for result in phase1_results:
        rid = result["id"]
        if rid.startswith("S2") or rid.startswith("S3") or rid.startswith("S4") or \
           rid.startswith("S5") or rid.startswith("S6") or rid.startswith("S7"):
            f1 = result.get("macro_f1", 0)
            if f1 > best_f1:
                best_f1 = f1
                best_run = result

    if best_run is None:
        # fallback: 使用 S3 (FEAT_005 constant)
        return 0.05, "constant", None, None

    overrides = best_run.get("overrides", {})
    return (
        overrides.get("kd_feature_weight", 0.05),
        overrides.get("feature_schedule", "constant"),
        overrides.get("feature_warmup_epochs"),
        overrides.get("feature_decay_epochs"),
    )


# ============================================================
# 主循环
# ============================================================

def run_single_experiment(run_def, git_hash):
    """运行单个消融实验。返回结果 dict。"""
    run_id = run_def["id"]
    run_dir = ROOT / "results" / "ablations" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'#'*70}")
    print(f"# 实验 {run_id}: {run_def['desc']}")
    print(f"# 输出目录: {run_dir}")
    print(f"{'#'*70}")

    result = {
        "id": run_id,
        "desc": run_def["desc"],
        "overrides": run_def["overrides"],
        "status": "running",
        "macro_f1": 0.0,
        "accuracy": 0.0,
        "best_epoch": "?",
        "notes": "",
    }

    try:
        # 1) 构建配置并写入 config.json
        run_cfg = ablate_config(run_def["overrides"], run_dir)
        config_path = run_dir / "config.json"
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump({
                "run_id": run_id,
                "desc": run_def["desc"],
                "git_hash": git_hash,
                "overrides": run_def["overrides"],
                "full_config": {k: str(v) if not isinstance(v, (int, float, bool, str, list, dict, type(None))) else v
                                for k, v in run_cfg.items()},
            }, f, indent=2, ensure_ascii=False, default=str)

        # 2) 执行训练
        t0 = time.time()
        run_training(run_cfg, run_dir)
        elapsed = time.time() - t0
        print(f"\n  训练耗时: {elapsed/60:.1f} min")

        # 3) 独立 holdout 评估
        print(f"\n  开始独立 holdout 评估...")
        best_ckpt = run_dir / "best_student.pth"
        if not best_ckpt.exists():
            raise FileNotFoundError(f"Best checkpoint 未生成: {best_ckpt}")

        eval_ok, eval_output = run_eval(str(best_ckpt))
        save_eval_output(run_dir, eval_output)

        if eval_ok:
            metrics = parse_eval_output(eval_output)
            result["macro_f1"] = metrics.get("macro_f1", 0.0)
            result["accuracy"] = metrics.get("accuracy", 0.0)
            result["per_class_f1"] = metrics.get("per_class_f1", {})
            result["per_class_precision"] = metrics.get("per_class_precision", {})
            result["per_class_recall"] = metrics.get("per_class_recall", {})
            result["confusion"] = metrics.get("confusion", {})
            result["status"] = "success"
            save_metrics_json(run_dir, {**result, "eval_output": eval_output}, eval_output)
            print(f"  评估完成: Macro F1={result['macro_f1']:.4f}, Acc={result['accuracy']:.2f}%")
        else:
            result["status"] = "eval_failed"
            result["notes"] = "eval_full.py 执行失败"
            save_error(run_dir, eval_output)
            save_metrics_json(run_dir, result, eval_output)
            print(f"  ⚠️ 评估失败！")

    except Exception as e:
        error_msg = traceback.format_exc()
        print(f"\n  ❌ 实验 {run_id} 失败！")
        print(error_msg)
        result["status"] = "failed"
        result["notes"] = str(e)[:200]
        save_error(run_dir, error_msg)
        save_metrics_json(run_dir, result, error_msg)

    # 更新 summary
    update_summary(run_id, run_dir, result["status"], result, "", git_hash)
    return result


def main():
    parser = argparse.ArgumentParser(description="SkyEye KD 消融实验主控")
    parser.add_argument("--runs", nargs="*", default=None,
                        help="指定运行的实验 ID 列表（默认全部）")
    parser.add_argument("--start-from", default=None,
                        help="从指定 run_id 开始（跳过之前的）")
    parser.add_argument("--phase1-only", action="store_true",
                        help="仅运行 Phase 1 (S0-S7)")
    args = parser.parse_args()

    git_hash = get_git_hash()
    print(f"Git commit: {git_hash}")
    print(f"Python: {sys.executable}")
    print(f"Device: {CONFIG['device']}")

    # 确保输出根目录存在
    (ROOT / "results" / "ablations").mkdir(parents=True, exist_ok=True)

    # 构建运行列表
    all_phase1 = [r["id"] for r in PHASE1_RUNS]
    if args.runs:
        # 筛选指定 run
        selected = [r for r in PHASE1_RUNS if r["id"] in args.runs]
    elif args.start_from:
        # 从指定 run 开始
        try:
            idx = all_phase1.index(args.start_from)
            selected = PHASE1_RUNS[idx:]
        except ValueError:
            print(f"错误: 未找到 run_id={args.start_from}")
            sys.exit(1)
    else:
        selected = list(PHASE1_RUNS)

    print(f"\n{'='*60}")
    print(f"  Phase 1 实验列表 ({len(selected)} runs):")
    for r in selected:
        print(f"    {r['id']}: {r['desc']}")
    print(f"{'='*60}")

    # ============ Phase 1: S0-S7 ============
    phase1_results = []
    for run_def in selected:
        result = run_single_experiment(run_def, git_hash)
        phase1_results.append(result)

        if result["status"] == "failed":
            print(f"  ⚠️ {run_def['id']} 失败，继续下一实验...")
        elif result["status"] == "eval_failed":
            print(f"  ⚠️ {run_def['id']} 评估失败，继续下一实验...")

    if args.phase1_only:
        print("\n" + "=" * 60)
        print("  Phase 1 完成！（--phase1-only 模式）")
        print("=" * 60)
        print_summary_highlights(phase1_results)
        return

    # ============ Phase 2: S8-S10 (基于 Phase 1 最优 feature 配置) ============
    print(f"\n{'='*60}")
    print(f"  Phase 2: 分析 Phase 1 结果，选择最佳 feature 配置...")
    print(f"{'='*60}")

    # 查找 S2-S7 中成功的 run
    feat_runs = [r for r in phase1_results
                 if r["id"] in ["S2_FEAT_003", "S3_FEAT_005", "S4_FEAT_010",
                                "S5_FEAT005_WARM5", "S6_FEAT005_DECAY5",
                                "S7_FEAT005_WARM5_DECAY5"]
                 and r["status"] == "success"]

    if feat_runs:
        best_feat = max(feat_runs, key=lambda r: r.get("macro_f1", 0))
        print(f"  最佳 Feature 实验: {best_feat['id']} (Macro F1={best_feat.get('macro_f1', 0):.4f})")
        overrides = best_feat.get("overrides", {})
        best_fw = overrides.get("kd_feature_weight", 0.05)
        best_fs = overrides.get("feature_schedule", "constant")
        best_fwu = overrides.get("feature_warmup_epochs")
        best_fde = overrides.get("feature_decay_epochs")
    else:
        print("  ⚠️ 无成功的 feature 实验，使用默认 S3 配置")
        best_fw, best_fs, best_fwu, best_fde = 0.05, "constant", None, None

    phase2_runs = build_phase2_runs(best_fw, best_fs, best_fwu, best_fde)

    # 过滤 Phase 2 runs
    if args.runs:
        phase2_runs = [r for r in phase2_runs if r["id"] in args.runs]
    if args.start_from:
        # 使用 Phase 1 ID 列表做索引比较，避免字典序陷阱（S10 < S5）
        _p2_ids = [r["id"] for r in phase2_runs]
        _s_idx = None
        for _i, _rid in enumerate(_p2_ids):
            if _rid.startswith(args.start_from):
                _s_idx = _i
                break
        if _s_idx is not None:
            phase2_runs = phase2_runs[_s_idx:]
        # 精确匹配不到则保留全部

    print(f"\n  Phase 2 实验列表 ({len(phase2_runs)} runs):")
    for r in phase2_runs:
        print(f"    {r['id']}: {r['desc']}")

    phase2_results = []
    for run_def in phase2_runs:
        result = run_single_experiment(run_def, git_hash)
        phase2_results.append(result)
        if result["status"] == "failed":
            print(f"  ⚠️ {run_def['id']} 失败，继续下一实验...")

    # ============ 最终汇总 ============
    all_results = phase1_results + phase2_results
    print("\n" + "=" * 60)
    print("  🎉 全部消融实验完成！")
    print("=" * 60)
    print_summary_highlights(all_results)

    # 写入最终汇总
    write_final_summary(all_results, git_hash)


def print_summary_highlights(results):
    """打印关键发现。"""
    successful = [r for r in results if r["status"] == "success"]
    failed = [r for r in results if r["status"] != "success"]

    if successful:
        best_overall = max(successful, key=lambda r: r.get("macro_f1", 0))
        best_cloudy = max(successful, key=lambda r: r.get("per_class_f1", {}).get("cloudy", 0))

        print(f"\n  成功: {len(successful)}/{len(results)} runs")
        print(f"  失败: {len(failed)}/{len(results)} runs")
        print(f"\n  🏆 最佳 Macro F1: {best_overall['id']} = {best_overall.get('macro_f1', 0):.4f}")
        print(f"  ☁️ 最佳 cloudy F1: {best_cloudy['id']} = {best_cloudy.get('per_class_f1', {}).get('cloudy', 0):.4f}")

    if failed:
        print(f"\n  ❌ 失败 runs:")
        for r in failed:
            print(f"    {r['id']}: {r.get('notes', 'unknown error')}")


def write_final_summary(results, git_hash):
    """写入最终详细汇总。"""
    summary_path = ROOT / "results" / "ablations" / "summary.md"
    successful = [r for r in results if r["status"] == "success"]
    failed = [r for r in results if r["status"] != "success"]

    lines = [
        "# SkyEye 学生蒸馏消融实验 — 最终报告",
        f"\n生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Git commit: `{git_hash}`",
        "",
        "## 完成状态",
        f"- 成功: {len(successful)}/{len(results)}",
        f"- 失败: {len(failed)}/{len(results)}",
        "",
        "## 结果汇总表",
        "",
        "| Run ID | Status | Macro F1 | Acc | cloudy F1 | rainy F1 | snowy F1 | sunny F1 | sunny→cloudy | rainy→cloudy | Notes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for r in sorted(results, key=lambda x: x["id"]):
        pcf = r.get("per_class_f1", {})
        status_icon = {"success": "✅", "failed": "❌", "eval_failed": "⚠️"}.get(r["status"], "?")
        lines.append(
            f"| {r['id']} | {status_icon} | {r.get('macro_f1', 0):.4f} | {r.get('accuracy', 0):.2f}% | "
            f"{pcf.get('cloudy', 0):.4f} | {pcf.get('rainy', 0):.4f} | "
            f"{pcf.get('snowy', 0):.4f} | {pcf.get('sunny', 0):.4f} | "
            f"- | - | {r.get('notes', '')} |"
        )

    if successful:
        best_overall = max(successful, key=lambda r: r.get("macro_f1", 0))
        best_cloudy = max(successful, key=lambda r: r.get("per_class_f1", {}).get("cloudy", 0))

        lines += [
            "",
            "## 关键发现",
            "",
            f"- 🏆 **最佳 Macro F1**: `{best_overall['id']}` = {best_overall.get('macro_f1', 0):.4f}",
            f"- ☁️ **最佳 cloudy F1**: `{best_cloudy['id']}` = {best_cloudy.get('per_class_f1', {}).get('cloudy', 0):.4f}",
            "",
            "### 实验配置对比",
        ]

        # 列出 CE-only vs DKD-only vs best KD
        ce = next((r for r in results if r["id"] == "S0_CE_ONLY"), None)
        dkd = next((r for r in results if r["id"] == "S1_DKD_ONLY"), None)
        if ce and dkd:
            lines.append(f"- CE-only baseline: Macro F1={ce.get('macro_f1',0):.4f}")
            lines.append(f"- DKD-only: Macro F1={dkd.get('macro_f1',0):.4f}")
            if dkd.get("macro_f1", 0) > ce.get("macro_f1", 0):
                delta = dkd["macro_f1"] - ce["macro_f1"]
                lines.append(f"- DKD 相对 CE 提升: +{delta:.4f}")
            if best_overall["id"] not in ("S0_CE_ONLY", "S1_DKD_ONLY"):
                lines.append(f"- 最佳 KD 相对 DKD-only 提升: +{best_overall['macro_f1'] - dkd['macro_f1']:.4f}")

    if failed:
        lines += [
            "",
            "## 失败实验",
        ]
        for r in failed:
            lines.append(f"- ❌ **{r['id']}**: {r.get('notes', 'unknown')}")

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\n最终报告已写入: {summary_path}")


if __name__ == "__main__":
    main()
