"""模型评估指标：Macro F1、混淆矩阵、分类报告"""
import numpy as np
from sklearn.metrics import f1_score, confusion_matrix, classification_report


def compute_metrics(all_labels, all_preds, class_names):
    """
    计算多分类评估指标

    Args:
        all_labels: list[int] — 真实标签列表
        all_preds: list[int] — 预测标签列表
        class_names: list[str] — 类别名称列表

    Returns:
        dict: {f1, accuracy, confusion_matrix, report}
    """
    labels_arr = np.array(all_labels)
    preds_arr = np.array(all_preds)
    label_indices = np.arange(len(class_names))

    f1 = f1_score(
        labels_arr,
        preds_arr,
        labels=label_indices,
        average='macro',
        zero_division=0,
    )
    per_class_f1 = f1_score(
        labels_arr,
        preds_arr,
        labels=label_indices,
        average=None,
        zero_division=0,
    )
    accuracy = (preds_arr == labels_arr).mean() * 100
    cm = confusion_matrix(labels_arr, preds_arr, labels=label_indices)
    report = classification_report(
        labels_arr, preds_arr,
        labels=label_indices,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    # 构建 per-class F1 字典
    per_class_f1_dict = dict(zip(class_names, per_class_f1))

    return {
        "f1": f1,
        "per_class_f1": per_class_f1_dict,
        "accuracy": accuracy,
        "confusion_matrix": cm,
        "report": report,
    }


def print_metrics(metrics):
    """格式化打印评估指标"""
    print(f"\n{'='*50}")
    print(f"Macro F1 Score:  {metrics['f1']:.4f}")
    print(f"Accuracy:        {metrics['accuracy']:.2f}%")
    print(f"{'='*50}")
    print("Per-Class F1:")
    for cls_name, f1_val in metrics["per_class_f1"].items():
        print(f"  {cls_name:<15s}: {f1_val:.4f}")
    print(f"{'='*50}")
    print("Classification Report:")
    print(metrics["report"])
    print(f"{'='*50}")
    print("Confusion Matrix:")
    print(metrics["confusion_matrix"])
    print(f"{'='*50}\n")


def metrics_from_confusion(confusion, class_names):
    """从普通或加权混淆矩阵计算稳定的分类指标。"""
    confusion = np.asarray(confusion, dtype=np.float64)
    diagonal = np.diag(confusion)
    true_totals = confusion.sum(axis=1)
    pred_totals = confusion.sum(axis=0)

    precision = np.divide(
        diagonal,
        pred_totals,
        out=np.zeros_like(diagonal),
        where=pred_totals > 0,
    )
    recall = np.divide(
        diagonal,
        true_totals,
        out=np.zeros_like(diagonal),
        where=true_totals > 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(diagonal),
        where=(precision + recall) > 0,
    )
    total = confusion.sum()
    accuracy = float(diagonal.sum() / total * 100) if total > 0 else 0.0

    return {
        "f1_macro": float(f1.mean()),
        "accuracy": accuracy,
        "per_class_f1": dict(zip(class_names, f1.tolist())),
        "per_class_precision": dict(zip(class_names, precision.tolist())),
        "per_class_recall": dict(zip(class_names, recall.tolist())),
        "confusion_matrix": confusion,
    }


def confusion_rate(metrics, source_name, target_name, class_names):
    """返回 source 被预测为 target 的比例。"""
    if source_name not in class_names or target_name not in class_names:
        return 0.0
    source_idx = class_names.index(source_name)
    target_idx = class_names.index(target_name)
    matrix = metrics["confusion_matrix"]
    source_total = matrix[source_idx].sum()
    if source_total == 0:
        return 0.0
    return float(matrix[source_idx, target_idx] / source_total)

