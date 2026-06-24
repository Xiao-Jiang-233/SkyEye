"""模型评估指标：混淆矩阵 → Macro F1、Accuracy、Per-Class F1"""
import numpy as np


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


"""模型评估指标：混淆矩阵 → Macro F1、Accuracy、Per-Class F1"""
import numpy as np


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

