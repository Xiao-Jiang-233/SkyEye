"""训练 holdout 与 bias calibration/evaluation 分层切分。"""

import numpy as np
from sklearn.model_selection import train_test_split


def split_train_val_indices(targets, val_split, seed):
    """返回与训练一致的分层 train/val 索引。"""
    targets = np.asarray(targets)
    indices = np.arange(len(targets))
    return train_test_split(
        indices,
        test_size=val_split,
        stratify=targets,
        random_state=seed,
    )


def split_bias_holdout_indices(
    targets,
    val_split,
    train_seed,
    calibration_fraction,
    bias_seed,
):
    """将训练 holdout 再分为 bias calibration 与独立 evaluation。"""
    if not 0 < calibration_fraction < 1:
        raise ValueError("bias_calibration_fraction 必须位于 (0, 1)")
    _, val_indices = split_train_val_indices(
        targets,
        val_split,
        train_seed,
    )
    targets = np.asarray(targets)
    calibration_indices, evaluation_indices = train_test_split(
        val_indices,
        train_size=calibration_fraction,
        stratify=targets[val_indices],
        random_state=bias_seed,
    )
    return calibration_indices, evaluation_indices
