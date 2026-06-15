"""训练 holdout 分层切分。"""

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
