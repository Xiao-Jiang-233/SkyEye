"""训练与蒸馏共用的 checkpoint 工具。"""

import os
import random
import tempfile

import numpy as np
import torch
import torch.nn as nn

TRAINING_BACKUP_VERSION = 2


def unwrap_model(model):
    """解开 DataParallel/torch.compile 包装，返回底层模型。"""
    while True:
        if isinstance(model, nn.DataParallel):
            model = model.module
            continue
        if hasattr(model, "_orig_mod"):
            model = model._orig_mod
            continue
        return model


def seed_everything(seed):
    """初始化 Python、NumPy、PyTorch 与 CUDA 随机数。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_torch_save(payload, path):
    """先写同目录临时文件，再原子替换目标 checkpoint。"""
    path = os.path.abspath(path)
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)

    fd, temp_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(path)}.",
        suffix=".tmp",
        dir=parent,
    )
    os.close(fd)

    try:
        torch.save(payload, temp_path)
        if os.path.getsize(temp_path) == 0:
            raise OSError(f"checkpoint 临时文件为空: {temp_path}")
        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def atomic_save_state_dict(model, path):
    """原子保存解包后的模型 state_dict。"""
    atomic_torch_save(unwrap_model(model).state_dict(), path)


def capture_random_state():
    """保存可由 weights_only=True 安全加载的随机数状态。"""
    numpy_state = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": numpy_state[0],
            "state": torch.from_numpy(numpy_state[1].copy()),
            "pos": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_random_state(state):
    """恢复 Python、NumPy、PyTorch 和 CUDA 随机数状态。"""
    if not state:
        return

    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state((
        numpy_state["bit_generator"],
        numpy_state["state"].cpu().numpy(),
        numpy_state["pos"],
        numpy_state["has_gauss"],
        numpy_state["cached_gaussian"],
    ))
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state.get("cuda"):
        torch.cuda.set_rng_state_all([
            cuda_state.cpu() for cuda_state in state["cuda"]
        ])


def capture_dataloader_state(*loaders):
    """保存 DataLoader generator 状态，用于恢复 shuffle/worker seed。"""
    states = []
    for loader in loaders:
        generator = getattr(loader, "generator", None)
        states.append(
            generator.get_state()
            if generator is not None
            else None
        )
    return states


def restore_dataloader_state(states, *loaders):
    """恢复 DataLoader generator 状态。"""
    if states is None:
        return
    if len(states) != len(loaders):
        raise RuntimeError("DataLoader 状态数量与当前 loader 数量不一致")
    for state, loader in zip(states, loaders):
        if state is None:
            continue
        generator = getattr(loader, "generator", None)
        if generator is None:
            raise RuntimeError("备份包含 DataLoader 状态，但当前 loader 无 generator")
        generator.set_state(state.cpu())


def load_training_backup(path, device, expected_kind):
    """加载并校验训练周期备份。"""
    if not path:
        return None
    if not os.path.isfile(path):
        raise FileNotFoundError(f"训练周期备份不存在: {path}")

    backup = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(backup, dict):
        raise RuntimeError(f"不是有效的训练周期备份: {path}")
    if backup.get("backup_version") != TRAINING_BACKUP_VERSION:
        raise RuntimeError(
            f"不支持的训练周期备份版本: {backup.get('backup_version')}"
        )
    if backup.get("kind") != expected_kind:
        raise RuntimeError(
            f"训练周期备份类型不匹配: "
            f"expected={expected_kind}, actual={backup.get('kind')}"
        )
    return backup


def prune_training_backups(directory, prefix, keep):
    """仅保留指定前缀最新的若干训练周期备份。"""
    if keep <= 0 or not os.path.isdir(directory):
        return

    backups = sorted(
        (
            os.path.join(directory, name)
            for name in os.listdir(directory)
            if name.startswith(prefix) and name.endswith(".pth")
        ),
        key=os.path.getmtime,
        reverse=True,
    )
    for old_path in backups[keep:]:
        os.remove(old_path)
