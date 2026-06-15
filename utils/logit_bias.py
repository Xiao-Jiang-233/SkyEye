"""教师/学生模型独立的 logit bias 工具。"""

import torch


def get_logit_bias_config(cfg, profile):
    """读取指定模型角色的 bias，兼容旧版 logit_bias 配置。"""
    if profile not in {"teacher", "student"}:
        raise ValueError(f"未知 logit bias profile: {profile}")
    key = f"{profile}_logit_bias"
    if key in cfg:
        return dict(cfg.get(key) or {})
    return dict(cfg.get("logit_bias") or {})


def build_logit_bias(class_names, cfg, profile, device=None):
    """按 active class 顺序构建 logits - bias 使用的张量。"""
    bias = torch.zeros(len(class_names), device=device)
    for class_name, value in get_logit_bias_config(cfg, profile).items():
        if class_name in class_names:
            bias[class_names.index(class_name)] = value
    return bias


def infer_bias_profile(model_name=None, checkpoint_path=None):
    """根据架构或权重文件名推断 teacher/student profile。"""
    text = " ".join(
        part.lower()
        for part in (model_name, checkpoint_path)
        if part
    )
    if (
        "mobilenet" in text
        or "b0" in text
        or "student" in text
        or "distill" in text
    ):
        return "student"
    return "teacher"
