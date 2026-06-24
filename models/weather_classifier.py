# ============ models/weather_classifier.py ============
"""基于 timm 的天气分类模型，支持中间层特征提取用于知识蒸馏。

结构语义对齐 ConvNeXt V2 官方：
  forward_features → forward_head(pre_logits=True) → 预训练 LayerNorm → Linear(num_classes)
"""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class WeatherClassifier(nn.Module):
    """
    通用 timm 天气分类器

    使用 timm 加载预训练骨干，保留预训练最终 LayerNorm，
    仅替换分类 Linear 为指定类别数。通过 forward hook 捕获
    中间层特征，用于知识蒸馏中的特征对齐。

    Args:
        model_name: str — timm 模型名
        num_classes: int — 分类类别数
        pretrained: bool — 是否加载 ImageNet 预训练权重
        drop_path_rate: float — stochastic depth rate (仅训练时生效)
    """

    def __init__(self, model_name="efficientnet_b0", num_classes=6,
                 pretrained=True, drop_path_rate=0.0):
        super().__init__()
        self.model_name = model_name

        # 带完整 timm head 创建模型（含预训练 LayerNorm + 新 Linear）
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_path_rate=drop_path_rate,
        )

        # 仅对新分类 Linear 做小初始化（预训练 LayerNorm 原样保留）
        self._init_head()

        # 记录分类头输入维度
        self.num_features = self.backbone.num_features

        # 中间层特征存储
        self.intermediate_features = {}
        self._capture_features = False
        self._stage_info = self._resolve_stage_info()
        self._register_hooks()

    def _init_head(self):
        """截断正态 × 0.001 初始化新分类 Linear，偏置置零。"""
        head = getattr(self.backbone, "head", None)
        if head is None:
            return
        fc = getattr(head, "fc", getattr(head, "head", None))
        if fc is None or not isinstance(fc, nn.Linear):
            return
        nn.init.trunc_normal_(fc.weight, std=0.02)
        fc.weight.data.mul_(0.001)
        if fc.bias is not None:
            nn.init.zeros_(fc.bias)

    def _resolve_stage_info(self):
        """从 timm feature_info 解析各输出缩放层，按 reduction 去重。"""
        feature_info = getattr(self.backbone, "feature_info", None)
        if feature_info is None:
            raise ValueError(
                f"{self.model_name} 不提供 feature_info，无法用于特征蒸馏"
            )
        if hasattr(feature_info, "get_dicts"):
            entries = feature_info.get_dicts()
        elif hasattr(feature_info, "info"):
            entries = feature_info.info
        else:
            entries = list(feature_info)

        by_reduction = {}
        for entry in entries:
            module_name = entry.get("module")
            channels = entry.get("num_chs")
            reduction = entry.get("reduction")
            if module_name is None or channels is None or reduction is None:
                continue
            by_reduction[int(reduction)] = {
                "key": f"reduction_{int(reduction)}",
                "module": module_name,
                "channels": int(channels),
                "reduction": int(reduction),
            }
        if not by_reduction:
            raise ValueError(
                f"{self.model_name} 的 feature_info 缺少 module/num_chs/reduction"
            )
        return [by_reduction[key] for key in sorted(by_reduction)]

    def _register_hooks(self):
        """按 feature_info 注册通用 forward hook。"""

        def hook_fn(name):
            def fn(_, __, output):
                if self._capture_features:
                    self.intermediate_features[name] = output
            return fn

        for stage in self._stage_info:
            module = self.backbone.get_submodule(stage["module"])
            module.register_forward_hook(hook_fn(stage["key"]))

    def forward(self, x, return_features=False):
        """
        前向传播

        路径：forward_features → forward_head(pre_logits=False)
              即 空间特征 → GAP → 预训练 LayerNorm → Linear(num_classes)

        Args:
            x: Tensor (B,3,H,W)
            return_features: bool — 是否返回中间层特征（KD 时需要）

        Returns:
            if return_features:
                (logits, intermediate_features_dict)
            else:
                logits
        """
        self.intermediate_features = {}
        self._capture_features = return_features

        try:
            features = self.backbone.forward_features(x)
        finally:
            self._capture_features = False

        logits = self.backbone.forward_head(features, pre_logits=False)

        if return_features:
            return logits, self.intermediate_features
        return logits

    def forward_pre_logits(self, x):
        """返回最终 LayerNorm 后的 embedding（用于分析预测熵等）。"""
        features = self.backbone.forward_features(x)
        return self.backbone.forward_head(features, pre_logits=True)

    def get_stage_info(self):
        """返回特征蒸馏使用的 stage 元数据副本。"""
        return [dict(stage) for stage in self._stage_info]
