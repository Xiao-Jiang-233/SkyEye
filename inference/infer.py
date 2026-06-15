# ============ inference/infer.py ============
"""单张/批量推理脚本

加载优先顺序：INT8 ONNX → FP32 ONNX → PyTorch 权重
Logit bias 已烘焙在 ONNX 模型中（导出时通过 LogitBiasWrapper），
PyTorch 回退路径手动应用 bias，与训练时验证行为一致。
"""
import os
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode

from config import CONFIG
from utils.artifacts import validate_deployment_artifact
from utils.logit_bias import build_logit_bias


def _get_transform(img_size=256, crop_pct=0.95):
    """获取推理用 transform"""
    return transforms.Compose([
        transforms.Resize(
            int(round(img_size / crop_pct)),
            interpolation=InterpolationMode.BICUBIC,
        ),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


class ONNXPredictor:
    """ONNX Runtime 推理包装器，提供与 nn.Module 兼容的调用接口。

    输出 logits 已通过烘焙在 ONNX 图中的 bias 调整（logits - bias），
    与训练时验证行为一致。
    """

    def __init__(self, session):
        self.session = session
        self.input_name = session.get_inputs()[0].name

    def __call__(self, tensor):
        """tensor: (1, 3, H, W) on CPU → logits: (1, C)"""
        np_input = tensor.cpu().numpy().astype(np.float32)
        outputs = self.session.run(None, {self.input_name: np_input})
        return torch.from_numpy(outputs[0])

    def eval(self):
        return self

    def to(self, device):
        return self

    def parameters(self):
        return iter([torch.tensor(0.0)])


class PyTorchPredictor:
    """PyTorch 推理包装器（兜底路径），手动应用 logit bias。

    注意：ONNX 路径中 bias 已烘焙在模型图中，此处仅用于 PyTorch 回退。
    """

    def __init__(self, module, device, bias_tensor):
        self.module = module
        self._device = device
        self.bias = bias_tensor.to(device) if bias_tensor is not None else None

    def __call__(self, tensor):
        logits = self.module(tensor.to(self._device))
        if self.bias is not None:
            logits = logits - self.bias.unsqueeze(0)
        return logits.cpu()

    def eval(self):
        self.module.eval()
        return self

    def to(self, device):
        self._device = device
        self.module.to(device)
        if self.bias is not None:
            self.bias = self.bias.to(device)
        return self

    def parameters(self):
        return self.module.parameters()


def load_model(model_path=None, device=None):
    """
    加载推理模型

    优先级：INT8 ONNX → FP32 ONNX → PyTorch 权重
    返回一个可调用的 predictor（ONNXPredictor 或 PyTorchPredictor）。

    Args:
        model_path: str — 权重文件路径（仅 PyTorch 回退时使用）
        device: str — 设备（仅 PyTorch 回退时使用）

    Returns:
        predictor, device_str
    """
    cfg = CONFIG
    device = device or cfg.get("inference_device", "cpu")
    onnx_path = cfg["onnx_path"]
    int8_path = cfg["onnx_int8_path"]
    use_int8 = cfg.get("use_int8_quantization", False)
    import onnxruntime as ort

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = cfg.get(
        "ort_intra_op_num_threads",
        4,
    )
    session_options.inter_op_num_threads = cfg.get(
        "ort_inter_op_num_threads",
        1,
    )
    session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session_options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    # 显式指定 model_path → 跳过 ONNX，直接走 PyTorch 路径
    explicit_path = model_path is not None
    invalid_onnx_reasons = []

    # 1) 尝试 INT8 ONNX（仅 model_path 未显式指定时）
    if not explicit_path and use_int8 and os.path.exists(int8_path):
        valid, reasons, _ = validate_deployment_artifact(
            cfg,
            int8_path,
            "int8",
        )
        if valid:
            session = ort.InferenceSession(
                int8_path,
                sess_options=session_options,
                providers=["CPUExecutionProvider"],
            )
            print(f"Model loaded: {int8_path}  (ONNX INT8)")
            return ONNXPredictor(session), "cpu"
        invalid_onnx_reasons.extend(reasons)
        print(f"[警告] 跳过过期 INT8 ONNX: {'; '.join(reasons)}")

    # 2) 尝试 FP32 ONNX（仅 model_path 未显式指定时）
    if not explicit_path and os.path.exists(onnx_path):
        valid, reasons, _ = validate_deployment_artifact(
            cfg,
            onnx_path,
            "fp32",
        )
        if valid:
            session = ort.InferenceSession(
                onnx_path,
                sess_options=session_options,
                providers=["CPUExecutionProvider"],
            )
            print(f"Model loaded: {onnx_path}  (ONNX FP32)")
            return ONNXPredictor(session), "cpu"
        invalid_onnx_reasons.extend(reasons)
        print(f"[警告] 跳过过期 FP32 ONNX: {'; '.join(reasons)}")

    # 3) PyTorch 回退（显式路径或 ONNX 不存在时）
    from models.weather_efficientnet import WeatherEfficientNet

    model_path = model_path or cfg["distilled_ckpt"]
    if not os.path.isfile(model_path):
        detail = (
            f"；ONNX 校验失败: {'; '.join(invalid_onnx_reasons)}"
            if invalid_onnx_reasons
            else ""
        )
        raise FileNotFoundError(
            f"未找到可用 ONNX 模型或 PyTorch 权重: {model_path}{detail}"
        )
    model = WeatherEfficientNet(
        model_name=cfg["student_model"],
        num_classes=cfg["num_classes"],
        pretrained=False,
    )
    model.load_state_dict(torch.load(
        model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    bias = build_logit_bias(
        cfg["active_class_names"],
        cfg,
        "student",
    )
    print(f"Model loaded: {model_path}  (PyTorch fallback)")
    return PyTorchPredictor(model, device, bias), device


@torch.no_grad()
def predict_image(image_path, model=None, device=None):
    """
    对单张图片进行预测

    Args:
        image_path: str — 图片路径
        model: nn.Module/ONNXPredictor/PyTorchPredictor — 如为 None 则自动加载
        device: str

    Returns:
        dict: {prediction, confidence, top_k}
    """
    if model is None:
        model, device = load_model()
    elif device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = "cpu"

    with Image.open(image_path) as image:
        img = image.convert("RGB")
    transform = _get_transform(
        CONFIG["student_img_size"],
        CONFIG["student_crop_pct"],
    )
    tensor = transform(img).unsqueeze(0)

    logits = _predict_logits(model, tensor, device)
    probs = torch.softmax(logits, dim=1)

    top_k = min(3, probs.size(1))
    top_probs, top_indices = torch.topk(probs, top_k, dim=1)

    return {
        "prediction": CONFIG["active_class_names"][top_indices[0][0].item()],
        "confidence": top_probs[0][0].item(),
        "top_k": [
            (CONFIG["active_class_names"][idx.item()], prob.item())
            for idx, prob in zip(top_indices[0], top_probs[0])
        ],
    }


def _predict_logits(model, tensor, device):
    """兼容 predictor 包装器和直接传入的 nn.Module。"""
    if isinstance(model, (ONNXPredictor, PyTorchPredictor)):
        return model(tensor)
    logits = model(tensor.to(device))
    return logits.detach().cpu()


def _format_batch_results(probs, paths):
    top_k = min(3, probs.size(1))
    top_probs, top_indices = torch.topk(probs, top_k, dim=1)
    class_names = CONFIG["active_class_names"]
    results = []
    for row, path in enumerate(paths):
        results.append({
            "prediction": class_names[top_indices[row, 0].item()],
            "confidence": top_probs[row, 0].item(),
            "top_k": [
                (
                    class_names[index.item()],
                    probability.item(),
                )
                for index, probability in zip(
                    top_indices[row],
                    top_probs[row],
                )
            ],
            "path": path,
        })
    return results


@torch.no_grad()
def predict_batch(
    image_paths,
    model=None,
    device=None,
    batch_size=None,
):
    """
    批量预测

    Args:
        image_paths: list[str] — 图片路径列表
        model: nn.Module/ONNXPredictor/PyTorchPredictor
        device: str
        batch_size: int — 每次推理的图片数；默认读取 inference_batch_size

    Returns:
        list[dict]: 每张图片的预测结果
    """
    if model is None:
        model, device = load_model()
    elif device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = "cpu"

    image_paths = list(image_paths)
    if not image_paths:
        return []
    batch_size = batch_size or CONFIG.get("inference_batch_size", 16)
    if batch_size <= 0:
        raise ValueError("batch_size 必须大于 0")

    transform = _get_transform(
        CONFIG["student_img_size"],
        CONFIG["student_crop_pct"],
    )
    results = []
    for start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[start:start + batch_size]
        tensors = []
        for path in batch_paths:
            with Image.open(path) as image:
                tensors.append(transform(image.convert("RGB")))
        batch_tensor = torch.stack(tensors)
        logits = _predict_logits(model, batch_tensor, device)
        probs = torch.softmax(logits, dim=1)
        results.extend(_format_batch_results(probs, batch_paths))

    return results


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        result = predict_image(image_path)
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print("Top 3:")
        for name, prob in result['top_k']:
            print(f"  {name}: {prob:.4f}")
    else:
        print("Usage: python -m inference.infer <image_path>")
