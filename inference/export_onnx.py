# ============ inference/export_onnx.py ============
"""
ONNX 模型导出 + 可选 INT8 量化 + CPU 推理测速

默认流程：PyTorch → ONNX FP32 → CPU Benchmark
输出：results/weather_model.onnx, results/weather_model_int8.onnx
"""
import os

import torch
import onnx
import onnxruntime as ort
import numpy as np
import time

import torch.nn as nn

from config import CONFIG
from models.weather_efficientnet import WeatherEfficientNet
from utils.artifacts import (
    artifact_metadata,
    create_manifest,
    load_manifest,
    write_manifest,
)
from utils.logit_bias import build_logit_bias, get_logit_bias_config


class LogitBiasWrapper(nn.Module):
    """将 logit bias 烘焙到模型图中（logits - bias），确保 ONNX 导出包含 bias 逻辑。"""

    def __init__(self, model, bias):
        super().__init__()
        self.model = model
        self.register_buffer('bias', bias)

    def forward(self, x):
        return self.model(x) - self.bias


def export_to_onnx(model_path, onnx_path=None):
    """
    将 PyTorch 模型导出为 ONNX FP32 格式

    Args:
        model_path: str — .pth 权重文件路径
        onnx_path: str — 输出 .onnx 路径

    Returns:
        str: ONNX 文件路径
    """
    cfg = CONFIG
    device = torch.device("cpu")  # 导出时用 CPU，避免 CUDA 图捕获问题
    onnx_path = onnx_path or cfg["onnx_path"]
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"待导出的模型权重不存在: {model_path}")

    model = WeatherEfficientNet(
        model_name=cfg["student_model"],
        num_classes=cfg["num_classes"],
        pretrained=False,
    ).to(device)
    model.load_state_dict(torch.load(
        model_path,
        map_location=device,
        weights_only=True,
    ))
    model.eval()

    # 烘焙 logit bias 到模型中（确保 ONNX 输出与训练时验证行为一致）
    bias = build_logit_bias(
        cfg["active_class_names"],
        cfg,
        "student",
    )
    if bias.any():
        model = LogitBiasWrapper(model, bias.to(device))
        print(
            "✓ Student logit bias baked into ONNX model: "
            f"{get_logit_bias_config(cfg, 'student')}"
        )

    student_size = cfg["student_img_size"]
    dummy_input = torch.randn(
        1,
        3,
        student_size,
        student_size,
    ).to(device)

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'},
        },
    )

    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print(f"✓ ONNX model exported: {onnx_path}")

    # 简化图结构（可选）
    try:
        import onnxsim
        model_simp, check = onnxsim.simplify(onnx_path)
        if check:
            onnx.save(model_simp, onnx_path)
            print("✓ ONNX model simplified")
    except ImportError:
        pass

    manifest = create_manifest(cfg, model_path, onnx_path)
    write_manifest(cfg["onnx_manifest_path"], manifest)
    print(f"✓ ONNX manifest saved: {cfg['onnx_manifest_path']}")
    return onnx_path


def validate_onnx_pair(onnx_path, int8_path, sample_input=None):
    """加载并比较 FP32/INT8 输出，返回量化一致性指标。"""
    cfg = CONFIG
    if sample_input is None:
        rng = np.random.default_rng(cfg["seed"])
        sample_input = rng.standard_normal(
            (
                8,
                3,
                cfg["student_img_size"],
                cfg["student_img_size"],
            ),
            dtype=np.float32,
        )
    sample_input = np.asarray(sample_input, dtype=np.float32)

    providers = ["CPUExecutionProvider"]
    fp32_session = ort.InferenceSession(onnx_path, providers=providers)
    int8_session = ort.InferenceSession(int8_path, providers=providers)
    fp32_name = fp32_session.get_inputs()[0].name
    int8_name = int8_session.get_inputs()[0].name
    fp32_output = fp32_session.run(None, {fp32_name: sample_input})[0]
    int8_output = int8_session.run(None, {int8_name: sample_input})[0]

    if fp32_output.shape != int8_output.shape:
        raise RuntimeError(
            "INT8 输出形状与 FP32 不一致: "
            f"{fp32_output.shape} != {int8_output.shape}"
        )
    if not np.isfinite(fp32_output).all() or not np.isfinite(int8_output).all():
        raise RuntimeError("FP32/INT8 ONNX 输出包含 NaN 或 Inf")

    numerator = np.sum(fp32_output * int8_output, axis=1)
    denominator = (
        np.linalg.norm(fp32_output, axis=1)
        * np.linalg.norm(int8_output, axis=1)
    )
    cosine = np.divide(
        numerator,
        denominator,
        out=np.ones_like(numerator),
        where=denominator > 0,
    )
    result = {
        "samples": int(sample_input.shape[0]),
        "mean_cosine_similarity": float(np.mean(cosine)),
        "max_abs_error": float(
            np.max(np.abs(fp32_output - int8_output))
        ),
        "top1_agreement": float(
            np.mean(
                fp32_output.argmax(axis=1)
                == int8_output.argmax(axis=1)
            )
        ),
    }
    if result["mean_cosine_similarity"] < 0.95:
        raise RuntimeError(
            "INT8 与 FP32 输出相似度过低: "
            f"{result['mean_cosine_similarity']:.4f}"
        )
    print(
        "INT8 validation: "
        f"cos={result['mean_cosine_similarity']:.4f}, "
        f"top1={result['top1_agreement']:.2%}, "
        f"max_abs={result['max_abs_error']:.4f}"
    )
    return result


def quantize_to_int8(
    onnx_path=None,
    int8_path=None,
    validation_input=None,
):
    """
    对 FP32 ONNX 模型进行实验性 INT8 动态量化。

    当前卷积学生模型在已测 CPU 上会显著减速，因此默认不调用。

    Args:
        onnx_path: str — FP32 ONNX 路径
        int8_path: str — INT8 ONNX 输出路径

    Returns:
        str: INT8 ONNX 文件路径
    """
    from onnxruntime.quantization import quantize_dynamic, QuantType

    cfg = CONFIG
    onnx_path = onnx_path or cfg["onnx_path"]
    int8_path = int8_path or cfg["onnx_int8_path"]

    print("Quantizing to INT8 ...")
    quantize_dynamic(
        model_input=onnx_path,
        model_output=int8_path,
        weight_type=QuantType.QInt8,
    )
    print(f"✓ INT8 model saved: {int8_path}")

    # 打印压缩效果
    fp32_size = os.path.getsize(onnx_path) / 1024 / 1024
    int8_size = os.path.getsize(int8_path) / 1024 / 1024
    print(f"  FP32 size: {fp32_size:.1f} MB → INT8 size: {int8_size:.1f} MB ({int8_size/fp32_size*100:.0f}%)")

    validation = validate_onnx_pair(
        onnx_path,
        int8_path,
        validation_input,
    )
    manifest = load_manifest(cfg["onnx_manifest_path"])
    if manifest is None:
        raise RuntimeError("量化前缺少有效 ONNX manifest，请先重新导出 FP32")
    manifest.setdefault("artifacts", {})["int8"] = artifact_metadata(
        int8_path
    )
    manifest["int8_validation"] = validation
    write_manifest(cfg["onnx_manifest_path"], manifest)
    return int8_path


def benchmark_cpu(onnx_path=None, int8_path=None, warmup=20, runs=100):
    """
    CPU 推理测速：对比 ONNX FP32 vs INT8

    Args:
        onnx_path: str — FP32 ONNX 路径
        int8_path: str — INT8 ONNX 路径
        warmup: int — 预热次数
        runs: int — 测量次数

    Returns:
        dict: {fp32_ms, int8_ms, speedup}
    """
    cfg = CONFIG
    onnx_path = onnx_path or cfg["onnx_path"]
    if int8_path is None and cfg.get("use_int8_quantization", False):
        candidate = cfg["onnx_int8_path"]
        int8_path = candidate if os.path.isfile(candidate) else None

    dummy = np.random.randn(
        1,
        3,
        cfg["student_img_size"],
        cfg["student_img_size"],
    ).astype(np.float32)
    providers = ['CPUExecutionProvider']
    results = {}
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

    # --- FP32 ---
    session_fp32 = ort.InferenceSession(
        onnx_path,
        sess_options=session_options,
        providers=providers,
    )
    fp32_input_name = session_fp32.get_inputs()[0].name
    for _ in range(warmup):
        _ = session_fp32.run(None, {fp32_input_name: dummy})

    times = []
    for _ in range(runs):
        start = time.perf_counter()
        _ = session_fp32.run(None, {fp32_input_name: dummy})
        times.append(time.perf_counter() - start)

    fp32_ms = np.mean(times) * 1000
    fp32_std = np.std(times) * 1000
    print(f"ONNX FP32 (CPU): {fp32_ms:.2f} ± {fp32_std:.2f} ms")
    results["fp32_ms"] = fp32_ms

    # --- INT8 ---
    if int8_path:
        session_int8 = ort.InferenceSession(
            int8_path,
            sess_options=session_options,
            providers=providers,
        )
        int8_input_name = session_int8.get_inputs()[0].name
        for _ in range(warmup):
            _ = session_int8.run(None, {int8_input_name: dummy})

        times = []
        for _ in range(runs):
            start = time.perf_counter()
            _ = session_int8.run(None, {int8_input_name: dummy})
            times.append(time.perf_counter() - start)

        int8_ms = np.mean(times) * 1000
        int8_std = np.std(times) * 1000
        speedup = fp32_ms / int8_ms
        print(f"ONNX INT8 (CPU): {int8_ms:.2f} ± {int8_std:.2f} ms  (Speedup: {speedup:.2f}×)")
        results["int8_ms"] = int8_ms
        results["speedup"] = speedup

    return results


if __name__ == "__main__":
    onnx_path = export_to_onnx(CONFIG["distilled_ckpt"])
    int8_path = None
    if CONFIG.get("use_int8_quantization", False):
        int8_path = quantize_to_int8(onnx_path)
    benchmark_cpu(onnx_path, int8_path)
