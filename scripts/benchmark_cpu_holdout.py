"""在受限 CPU 资源下进行 ONNX FP32 Holdout 端到端测速与评估。"""

import argparse
import ctypes
import json
import os
import platform
import sys
import threading
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from config import CONFIG
from data.augmentations import get_val_transforms
from data.dataset import prepare_data
from utils.artifacts import validate_deployment_artifact
from utils.data_split import split_train_val_indices


class FrequencySampler:
    """低频采样所选逻辑 CPU 的报告频率，仅用于线性估算。"""

    def __init__(self, cpu_ids, interval=1.0):
        self.cpu_ids = list(cpu_ids)
        self.interval = interval
        self.samples_ghz = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self):
        frequencies = psutil.cpu_freq(percpu=True)
        if frequencies:
            values = [
                frequencies[cpu_id].current / 1000.0
                for cpu_id in self.cpu_ids
                if cpu_id < len(frequencies)
                and frequencies[cpu_id].current > 0
            ]
        else:
            frequency = psutil.cpu_freq()
            values = [frequency.current / 1000.0] if frequency else []
        if values:
            self.samples_ghz.append(float(np.mean(values)))

    def _run(self):
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval)

    def start(self):
        self._sample()
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join()
        self._sample()

    @property
    def mean_ghz(self):
        return float(np.mean(self.samples_ghz)) if self.samples_ghz else None


def _select_default_cpu_ids(
    available, core_count, physical_cores=None, logical_cores=None
):
    """优先为每个物理核选择一个逻辑 CPU，避免把 SMT 同胞当成双核。"""
    physical_cores = physical_cores or psutil.cpu_count(logical=False)
    logical_cores = logical_cores or psutil.cpu_count(logical=True)
    if physical_cores and logical_cores and logical_cores % physical_cores == 0:
        threads_per_core = logical_cores // physical_cores
        candidates = [cpu_id for cpu_id in available if cpu_id % threads_per_core == 0]
        if len(candidates) >= core_count:
            return candidates[:core_count]
    return list(available[:core_count])

def _limit_process_affinity(core_count, cpu_ids=None):
    """限制当前进程到指定数量的逻辑 CPU，并返回恢复函数。"""
    process = psutil.Process()
    original = process.cpu_affinity()
    selected = list(cpu_ids) if cpu_ids else original[:core_count]
    if len(selected) != core_count:
        raise ValueError(
            f"需要 {core_count} 个 CPU ID，实际选择了 {len(selected)} 个"
        )
    unavailable = [cpu_id for cpu_id in selected if cpu_id not in original]
    if unavailable:
        raise ValueError(
            f"CPU ID 不在当前进程可用集合中: {unavailable}; available={original}"
        )
    process.cpu_affinity(selected)

    def restore():
        process.cpu_affinity(original)

    return selected, original, restore


def _limit_process_memory_gb(gb):
    """尝试使用 Windows Job Object 限制进程内存上限（非致命：失败仅警告）。"""
    try:
        JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x0100

        class _BASIC_LIMITS(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_void_p),
                ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32),
            ]

        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_ulonglong),
                ("WriteOperationCount", ctypes.c_ulonglong),
                ("OtherOperationCount", ctypes.c_ulonglong),
                ("ReadTransferCount", ctypes.c_ulonglong),
                ("WriteTransferCount", ctypes.c_ulonglong),
                ("OtherTransferCount", ctypes.c_ulonglong),
            ]

        class _EXTENDED_LIMITS(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BASIC_LIMITS),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = ctypes.windll.kernel32
        kernel32.CreateJobObjectW.restype = ctypes.c_void_p
        kernel32.SetInformationJobObject.restype = ctypes.c_bool
        kernel32.AssignProcessToJobObject.restype = ctypes.c_bool
        kernel32.GetLastError.restype = ctypes.c_uint32

        hJob = kernel32.CreateJobObjectW(None, None)
        if not hJob:
            raise OSError("CreateJobObjectW 失败")

        info = _EXTENDED_LIMITS()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY
        info.ProcessMemoryLimit = int(gb * 1024 ** 3)

        ok = kernel32.SetInformationJobObject(
            hJob, 9, ctypes.byref(info), ctypes.sizeof(info))
        if not ok:
            raise OSError(f"SetInformationJobObject 失败，错误码: {kernel32.GetLastError()}")

        ok = kernel32.AssignProcessToJobObject(hJob, kernel32.GetCurrentProcess())
        if not ok:
            err = kernel32.GetLastError()
            raise OSError(f"AssignProcessToJobObject 失败，错误码: {err}")

        return hJob
    except OSError as e:
        print(f"[内存限制] 未能设置 {gb} GB 上限（{e}），继续运行但无硬限制")
        return None


def _target_frequency_estimate(seconds, measured_ghz, target_ghz):
    """按频率线性缩放墙钟时间；这是近似值而非硬件频率限制。"""
    if measured_ghz is None or measured_ghz <= 0 or target_ghz <= 0:
        return None
    return seconds * measured_ghz / target_ghz


def _format_duration(seconds):
    minutes, remainder = divmod(seconds, 60)
    hours, minutes = divmod(int(minutes), 60)
    if hours:
        return f"{hours:d}h {minutes:02d}m {remainder:04.1f}s"
    return f"{minutes:02d}m {remainder:04.1f}s"


def _build_parser():
    parser = argparse.ArgumentParser(
        description="2-core ONNX FP32 end-to-end benchmark on the 15% holdout",
    )
    parser.add_argument("--onnx", default=CONFIG["onnx_path"])
    parser.add_argument("--cores", type=int, default=2)
    parser.add_argument(
        "--cpu-ids",
        type=int,
        nargs="+",
        default=None,
        help="可选逻辑 CPU ID；数量必须与 --cores 一致",
    )
    parser.add_argument(
        "--target-ghz",
        type=float,
        default=3.0,
        help="频率线性折算目标；不会修改系统频率",
    )
    parser.add_argument(
        "--reference-ghz",
        type=float,
        default=None,
        help="覆盖自动采样的本机频率，用于折算",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=CONFIG.get("inference_batch_size", 4),
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument(
        "--memory-gb",
        type=int,
        default=8,
        help="进程内存上限（GB），通过 Windows Job Object 限制",
    )
    parser.add_argument(
        "--output",
        default="results/benchmark_cpu_2core_3ghz_holdout.json",
    )
    return parser


def benchmark_holdout(args):
    if args.cores <= 0:
        raise ValueError("--cores 必须大于 0")
    if args.batch_size <= 0:
        raise ValueError("--batch-size 必须大于 0")

    onnx_path = os.path.abspath(args.onnx)
    valid, reasons, _ = validate_deployment_artifact(
        CONFIG,
        onnx_path,
        "fp32",
    )
    if not valid:
        raise RuntimeError("ONNX manifest 校验失败: " + "; ".join(reasons))

    memory_limit_applied = _limit_process_memory_gb(args.memory_gb) is not None

    selected, original, restore_affinity = _limit_process_affinity(
        args.cores,
        args.cpu_ids,
    )
    sampler = FrequencySampler(selected)
    try:
        try:
            torch.set_num_threads(args.cores)
        except RuntimeError:
            pass  # 线程池已初始化（如 notebook 中先跑了其他 cell），跳过设置
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        options = ort.SessionOptions()
        options.intra_op_num_threads = args.cores
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(
            onnx_path,
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        input_name = session.get_inputs()[0].name

        # 优先使用 --test-root（独立测试集），否则用旧版随机切分
        test_root = getattr(args, "test_root", None)
        if test_root and os.path.isdir(test_root):
            eval_dataset = ImageFolder(
                test_root,
                transform=get_val_transforms(
                    CONFIG["student_img_size"],
                    crop_pct=CONFIG["student_crop_pct"],
                ),
            )
            print(f"[数据] 使用独立测试集: {test_root}")
        else:
            data_root = prepare_data()
            full_dataset = ImageFolder(
                data_root,
                transform=get_val_transforms(
                    CONFIG["student_img_size"],
                    crop_pct=CONFIG["student_crop_pct"],
                ),
            )
            _, val_indices = split_train_val_indices(
                full_dataset.targets,
                CONFIG["val_split"],
                CONFIG["seed"],
            )
            eval_dataset = Subset(full_dataset, val_indices)
        loader = DataLoader(
            eval_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
        )

        dummy = np.zeros(
            (
                args.batch_size,
                3,
                CONFIG["student_img_size"],
                CONFIG["student_img_size"],
            ),
            dtype=np.float32,
        )
        for _ in range(args.warmup):
            session.run(None, {input_name: dummy})

        predictions = []
        labels_all = []
        inference_seconds = 0.0
        process = psutil.Process()
        peak_rss_mb = process.memory_info().rss / 1024 ** 2
        sampler.start()
        total_start = time.perf_counter()
        pbar = tqdm(total=len(eval_dataset), desc="推理评测", unit="张",
                    miniters=CONFIG["log_interval"])
        for images, labels in loader:
            inputs = images.numpy().astype(np.float32, copy=False)
            inference_start = time.perf_counter()
            logits = session.run(None, {input_name: inputs})[0]
            inference_seconds += time.perf_counter() - inference_start
            predictions.extend(logits.argmax(axis=1).tolist())
            labels_all.extend(labels.tolist())
            rss_mb = process.memory_info().rss / 1024 ** 2
            if rss_mb > peak_rss_mb:
                peak_rss_mb = rss_mb
            pbar.update(len(images))
        pbar.close()
        total_seconds = time.perf_counter() - total_start
        sampler.stop()

        labels_array = np.asarray(labels_all)
        predictions_array = np.asarray(predictions)
        class_names = list(full_dataset.classes)
        label_indices = np.arange(len(class_names))
        macro_f1 = f1_score(
            labels_array,
            predictions_array,
            labels=label_indices,
            average="macro",
            zero_division=0,
        )
        per_class_f1 = f1_score(
            labels_array,
            predictions_array,
            labels=label_indices,
            average=None,
            zero_division=0,
        )
        accuracy = float(np.mean(labels_array == predictions_array))
        matrix = confusion_matrix(
            labels_array,
            predictions_array,
            labels=label_indices,
        )

        measured_ghz = args.reference_ghz or sampler.mean_ghz
        estimated_seconds = _target_frequency_estimate(
            total_seconds,
            measured_ghz,
            args.target_ghz,
        )
        sample_count = len(eval_dataset)
        overhead_seconds = max(0.0, total_seconds - inference_seconds)
        result = {
            "environment": {
                "platform": platform.platform(),
                "physical_cores": psutil.cpu_count(logical=False),
                "logical_cores": psutil.cpu_count(logical=True),
                "original_affinity": original,
                "selected_logical_cpus": selected,
                "ort_intra_op_threads": args.cores,
                "ort_inter_op_threads": 1,
                "batch_size": args.batch_size,
                "memory_limit_gb": args.memory_gb,
                "memory_limit_applied": memory_limit_applied,
                "peak_rss_mb": round(peak_rss_mb, 1),
                "measured_reference_ghz": measured_ghz,
                "target_ghz": args.target_ghz,
                "frequency_note": (
                    "Linear estimate only; process frequency was not locked."
                ),
            },
            "dataset": {
                "scope": "stratified 15% holdout",
                "samples": sample_count,
                "classes": class_names,
            },
            "timing": {
                "actual_total_seconds": total_seconds,
                "actual_total_ms_per_image": total_seconds * 1000 / sample_count,
                "actual_images_per_second": sample_count / total_seconds,
                "onnx_inference_seconds": inference_seconds,
                "onnx_inference_ms_per_image": (
                    inference_seconds * 1000 / sample_count
                ),
                "decode_preprocess_overhead_seconds": overhead_seconds,
                "target_ghz_estimated_total_seconds": estimated_seconds,
                "target_ghz_estimated_ms_per_image": (
                    estimated_seconds * 1000 / sample_count
                    if estimated_seconds is not None
                    else None
                ),
            },
            "metrics": {
                "macro_f1": float(macro_f1),
                "accuracy": accuracy,
                "per_class_f1": {
                    name: float(value)
                    for name, value in zip(class_names, per_class_f1)
                },
                "confusion_matrix": matrix.tolist(),
            },
            "artifacts": {"onnx_path": onnx_path},
        }

        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        print("========== 2 核 Holdout 测速 + 推理评测 ==========")
        mem_status = f"{args.memory_gb} GB" + (" ✓" if memory_limit_applied else " ⚠未生效")
        print(f"CPU 绑定（逻辑核）: {selected}  内存上限: {mem_status}  峰值 RSS: {peak_rss_mb:.0f} MB")
        print(f"数据集: {sample_count} 张, Batch Size: {args.batch_size}")
        print(
            f"端到端耗时：{_format_duration(total_seconds)} "
            f"（{total_seconds * 1000 / sample_count:.2f} ms/张）"
        )
        print(
            f"纯 ONNX 推理：{_format_duration(inference_seconds)} "
            f"（{inference_seconds * 1000 / sample_count:.2f} ms/张）"
        )
        print(
            f"解码/预处理开销：{_format_duration(overhead_seconds)}"
        )
        if estimated_seconds is not None:
            print(
                f"折算至 {args.target_ghz:.1f} GHz："
                f"{_format_duration(estimated_seconds)} "
                f"（{estimated_seconds * 1000 / sample_count:.2f} ms/张）"
            )
            print(f"采样参考频率：{measured_ghz:.2f} GHz")
        else:
            print("频率折算不可用：未能采样本机 CPU 频率")
        print(f"Macro F1: {macro_f1:.4f}   Accuracy: {accuracy:.2%}")
        print(f"报告已保存：{output_path}")
        return result
    finally:
        if sampler._thread.is_alive():
            sampler.stop()
        restore_affinity()


def main():
    args = _build_parser().parse_args()
    benchmark_holdout(args)


if __name__ == "__main__":
    main()
