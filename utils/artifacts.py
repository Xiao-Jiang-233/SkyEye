"""ONNX 部署产物清单与新鲜度校验。"""

import hashlib
import json
import os
import tempfile

from utils.logit_bias import get_logit_bias_config

ONNX_MANIFEST_VERSION = 2


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while chunk := file.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_metadata(path):
    return {
        "path": os.path.abspath(path),
        "size": os.path.getsize(path),
        "sha256": sha256_file(path),
    }


def deployment_config(cfg):
    return {
        "model_name": cfg["student_model"],
        "num_classes": cfg["num_classes"],
        "class_names": list(cfg["active_class_names"]),
        "img_size": cfg["student_img_size"],
        "crop_pct": cfg["student_crop_pct"],
        "student_logit_bias": get_logit_bias_config(cfg, "student"),
    }


def load_manifest(path):
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


def write_manifest(path, manifest):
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
        with open(temp_path, "w", encoding="utf-8") as file:
            json.dump(
                manifest,
                file,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def create_manifest(cfg, checkpoint_path, fp32_path):
    return {
        "schema_version": ONNX_MANIFEST_VERSION,
        "source_checkpoint": artifact_metadata(checkpoint_path),
        "deployment": deployment_config(cfg),
        "artifacts": {
            "fp32": artifact_metadata(fp32_path),
        },
    }


def validate_deployment_artifact(cfg, artifact_path, artifact_key):
    """返回 (valid, reasons, manifest)。"""
    manifest_path = cfg["onnx_manifest_path"]
    manifest = load_manifest(manifest_path)
    reasons = []
    if manifest is None:
        return False, [f"缺少或损坏的 manifest: {manifest_path}"], None
    if manifest.get("schema_version") != ONNX_MANIFEST_VERSION:
        reasons.append("manifest 版本不受支持")
    if manifest.get("deployment") != deployment_config(cfg):
        reasons.append("架构/类别/输入尺寸/student bias 与当前配置不一致")

    artifact = manifest.get("artifacts", {}).get(artifact_key)
    if artifact is None:
        reasons.append(f"manifest 缺少 {artifact_key} 产物记录")
    elif not os.path.isfile(artifact_path):
        reasons.append(f"产物不存在: {artifact_path}")
    elif sha256_file(artifact_path) != artifact.get("sha256"):
        reasons.append(f"{artifact_key} 文件哈希与 manifest 不一致")

    checkpoint_path = cfg.get("distilled_ckpt")
    source = manifest.get("source_checkpoint", {})
    if checkpoint_path and os.path.isfile(checkpoint_path):
        if sha256_file(checkpoint_path) != source.get("sha256"):
            reasons.append("学生 checkpoint 已变化，ONNX 需要重新导出")
    return not reasons, reasons, manifest
