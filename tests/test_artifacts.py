from utils.artifacts import create_manifest, validate_deployment_artifact, write_manifest


def test_validation_uses_manifest_source_checkpoint(tmp_path):
    intermediate = tmp_path / "student_distilled_best.pth"
    final = tmp_path / "student_best.pth"
    onnx = tmp_path / "weather_model.onnx"
    manifest_path = tmp_path / "weather_model.manifest.json"
    intermediate.write_bytes(b"intermediate")
    final.write_bytes(b"final")
    onnx.write_bytes(b"onnx")

    cfg = {
        "student_model": "student",
        "num_classes": 4,
        "active_class_names": ["a", "b", "c", "d"],
        "student_img_size": 288,
        "student_crop_pct": 0.95,
        "distilled_ckpt": str(intermediate),
        "onnx_manifest_path": str(manifest_path),
    }
    write_manifest(manifest_path, create_manifest(cfg, final, onnx))

    valid, reasons, _ = validate_deployment_artifact(cfg, onnx, "fp32")

    assert valid
    assert reasons == []


def test_validation_detects_changed_manifest_source_checkpoint(tmp_path):
    checkpoint = tmp_path / "student_best.pth"
    onnx = tmp_path / "weather_model.onnx"
    manifest_path = tmp_path / "weather_model.manifest.json"
    checkpoint.write_bytes(b"before")
    onnx.write_bytes(b"onnx")

    cfg = {
        "student_model": "student",
        "num_classes": 4,
        "active_class_names": ["a", "b", "c", "d"],
        "student_img_size": 288,
        "student_crop_pct": 0.95,
        "distilled_ckpt": str(tmp_path / "unused.pth"),
        "onnx_manifest_path": str(manifest_path),
    }
    write_manifest(manifest_path, create_manifest(cfg, checkpoint, onnx))
    checkpoint.write_bytes(b"after")

    valid, reasons, _ = validate_deployment_artifact(cfg, onnx, "fp32")

    assert not valid
    assert "学生 checkpoint 已变化，ONNX 需要重新导出" in reasons
