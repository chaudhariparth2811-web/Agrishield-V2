"""Tests for image preprocessing, model version loading, OOD rejection, and multi-crop inference."""

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import tensorflow as tf

from config import IMAGE_SIZE, REJECTED_IMAGE_WARNING, V1_CANONICAL_CLASSES
from model_registry import build_model_registry, validate_model_artifacts
from predict import (
    evaluate_uncertainty,
    load_model_bundle,
    open_rgb_image,
    predict_image,
    preprocess_image,
)


def _textured_leaf_bytes(fmt: str = "JPEG") -> bytes:
    rng = np.random.default_rng(7)
    arr = np.zeros((160, 160, 3), dtype=np.uint8)
    arr[..., 0] = rng.integers(30, 70, size=(160, 160))
    arr[..., 1] = rng.integers(120, 190, size=(160, 160))
    arr[..., 2] = rng.integers(30, 65, size=(160, 160))
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format=fmt)
    return buf.getvalue()


def _solid_image_bytes(mode: str = "RGB", fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img = Image.new(mode, (120, 90), color=128 if mode == "L" else (50, 160, 70))
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_preprocess_image_shape_dtype_and_architecture_parity():
    for mode, fmt in [("RGB", "JPEG"), ("RGBA", "PNG"), ("L", "PNG")]:
        arr = preprocess_image(_solid_image_bytes(mode=mode, fmt=fmt), architecture="MobileNetV2")
        assert arr.shape == (1, *IMAGE_SIZE, 3)
        assert arr.dtype == np.float32
        assert float(arr.min()) >= -1.0001
        assert float(arr.max()) <= 1.0001

    arr_v3 = preprocess_image(_textured_leaf_bytes("JPEG"), architecture="MobileNetV3Large")
    assert float(arr_v3.max()) > 1.5


def test_open_rgb_image_rejects_empty_and_corrupt():
    with pytest.raises(ValueError, match="empty"):
        open_rgb_image(b"")

    with pytest.raises(Exception):
        open_rgb_image(b"not-an-image")


def test_load_model_bundle_missing_files_and_v1_preserved(tmp_path: Path):
    model, labels, err = load_model_bundle(
        model_path=tmp_path / "missing.keras",
        labels_path=tmp_path / "missing.json",
    )
    assert model is None and labels is None and err is not None

    v1_ok, v1_err, v1_labels = validate_model_artifacts("v1")
    assert v1_ok is True and v1_err is None
    assert v1_labels == V1_CANONICAL_CLASSES
    reg = build_model_registry()
    assert any(m["version_key"] == "v1" and m["available"] for m in reg["models"])


def test_evaluate_uncertainty_thresholds():
    level, warn = evaluate_uncertainty(
        {"Tomato Healthy": 0.92, "Potato Healthy": 0.04, "Tomato Early Blight": 0.02, "Potato Early Blight": 0.02}
    )
    assert level == "confident" and warn is None

    level_mod, warn_mod = evaluate_uncertainty(
        {"Tomato Early Blight": 0.72, "Potato Early Blight": 0.22, "Tomato Healthy": 0.04, "Potato Healthy": 0.02}
    )
    assert level_mod == "moderate_uncertainty" and warn_mod is not None

    level_high, warn_high = evaluate_uncertainty(
        {"Tomato Early Blight": 0.45, "Potato Early Blight": 0.35, "Tomato Healthy": 0.12, "Potato Healthy": 0.08}
    )
    assert level_high == "high_uncertainty" and warn_high is not None


def test_predict_image_rejects_non_leaf_and_handles_crop_mismatch(tmp_path: Path):
    # Minimal Keras model strictly for testing serialization, OOD gate, and crop mismatch logic.
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(*IMAGE_SIZE, 3)),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(len(V1_CANONICAL_CLASSES), activation="softmax"),
        ]
    )
    model_path = tmp_path / "test_model.keras"
    labels_path = tmp_path / "class_labels.json"
    model.save(model_path)
    labels_path.write_text(json.dumps({"classes": V1_CANONICAL_CLASSES, "architecture": "MobileNetV2"}), encoding="utf-8")

    # 1. Valid textured leaf with quality gate bypassed for deterministic unit plumbing check
    res = predict_image(
        _textured_leaf_bytes("JPEG"),
        model_path=model_path,
        labels_path=labels_path,
        selected_crop="Rice",  # Deliberate mismatch vs Tomato/Potato model
        enforce_quality_gate=False,
    )
    assert res.success is True
    assert res.predicted_label in V1_CANONICAL_CLASSES
    assert res.crop_mismatch is True

    # 2. Dark non-leaf image is rejected cleanly when quality gate is enabled
    dark_buf = io.BytesIO()
    Image.new("RGB", (200, 200), color=(3, 3, 3)).save(dark_buf, format="JPEG")
    rej = predict_image(dark_buf.getvalue(), model_path=model_path, labels_path=labels_path, enforce_quality_gate=True)
    assert rej.success is True
    assert rej.is_rejected is True
    assert rej.predicted_label is None
    assert REJECTED_IMAGE_WARNING in (rej.rejection_reason or "")

    # 3. Corrupted image input fails gracefully
    bad = predict_image(b"corrupt", model_path=model_path, labels_path=labels_path)
    assert bad.success is False and bad.error_message is not None
