"""Tests for image preprocessing, uncertainty guardrails, and inference error handling."""

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import tensorflow as tf

from config import CANONICAL_CLASSES, IMAGE_SIZE
from predict import (
    evaluate_uncertainty,
    load_model_bundle,
    open_rgb_image,
    predict_image,
    preprocess_image,
)


def _image_bytes(mode: str = "RGB", fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img = Image.new(mode, (120, 90), color=128 if mode == "L" else (50, 160, 70))
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_preprocess_image_shape_dtype_and_range():
    for mode, fmt in [("RGB", "JPEG"), ("RGBA", "PNG"), ("L", "PNG")]:
        arr = preprocess_image(_image_bytes(mode=mode, fmt=fmt))
        assert arr.shape == (1, *IMAGE_SIZE, 3)
        assert arr.dtype == np.float32
        assert float(arr.min()) >= -1.0001
        assert float(arr.max()) <= 1.0001


def test_open_rgb_image_rejects_empty_and_corrupt():
    with pytest.raises(ValueError, match="empty"):
        open_rgb_image(b"")

    with pytest.raises(Exception):
        open_rgb_image(b"not-an-image")


def test_load_model_bundle_missing_files(tmp_path: Path):
    model, labels, err = load_model_bundle(
        model_path=tmp_path / "missing.keras",
        labels_path=tmp_path / "missing.json",
    )
    assert model is None
    assert labels is None
    assert err is not None and "not found" in err.lower()


def test_evaluate_uncertainty_thresholds():
    level, warn = evaluate_uncertainty(
        {
            "Tomato Healthy": 0.92,
            "Potato Healthy": 0.04,
            "Tomato Early Blight": 0.02,
            "Potato Early Blight": 0.02,
        }
    )
    assert level == "confident"
    assert warn is None

    level_mod, warn_mod = evaluate_uncertainty(
        {
            "Tomato Early Blight": 0.72,
            "Potato Early Blight": 0.22,
            "Tomato Healthy": 0.04,
            "Potato Healthy": 0.02,
        }
    )
    assert level_mod == "moderate_uncertainty"
    assert warn_mod is not None

    level_narrow, warn_narrow = evaluate_uncertainty(
        {
            "Tomato Early Blight": 0.81,
            "Potato Early Blight": 0.70,
        }
    )
    assert level_narrow == "moderate_uncertainty"
    assert warn_narrow is not None

    level_high, warn_high = evaluate_uncertainty(
        {
            "Tomato Early Blight": 0.45,
            "Potato Early Blight": 0.35,
            "Tomato Healthy": 0.12,
            "Potato Healthy": 0.08,
        }
    )
    assert level_high == "high_uncertainty"
    assert warn_high is not None


def test_predict_image_with_saved_keras_model(tmp_path: Path):
    # Minimal Keras model strictly for testing serialization and inference plumbing.
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(*IMAGE_SIZE, 3)),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(len(CANONICAL_CLASSES), activation="softmax"),
        ]
    )
    model_path = tmp_path / "test_model.keras"
    labels_path = tmp_path / "class_labels.json"
    model.save(model_path)
    labels_path.write_text(json.dumps({"classes": CANONICAL_CLASSES}), encoding="utf-8")

    result = predict_image(_image_bytes("RGB", "JPEG"), model_path=model_path, labels_path=labels_path)
    assert result.success is True
    assert result.predicted_label in CANONICAL_CLASSES
    assert pytest.approx(sum(result.probabilities.values()), rel=1e-4) == 1.0
    assert result.disease_info["crop"] in ("Potato", "Tomato")

    bad_result = predict_image(b"corrupt", model_path=model_path, labels_path=labels_path)
    assert bad_result.success is False
    assert bad_result.error_message is not None
