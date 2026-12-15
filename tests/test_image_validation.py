"""Tests for image security, quality validation, and OOD rejection safeguards."""

import io

import numpy as np
from PIL import Image

from image_validation import (
    assess_image_quality,
    compute_prediction_entropy,
    evaluate_ood_and_rejection,
    sanitize_filename,
    validate_uploaded_file_metadata,
)


def _textured_leaf_image(size: tuple[int, int] = (224, 224)) -> Image.Image:
    rng = np.random.default_rng(42)
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[..., 0] = rng.integers(35, 75, size=(size[1], size[0]))
    arr[..., 1] = rng.integers(110, 185, size=(size[1], size[0]))
    arr[..., 2] = rng.integers(30, 65, size=(size[1], size[0]))
    return Image.fromarray(arr, mode="RGB")


def test_filename_and_upload_metadata_validation():
    assert sanitize_filename("../../evil<script>.jpg") == "evil_script_.jpg"
    ok, err = validate_uploaded_file_metadata("leaf.jpg", 1024)
    assert ok is True and err is None

    ok_ext, err_ext = validate_uploaded_file_metadata("payload.exe", 1024)
    assert ok_ext is False and err_ext is not None

    ok_big, err_big = validate_uploaded_file_metadata("huge.jpg", 30 * 1024 * 1024)
    assert ok_big is False and err_big is not None


def test_quality_checks_accept_leaf_and_reject_dark_blurry_non_leaf():
    leaf = _textured_leaf_image()
    rep_ok = assess_image_quality(leaf)
    assert rep_ok.is_acceptable is True
    assert rep_ok.foliage_ratio > 0.5

    dark = Image.new("RGB", (224, 224), color=(5, 6, 5))
    rep_dark = assess_image_quality(dark)
    assert rep_dark.is_acceptable is False
    assert any("dark" in r.lower() for r in rep_dark.rejection_reasons)

    # Smooth gradient (blurry + non-foliage blue sky/vehicle scene)
    blue = Image.new("RGB", (224, 224), color=(30, 90, 210))
    rep_blue = assess_image_quality(blue)
    assert rep_blue.is_acceptable is False
    assert any("foliage" in r.lower() for r in rep_blue.rejection_reasons)

    tiny = Image.new("RGB", (32, 32), color=(50, 160, 60))
    rep_tiny = assess_image_quality(tiny)
    assert rep_tiny.is_acceptable is False


def test_ood_entropy_and_low_confidence_rejection():
    leaf_rep = assess_image_quality(_textured_leaf_image())
    uniform_probs = {f"Class_{i}": 1.0 / 40.0 for i in range(40)}
    assert compute_prediction_entropy(uniform_probs) > 3.0
    rejected, msg = evaluate_ood_and_rejection(uniform_probs, leaf_rep, num_classes=40)
    assert rejected is True
    assert msg is not None and "could not be reliably classified" in msg.lower()

    confident_probs = {"Tomato Healthy": 0.91, "Tomato Early Blight": 0.05, "Potato Healthy": 0.04}
    rejected_ok, msg_ok = evaluate_ood_and_rejection(confident_probs, leaf_rep, num_classes=40)
    assert rejected_ok is False
    assert msg_ok is None
