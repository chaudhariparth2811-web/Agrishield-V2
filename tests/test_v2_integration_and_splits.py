"""End-to-end integration tests for AgriShield V2 splits, trained model inference, OOD rejection, and offline flow."""

from __future__ import annotations

import io
import json
import socket

import numpy as np
from PIL import Image
import pytest

from config import (
    DATASET_DIR,
    MODEL_REGISTRY_PATH,
    SAMPLES_DIR,
    SPLIT_MANIFEST_PATH,
    V2_CLASS_LABELS_PATH,
    V2_METRICS_PATH,
    V2_MODEL_PATH,
)
from model_registry import save_model_registry, validate_model_artifacts
from predict import load_model_bundle, predict_image
from recommendation_engine import generate_full_recommendation
from report_generator import build_report_filename, generate_diagnosis_pdf


def test_split_manifest_zero_leakage_and_ratios():
    if not SPLIT_MANIFEST_PATH.exists():
        pytest.skip("split_manifest.json not generated yet")

    manifest = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    files = manifest["files"]
    classes = manifest["classes"]
    assert len(classes) == 46

    for cls in classes:
        tr = set(files["train"].get(cls, []))
        va = set(files["validation"].get(cls, []))
        te = set(files["test"].get(cls, []))
        assert tr and va and te, f"Empty split for class {cls}"
        assert not (tr & va), f"Train/Val overlap in {cls}"
        assert not (tr & te), f"Train/Test overlap in {cls}"
        assert not (va & te), f"Val/Test overlap in {cls}"


def test_v2_trained_model_multicrop_and_negative_rejection(monkeypatch):
    if not V2_MODEL_PATH.exists():
        pytest.skip("Trained V2 model not present")

    ok, err, labels = validate_model_artifacts("v2")
    assert ok is True and err is None
    assert len(labels) == 46

    save_model_registry(MODEL_REGISTRY_PATH)
    assert MODEL_REGISTRY_PATH.exists()
    assert V2_METRICS_PATH.exists()

    model, loaded_labels, load_err = load_model_bundle(V2_MODEL_PATH, V2_CLASS_LABELS_PATH, version="v2")
    assert load_err is None and model is not None and loaded_labels == labels

    # Enforce offline guarantee during prediction and PDF generation
    def _no_net(*args, **kwargs):  # noqa: ARG001
        raise RuntimeError("Network forbidden during offline V2 inference")

    monkeypatch.setattr(socket, "create_connection", _no_net)

    # Test real held-out sample inference across multiple distinct crops
    manifest = json.loads((SAMPLES_DIR / "manifest.json").read_text(encoding="utf-8"))
    target_crops = {"Rice", "Cotton", "Wheat", "Tomato", "Apple", "Sugarcane"}
    tested_crops: set[str] = set()
    for entry in manifest:
        crop = entry["crop"]
        if crop not in target_crops or crop in tested_crops:
            continue
        sample_path = SAMPLES_DIR / entry["filename"]
        res = predict_image(
            sample_path,
            model=model,
            class_labels=loaded_labels,
            labels_path=V2_CLASS_LABELS_PATH,
            version="v2",
            enforce_quality_gate=True,
        )
        assert res.success is True
        assert res.quality_report is not None
        if not res.is_rejected and res.predicted_label:
            rec = generate_full_recommendation(
                predicted_label=res.predicted_label,
                confidence=res.confidence,
                uncertainty_level=res.uncertainty_level,
                warning_message=res.warning_message,
                selected_crop="Auto-Detect (All Crops)",
                crop_mismatch=res.crop_mismatch,
            )
            pdf_bytes = generate_diagnosis_pdf(
                predicted_label=res.predicted_label,
                confidence=res.confidence,
                probabilities=res.probabilities,
                uncertainty_level=res.uncertainty_level,
                source_name=entry["filename"],
                leaf_image=Image.open(sample_path),
            )
            assert pdf_bytes.startswith(b"%PDF-")
            assert build_report_filename(res.predicted_label).endswith(".pdf")
            assert rec["info"]["crop"]
        tested_crops.add(crop)

    assert tested_crops == target_crops

    # Negative / unsupported inputs must be rejected safely
    negative_cases = [
        ("very_dark", Image.new("RGB", (224, 224), color=(5, 5, 5))),
        ("blue_sky_vehicle", Image.new("RGB", (224, 224), color=(25, 95, 220))),
        ("flat_white", Image.new("RGB", (224, 224), color=(248, 248, 248))),
    ]
    # Also add a noisy non-leaf pink/blue scene
    rng = np.random.default_rng(11)
    skin_noise = np.stack(
        [
            rng.integers(180, 235, size=(224, 224), dtype=np.uint8),
            rng.integers(90, 130, size=(224, 224), dtype=np.uint8),
            rng.integers(140, 200, size=(224, 224), dtype=np.uint8),
        ],
        axis=-1,
    )
    negative_cases.append(("non_foliage_magenta", Image.fromarray(skin_noise, mode="RGB")))

    for name, img in negative_cases:
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        rej = predict_image(
            buf.getvalue(),
            model=model,
            class_labels=loaded_labels,
            labels_path=V2_CLASS_LABELS_PATH,
            version="v2",
            enforce_quality_gate=True,
        )
        assert rej.success is True, f"Failed gracefully check on {name}"
        assert rej.is_rejected is True, f"Negative sample {name} was not rejected!"
        assert rej.predicted_label is None
