"""Model version registry and bundle validation for AgriShield V1 and V2."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from config import (
    MODEL_REGISTRY_PATH,
    V1_CLASS_LABELS_PATH,
    V1_CONFUSION_MATRIX_PLOT_PATH,
    V1_METRICS_PATH,
    V1_MODEL_PATH,
    V1_TRAINING_HISTORY_PLOT_PATH,
    V2_CLASSIFICATION_REPORT_PATH,
    V2_CLASS_LABELS_PATH,
    V2_CONFUSION_MATRIX_PLOT_PATH,
    V2_METRICS_PATH,
    V2_MODEL_METADATA_PATH,
    V2_MODEL_PATH,
    V2_TRAINING_HISTORY_PLOT_PATH,
)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (json.JSONDecodeError, OSError):
        return None


def get_version_paths(version: str) -> dict[str, Path]:
    """Return all artifact paths for model version 'v1' or 'v2'."""
    ver = version.lower().strip()
    if ver in ("v1", "1", "1.0"):
        return {
            "model": V1_MODEL_PATH,
            "labels": V1_CLASS_LABELS_PATH,
            "metrics": V1_METRICS_PATH,
            "history_plot": V1_TRAINING_HISTORY_PLOT_PATH,
            "confusion_plot": V1_CONFUSION_MATRIX_PLOT_PATH,
        }
    return {
        "model": V2_MODEL_PATH,
        "labels": V2_CLASS_LABELS_PATH,
        "metrics": V2_METRICS_PATH,
        "classification_report": V2_CLASSIFICATION_REPORT_PATH,
        "metadata": V2_MODEL_METADATA_PATH,
        "history_plot": V2_TRAINING_HISTORY_PLOT_PATH,
        "confusion_plot": V2_CONFUSION_MATRIX_PLOT_PATH,
    }


def validate_model_artifacts(version: str) -> tuple[bool, str | None, list[str]]:
    """Validate that a model version's weights and class_labels.json exist and align."""
    paths = get_version_paths(version)
    model_path = paths["model"]
    labels_path = paths["labels"]

    if not model_path.exists():
        return False, f"Model file missing: {model_path}", []
    if not labels_path.exists():
        return False, f"Class labels file missing: {labels_path}", []

    labels_data = _read_json(labels_path)
    if not labels_data or not isinstance(labels_data.get("classes"), list) or not labels_data["classes"]:
        return False, f"Invalid or empty class_labels.json at {labels_path}", []

    classes = [str(c) for c in labels_data["classes"]]
    return True, None, classes


def build_model_registry() -> dict[str, Any]:
    """Assemble live model registry covering Version 1.0 and Version 2.0."""
    v1_ok, v1_err, v1_classes = validate_model_artifacts("v1")
    v1_metrics = _read_json(V1_METRICS_PATH) or {}

    v2_ok, v2_err, v2_classes = validate_model_artifacts("v2")
    v2_metrics = _read_json(V2_METRICS_PATH) or {}
    v2_meta = _read_json(V2_MODEL_METADATA_PATH) or {}

    entries: list[dict[str, Any]] = [
        {
            "version": "1.0",
            "version_key": "v1",
            "display_name": "AgriShield v1.0 (Tomato & Potato Early Blight Prototype)",
            "architecture": "MobileNetV2 (ImageNet Transfer Learning)",
            "training_dataset": "PlantVillage (4-class Tomato/Potato subset, 3,743 images)",
            "supported_classes": v1_classes,
            "num_classes": len(v1_classes),
            "test_metrics": {
                "test_accuracy": v1_metrics.get("test_accuracy"),
                "macro_f1": v1_metrics.get("macro_f1"),
                "weighted_f1": v1_metrics.get("weighted_f1"),
                "test_loss": v1_metrics.get("test_loss"),
                "historical_note": "Original B.Tech V1 benchmark (98.93% on 4 classes); preserved for regression & fallback.",
            },
            "training_date": v1_metrics.get("trained_at_utc", ""),
            "model_file_location": str(V1_MODEL_PATH),
            "labels_file_location": str(V1_CLASS_LABELS_PATH),
            "available": v1_ok,
            "validation_error": v1_err,
            "compatibility": "TensorFlow/Keras >=2.20, 224x224 RGB, mobilenet_v2.preprocess_input [-1, 1]",
        },
        {
            "version": "2.0",
            "version_key": "v2",
            "display_name": "AgriShield v2.0 (Multi-Crop & Multi-Disease AI Classifier)",
            "architecture": v2_meta.get("architecture", v2_metrics.get("model_name", "MobileNetV2 Multi-Crop")),
            "training_dataset": v2_meta.get("training_dataset", "PlantVillage + Multi-Source Open Agricultural Datasets"),
            "supported_classes": v2_classes,
            "num_classes": len(v2_classes),
            "test_metrics": {
                "test_accuracy": v2_metrics.get("test_accuracy"),
                "macro_f1": v2_metrics.get("macro_f1"),
                "weighted_f1": v2_metrics.get("weighted_f1"),
                "test_loss": v2_metrics.get("test_loss"),
                "inference_latency_ms": v2_meta.get("inference_latency_ms", v2_metrics.get("inference_latency_ms")),
                "model_size_mb": v2_meta.get("model_size_mb", v2_metrics.get("model_size_mb")),
            },
            "training_date": v2_metrics.get("trained_at_utc", v2_meta.get("trained_at_utc", "")),
            "model_file_location": str(V2_MODEL_PATH),
            "labels_file_location": str(V2_CLASS_LABELS_PATH),
            "available": v2_ok,
            "validation_error": v2_err,
            "compatibility": v2_meta.get("preprocessing", "TensorFlow/Keras >=2.20, 224x224 RGB"),
        },
    ]

    return {
        "schema_version": "2.0",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "default_version": "v2" if v2_ok else "v1",
        "models": entries,
    }


def save_model_registry(registry_path: Path = MODEL_REGISTRY_PATH) -> Path:
    """Build and write models/model_registry.json."""
    registry = build_model_registry()
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    return registry_path


def get_available_model_versions() -> list[dict[str, Any]]:
    """Return available validated model versions (V2 first if valid, else V1 fallback)."""
    reg = build_model_registry()
    return [m for m in reg["models"] if m["available"]]
