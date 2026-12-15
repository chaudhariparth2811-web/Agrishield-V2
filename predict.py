"""Inference, architecture-matched preprocessing, image validation, and OOD safeguards for AgriShield V2."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

import numpy as np
from PIL import Image, UnidentifiedImageError

if TYPE_CHECKING:
    import tensorflow as tf

from config import (
    CLASS_LABELS_PATH,
    CONFIDENCE_HIGH_THRESHOLD,
    CONFIDENCE_MARGIN_THRESHOLD,
    CONFIDENCE_UNCERTAIN_THRESHOLD,
    IMAGE_SIZE,
    MODEL_PATH,
    get_crop_from_label,
)
from disease_info import get_disease_info
from image_validation import (
    ImageQualityReport,
    assess_image_quality,
    evaluate_ood_and_rejection,
    safe_open_rgb_image,
)
from model_registry import get_version_paths


@dataclass
class PredictionResult:
    """Structured prediction payload returned to UI, CLI, or automated callers."""

    success: bool
    predicted_label: str | None = None
    predicted_crop: str | None = None
    confidence: float = 0.0
    uncertainty_level: str = "unknown"
    warning_message: str | None = None
    is_rejected: bool = False
    rejection_reason: str | None = None
    crop_mismatch: bool = False
    selected_crop: str = "Auto-Detect (All Crops)"
    probabilities: dict[str, float] = field(default_factory=dict)
    crop_scoped_probabilities: dict[str, float] = field(default_factory=dict)
    disease_info: dict[str, Any] = field(default_factory=dict)
    quality_report: ImageQualityReport | None = None
    model_version: str = "v2"
    architecture: str = "MobileNetV2"
    error_message: str | None = None


def load_class_labels_metadata(labels_path: Path = CLASS_LABELS_PATH) -> tuple[list[str], dict[str, Any]]:
    """Load saved class labels JSON and return (ordered_classes, metadata_dict)."""
    if not labels_path.exists():
        raise FileNotFoundError(f"Class labels file not found: {labels_path}")

    data = json.loads(labels_path.read_text(encoding="utf-8"))
    meta: dict[str, Any] = {}
    if isinstance(data, dict) and "classes" in data and isinstance(data["classes"], list):
        labels = [str(item) for item in data["classes"]]
        meta = data
    elif isinstance(data, list):
        labels = [str(item) for item in data]
    elif isinstance(data, dict):
        sorted_items = sorted(data.items(), key=lambda kv: int(kv[0]))
        labels = [str(val) for _, val in sorted_items]
    else:
        raise ValueError(f"Unsupported class labels format in {labels_path}")

    if not labels:
        raise ValueError(f"Class labels file is empty: {labels_path}")
    return labels, meta


def load_class_labels(labels_path: Path = CLASS_LABELS_PATH) -> list[str]:
    """Load saved class labels JSON and return an ordered list of class names."""
    labels, _ = load_class_labels_metadata(labels_path)
    return labels


def load_model_bundle(
    model_path: Path = MODEL_PATH,
    labels_path: Path = CLASS_LABELS_PATH,
    version: str | None = None,
) -> tuple[tf.keras.Model | None, list[str] | None, str | None]:
    """Load trained Keras model and class labels, validating output dimension compatibility."""
    if version is not None:
        paths = get_version_paths(version)
        model_path = paths["model"]
        labels_path = paths["labels"]

    if not model_path.exists():
        return (
            None,
            None,
            f"Trained model file not found at '{model_path}'. Please train or select a valid model.",
        )
    if not labels_path.exists():
        return (
            None,
            None,
            f"Class labels file not found at '{labels_path}'. Please train or copy class_labels.json.",
        )

    try:
        import tensorflow as tf

        labels = load_class_labels(labels_path)
        model = tf.keras.models.load_model(model_path, compile=False)
    except Exception as exc:
        return None, None, f"Failed to load trained model or class labels: {exc}"

    output_dim = model.output_shape[-1] if model.output_shape else None
    if output_dim is not None and int(output_dim) != len(labels):
        return (
            None,
            None,
            f"Model output dimension ({output_dim}) does not match class_labels count ({len(labels)}).",
        )

    return model, labels, None


def open_rgb_image(image_input: Path | str | bytes | BinaryIO | Image.Image) -> Image.Image:
    """Decode an image safely from path, bytes, file-like stream, or PIL Image into RGB format."""
    return safe_open_rgb_image(image_input)


def apply_architecture_preprocessing(arr: np.ndarray, architecture: str = "MobileNetV2") -> np.ndarray:
    """Apply exact model-specific Keras input normalization matching training."""
    arch = architecture.lower()
    if "mobilenetv3" in arch or "mobilenet_v3" in arch:
        from tensorflow.keras.applications.mobilenet_v3 import preprocess_input

        return preprocess_input(arr)
    if "efficientnet" in arch:
        from tensorflow.keras.applications.efficientnet import preprocess_input

        return preprocess_input(arr)

    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    return preprocess_input(arr)


def preprocess_image(
    image_input: Path | str | bytes | BinaryIO | Image.Image,
    target_size: tuple[int, int] = IMAGE_SIZE,
    architecture: str = "MobileNetV2",
) -> np.ndarray:
    """Convert an input image into a model-preprocessed batch tensor (1, H, W, 3)."""
    rgb_image = open_rgb_image(image_input)
    resized = rgb_image.resize(target_size, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    preprocessed = apply_architecture_preprocessing(arr, architecture=architecture)
    return np.expand_dims(preprocessed, axis=0)


def evaluate_uncertainty(probabilities: dict[str, float]) -> tuple[str, str | None]:
    """Assess prediction confidence and margin to generate clear uncertainty warnings."""
    if not probabilities:
        return "high_uncertainty", "No class probabilities were returned by the model."

    ordered = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    top_label, top_conf = ordered[0]
    second_conf = ordered[1][1] if len(ordered) > 1 else 0.0
    margin = top_conf - second_conf
    n_classes = len(probabilities)

    if top_conf < CONFIDENCE_UNCERTAIN_THRESHOLD:
        return (
            "high_uncertainty",
            f"Low confidence ({top_conf * 100:.1f}%). This image may be unclear, poorly lit, "
            f"or outside the {n_classes} supported crop-disease categories. "
            "Retake a well-lit close-up photo of a single leaf or consult an agricultural expert.",
        )

    if top_conf < CONFIDENCE_HIGH_THRESHOLD or margin < CONFIDENCE_MARGIN_THRESHOLD:
        second_label = ordered[1][0] if len(ordered) > 1 else "another class"
        return (
            "moderate_uncertainty",
            f"Moderate confidence ({top_conf * 100:.1f}% for {top_label}, "
            f"{second_conf * 100:.1f}% for {second_label}). Visual cues overlap partially; "
            "verify with additional leaf photos under even daylight.",
        )

    return "confident", None


def predict_image(
    image_input: Path | str | bytes | BinaryIO | Image.Image,
    model: tf.keras.Model | None = None,
    class_labels: list[str] | None = None,
    model_path: Path = MODEL_PATH,
    labels_path: Path = CLASS_LABELS_PATH,
    version: str = "v2",
    selected_crop: str = "Auto-Detect (All Crops)",
    enforce_quality_gate: bool = True,
    architecture: str | None = None,
) -> PredictionResult:
    """Run validated end-to-end leaf disease inference with OOD and quality safeguards."""
    resolved_arch = architecture or "MobileNetV2"
    if labels_path.exists():
        try:
            _, lbl_meta = load_class_labels_metadata(labels_path)
            if architecture is None and lbl_meta.get("architecture"):
                resolved_arch = str(lbl_meta["architecture"])
            if lbl_meta.get("image_size") and isinstance(lbl_meta["image_size"], list):
                target_size = (int(lbl_meta["image_size"][0]), int(lbl_meta["image_size"][1]))
            else:
                target_size = IMAGE_SIZE
        except Exception:
            target_size = IMAGE_SIZE
    else:
        target_size = IMAGE_SIZE

    if model is None or class_labels is None:
        loaded_model, loaded_labels, load_err = load_model_bundle(model_path, labels_path)
        if load_err or loaded_model is None or loaded_labels is None:
            return PredictionResult(success=False, error_message=load_err, model_version=version)
        model = loaded_model
        class_labels = loaded_labels

    try:
        rgb_image = open_rgb_image(image_input)
    except (UnidentifiedImageError, ValueError, FileNotFoundError, TypeError, OSError) as exc:
        return PredictionResult(
            success=False,
            error_message=f"Invalid or corrupted image input: {exc}",
            model_version=version,
            selected_crop=selected_crop,
        )

    quality_report = assess_image_quality(rgb_image)
    if enforce_quality_gate and not quality_report.is_acceptable:
        _, reject_msg = evaluate_ood_and_rejection({}, quality_report, num_classes=len(class_labels))
        return PredictionResult(
            success=True,
            predicted_label=None,
            predicted_crop=None,
            confidence=0.0,
            uncertainty_level="rejected",
            warning_message=reject_msg,
            is_rejected=True,
            rejection_reason=reject_msg,
            selected_crop=selected_crop,
            quality_report=quality_report,
            model_version=version,
            architecture=resolved_arch,
        )

    try:
        batch = preprocess_image(rgb_image, target_size=target_size, architecture=resolved_arch)
        raw_preds = model(batch, training=False).numpy()
    except Exception as exc:
        return PredictionResult(
            success=False,
            error_message=f"Inference failed: {exc}",
            model_version=version,
            selected_crop=selected_crop,
        )

    probs_vector = np.asarray(raw_preds[0], dtype=np.float64)
    if probs_vector.shape[0] != len(class_labels):
        return PredictionResult(
            success=False,
            error_message=(
                f"Model output length ({probs_vector.shape[0]}) does not match "
                f"labels ({len(class_labels)})."
            ),
            model_version=version,
        )

    total = float(np.sum(probs_vector))
    if total > 0 and abs(total - 1.0) > 1e-3:
        probs_vector = probs_vector / total

    probabilities = {
        label: float(prob)
        for label, prob in sorted(
            zip(class_labels, probs_vector), key=lambda item: item[1], reverse=True
        )
    }

    is_rejected = False
    rejection_reason: str | None = None
    if enforce_quality_gate:
        is_rejected, rejection_reason = evaluate_ood_and_rejection(
            probabilities,
            quality_report,
            num_classes=len(class_labels),
        )

    if is_rejected:
        return PredictionResult(
            success=True,
            predicted_label=None,
            predicted_crop=None,
            confidence=float(next(iter(probabilities.values()))),
            uncertainty_level="rejected",
            warning_message=rejection_reason,
            is_rejected=True,
            rejection_reason=rejection_reason,
            selected_crop=selected_crop,
            probabilities=probabilities,
            quality_report=quality_report,
            model_version=version,
            architecture=resolved_arch,
        )

    predicted_label, confidence = next(iter(probabilities.items()))
    predicted_crop = get_crop_from_label(predicted_label)
    uncertainty_level, warning_message = evaluate_uncertainty(probabilities)

    crop_scoped_probs: dict[str, float] = {}
    crop_mismatch = False
    if selected_crop and selected_crop != "Auto-Detect (All Crops)":
        crop_scoped_probs = {
            lbl: prob
            for lbl, prob in probabilities.items()
            if get_crop_from_label(lbl).lower() == selected_crop.lower()
        }
        if predicted_crop.lower() != selected_crop.lower():
            crop_mismatch = True

    return PredictionResult(
        success=True,
        predicted_label=predicted_label,
        predicted_crop=predicted_crop,
        confidence=confidence,
        uncertainty_level=uncertainty_level,
        warning_message=warning_message,
        is_rejected=False,
        crop_mismatch=crop_mismatch,
        selected_crop=selected_crop,
        probabilities=probabilities,
        crop_scoped_probabilities=crop_scoped_probs,
        disease_info=get_disease_info(predicted_label),
        quality_report=quality_report,
        model_version=version,
        architecture=resolved_arch,
    )
