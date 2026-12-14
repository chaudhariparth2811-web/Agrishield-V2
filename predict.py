"""Inference, image preprocessing, and uncertainty evaluation for AgriShield."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

if TYPE_CHECKING:
    import tensorflow as tf

from config import (
    CLASS_LABELS_PATH,
    CONFIDENCE_HIGH_THRESHOLD,
    CONFIDENCE_MARGIN_THRESHOLD,
    CONFIDENCE_UNCERTAIN_THRESHOLD,
    IMAGE_SIZE,
    MODEL_PATH,
)
from disease_info import get_disease_info


@dataclass
class PredictionResult:
    """Structured prediction payload returned to UI or CLI callers."""

    success: bool
    predicted_label: str | None = None
    confidence: float = 0.0
    uncertainty_level: str = "unknown"
    warning_message: str | None = None
    probabilities: dict[str, float] = field(default_factory=dict)
    disease_info: dict[str, Any] = field(default_factory=dict)
    error_message: str | None = None


def load_class_labels(labels_path: Path = CLASS_LABELS_PATH) -> list[str]:
    """Load saved class labels JSON and return an ordered list of class names."""
    if not labels_path.exists():
        raise FileNotFoundError(f"Class labels file not found: {labels_path}")

    data = json.loads(labels_path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "classes" in data and isinstance(data["classes"], list):
        labels = [str(item) for item in data["classes"]]
    elif isinstance(data, list):
        labels = [str(item) for item in data]
    elif isinstance(data, dict):
        # Support {"0": "Class A", "1": "Class B"} mapping.
        sorted_items = sorted(data.items(), key=lambda kv: int(kv[0]))
        labels = [str(val) for _, val in sorted_items]
    else:
        raise ValueError(f"Unsupported class labels format in {labels_path}")

    if not labels:
        raise ValueError(f"Class labels file is empty: {labels_path}")
    return labels


def load_model_bundle(
    model_path: Path = MODEL_PATH,
    labels_path: Path = CLASS_LABELS_PATH,
) -> tuple[tf.keras.Model | None, list[str] | None, str | None]:
    """Load trained Keras model and class labels, returning a helpful error if unavailable."""
    if not model_path.exists():
        return (
            None,
            None,
            f"Trained model file not found at '{model_path}'. Please train the model first.",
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
        model = tf.keras.models.load_model(model_path)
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
    """Decode an image from path, bytes, file-like stream, or PIL Image into RGB format."""
    if isinstance(image_input, Image.Image):
        img = image_input.copy()
    elif isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        img = Image.open(path)
    elif isinstance(image_input, (bytes, bytearray)):
        if not image_input:
            raise ValueError("Uploaded image data is empty.")
        img = Image.open(io.BytesIO(image_input))
    elif hasattr(image_input, "read"):
        raw = image_input.read()
        if hasattr(image_input, "seek"):
            image_input.seek(0)
        if not raw:
            raise ValueError("Uploaded image stream is empty.")
        img = Image.open(io.BytesIO(raw))
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input).__name__}")

    img = ImageOps.exif_transpose(img)
    if img.width == 0 or img.height == 0:
        raise ValueError("Image has invalid zero dimensions.")
    return img.convert("RGB")


def preprocess_image(
    image_input: Path | str | bytes | BinaryIO | Image.Image,
    target_size: tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray:
    """Convert an input image into a MobileNetV2-preprocessed batch tensor (1, H, W, 3)."""
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    rgb_image = open_rgb_image(image_input)
    resized = rgb_image.resize(target_size, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    preprocessed = preprocess_input(arr)
    return np.expand_dims(preprocessed, axis=0)


def evaluate_uncertainty(probabilities: dict[str, float]) -> tuple[str, str | None]:
    """Assess prediction confidence and margin to generate clear uncertainty warnings."""
    if not probabilities:
        return "high_uncertainty", "No class probabilities were returned by the model."

    ordered = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    top_label, top_conf = ordered[0]
    second_conf = ordered[1][1] if len(ordered) > 1 else 0.0
    margin = top_conf - second_conf

    if top_conf < CONFIDENCE_UNCERTAIN_THRESHOLD:
        return (
            "high_uncertainty",
            f"Low confidence ({top_conf * 100:.1f}%). This image may be unclear, poorly lit, "
            "or outside the 4 supported Tomato/Potato classes (for example, another crop, "
            "a different disease such as Late Blight, or a non-leaf background). "
            "Retake a well-lit close-up photo of a single leaf or consult an agronomist.",
        )

    if top_conf < CONFIDENCE_HIGH_THRESHOLD or margin < CONFIDENCE_MARGIN_THRESHOLD:
        second_label = ordered[1][0] if len(ordered) > 1 else "another class"
        return (
            "moderate_uncertainty",
            f"Moderate confidence ({top_conf * 100:.1f}% for {top_label}, "
            f"{second_conf * 100:.1f}% for {second_label}). Visual cues are somewhat ambiguous; "
            "verify with additional leaf photos under even daylight.",
        )

    return "confident", None


def predict_image(
    image_input: Path | str | bytes | BinaryIO | Image.Image,
    model: tf.keras.Model | None = None,
    class_labels: list[str] | None = None,
    model_path: Path = MODEL_PATH,
    labels_path: Path = CLASS_LABELS_PATH,
) -> PredictionResult:
    """Run end-to-end leaf disease inference on an uploaded image."""
    if model is None or class_labels is None:
        loaded_model, loaded_labels, load_err = load_model_bundle(model_path, labels_path)
        if load_err or loaded_model is None or loaded_labels is None:
            return PredictionResult(success=False, error_message=load_err)
        model = loaded_model
        class_labels = loaded_labels

    try:
        batch = preprocess_image(image_input)
        raw_preds = model.predict(batch, verbose=0)
    except (UnidentifiedImageError, ValueError, FileNotFoundError, TypeError) as exc:
        return PredictionResult(success=False, error_message=f"Invalid image input: {exc}")
    except Exception as exc:
        return PredictionResult(success=False, error_message=f"Inference failed: {exc}")

    probs_vector = np.asarray(raw_preds[0], dtype=np.float64)
    if probs_vector.shape[0] != len(class_labels):
        return PredictionResult(
            success=False,
            error_message=(
                f"Model output length ({probs_vector.shape[0]}) does not match "
                f"labels ({len(class_labels)})."
            ),
        )

    # Normalize defensively in case a custom model omits softmax normalization.
    total = float(np.sum(probs_vector))
    if total > 0 and abs(total - 1.0) > 1e-3:
        probs_vector = probs_vector / total

    probabilities = {
        label: float(prob)
        for label, prob in sorted(
            zip(class_labels, probs_vector), key=lambda item: item[1], reverse=True
        )
    }

    predicted_label, confidence = next(iter(probabilities.items()))
    uncertainty_level, warning_message = evaluate_uncertainty(probabilities)

    return PredictionResult(
        success=True,
        predicted_label=predicted_label,
        confidence=confidence,
        uncertainty_level=uncertainty_level,
        warning_message=warning_message,
        probabilities=probabilities,
        disease_info=get_disease_info(predicted_label),
    )
