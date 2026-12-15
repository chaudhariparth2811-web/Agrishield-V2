"""Image security validation, quality checks, and out-of-distribution safeguards for AgriShield V2."""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import math
from pathlib import Path
import re
from typing import Any, BinaryIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from config import (
    ALLOWED_IMAGE_EXTENSIONS,
    MAX_UPLOAD_FILE_BYTES,
    MIN_IMAGE_DIMENSION,
    MIN_GREEN_Foliage_RATIO,
    OOD_ENTROPY_THRESHOLD,
    REJECTED_IMAGE_WARNING,
)


@dataclass
class ImageQualityReport:
    """Diagnostic metrics from pre-inference image validation."""

    is_valid: bool
    is_acceptable: bool
    width: int = 0
    height: int = 0
    mean_brightness: float = 0.0
    contrast_std: float = 0.0
    blur_score: float = 0.0
    foliage_ratio: float = 0.0
    saturation_mean: float = 0.0
    rejection_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def sanitize_filename(filename: str | None) -> str:
    """Strip unsafe path characters from uploaded filenames."""
    if not filename:
        return "uploaded_leaf.jpg"
    base = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned or "uploaded_leaf.jpg"


def validate_uploaded_file_metadata(filename: str | None, size_bytes: int) -> tuple[bool, str | None]:
    """Validate uploaded filename extension and byte-size bounds."""
    if size_bytes <= 0:
        return False, "Uploaded file is empty."
    if size_bytes > MAX_UPLOAD_FILE_BYTES:
        mb = MAX_UPLOAD_FILE_BYTES / (1024 * 1024)
        return False, f"Uploaded file exceeds the {mb:.0f} MB upload limit."
    if filename:
        ext = Path(filename).suffix.lower()
        if ext and ext not in ALLOWED_IMAGE_EXTENSIONS:
            return False, f"Unsupported file type '{ext}'. Allowed formats: JPG, JPEG, PNG."
    return True, None


def safe_open_rgb_image(image_input: Path | str | bytes | BinaryIO | Image.Image) -> Image.Image:
    """Safely decode an image from path, bytes, stream, or PIL Image with EXIF orientation fix."""
    if isinstance(image_input, Image.Image):
        img = image_input.copy()
    elif isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        if path.stat().st_size > MAX_UPLOAD_FILE_BYTES:
            raise ValueError("Image file exceeds maximum allowed upload size.")
        if path.stat().st_size == 0:
            raise ValueError("Image file is empty.")
        img = Image.open(path)
    elif isinstance(image_input, (bytes, bytearray)):
        if not image_input:
            raise ValueError("Uploaded image data is empty.")
        if len(image_input) > MAX_UPLOAD_FILE_BYTES:
            raise ValueError("Uploaded image exceeds maximum allowed size.")
        img = Image.open(io.BytesIO(image_input))
    elif hasattr(image_input, "read"):
        raw = image_input.read()
        if hasattr(image_input, "seek"):
            image_input.seek(0)
        if not raw:
            raise ValueError("Uploaded image stream is empty.")
        if len(raw) > MAX_UPLOAD_FILE_BYTES:
            raise ValueError("Uploaded image exceeds maximum allowed size.")
        img = Image.open(io.BytesIO(raw))
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input).__name__}")

    img = ImageOps.exif_transpose(img)
    if img.width <= 0 or img.height <= 0:
        raise ValueError("Image has invalid zero dimensions.")
    return img.convert("RGB")


def _compute_laplacian_variance(gray: np.ndarray) -> float:
    """Compute discrete 2D Laplacian variance as a fast, dependency-free sharpness metric."""
    # Pad by 1 pixel and apply 4-neighbor Laplacian kernel: [0,1,0; 1,-4,1; 0,1,0]
    padded = np.pad(gray, 1, mode="edge")
    lap = (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - 4.0 * padded[1:-1, 1:-1]
    )
    return float(np.var(lap))


def _compute_spatial_correlation(gray: np.ndarray) -> float:
    """Compute horizontal adjacent-pixel correlation to distinguish real photos from random static."""
    left = gray[:, :-1].ravel()
    right = gray[:, 1:].ravel()
    std_l = float(np.std(left))
    std_r = float(np.std(right))
    if std_l < 1e-5 or std_r < 1e-5:
        return 1.0
    corr = float(np.mean((left - np.mean(left)) * (right - np.mean(right))) / (std_l * std_r))
    return corr


def _compute_foliage_pixel_ratio(rgb_arr: np.ndarray) -> tuple[float, float]:
    """
    Estimate fraction of pixels matching plant leaf hues (green, olive, chlorotic yellow-green)
    vs non-foliage scenes (blue sky, skin/peach tones, gray concrete, neon/black).
    """
    norm = rgb_arr.astype(np.float32) / 255.0
    r, g, b = norm[..., 0], norm[..., 1], norm[..., 2]
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    delta = max_c - min_c
    sat = np.where(max_c > 1e-5, delta / np.maximum(max_c, 1e-5), 0.0)

    hue = np.zeros_like(max_c)
    mask_nz = delta > 1e-5
    r_eq = mask_nz & (max_c == r)
    g_eq = mask_nz & (max_c == g)
    b_eq = mask_nz & (max_c == b)
    hue[r_eq] = 60.0 * (((g[r_eq] - b[r_eq]) / delta[r_eq]) % 6.0)
    hue[g_eq] = 60.0 * (((b[g_eq] - r[g_eq]) / delta[g_eq]) + 2.0)
    hue[b_eq] = 60.0 * (((r[b_eq] - g[b_eq]) / delta[b_eq]) + 4.0)

    # Plant chlorophyll/yellow-green leaf tones span ~34 deg (golden-yellow) to ~165 deg (deep green),
    # intentionally excluding peach/orange human skin tones (~15-32 deg).
    foliage_hue_mask = (hue >= 34.0) & (hue <= 165.0) & (sat >= 0.12) & (max_c >= 0.10)
    exg_mask = (2.0 * g - r - b) > 0.03
    combined = foliage_hue_mask | exg_mask
    return float(np.mean(combined)), float(np.mean(sat))


def assess_image_quality(
    rgb_image: Image.Image,
    min_dim: int = MIN_IMAGE_DIMENSION,
    blur_threshold: float = 18.0,
    min_brightness: float = 24.0,
    max_brightness: float = 242.0,
    min_contrast: float = 10.0,
    min_foliage_ratio: float = MIN_GREEN_Foliage_RATIO,
) -> ImageQualityReport:
    """Evaluate image dimensions, lighting, blur, contrast, noise structure, and leaf-color presence."""
    w, h = rgb_image.size
    reasons: list[str] = []
    warnings: list[str] = []

    if w < min_dim or h < min_dim:
        reasons.append(
            f"Image resolution ({w}x{h}) is too small; minimum {min_dim}x{min_dim} pixels required."
        )

    probe = rgb_image.resize((224, 224), Image.Resampling.BILINEAR)
    arr = np.asarray(probe, dtype=np.float32)
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]

    mean_brightness = float(np.mean(gray))
    p90_brightness = float(np.percentile(gray, 90))
    contrast_std = float(np.std(gray))
    blur_score = _compute_laplacian_variance(gray)
    spatial_corr = _compute_spatial_correlation(gray)
    foliage_ratio, sat_mean = _compute_foliage_pixel_ratio(arr)

    if mean_brightness < min_brightness and p90_brightness < 38.0:
        reasons.append(
            f"Image is too dark (mean luminance {mean_brightness:.1f}/255). "
            "Retake the photograph in clear daylight."
        )
    elif mean_brightness > max_brightness:
        reasons.append(
            f"Image is severely overexposed/washed out (mean luminance {mean_brightness:.1f}/255)."
        )

    if contrast_std < min_contrast:
        reasons.append(
            f"Image lacks visual detail or is nearly uniform (contrast std {contrast_std:.1f})."
        )

    if spatial_corr < 0.35:
        reasons.append(
            f"Image exhibits uncorrelated pixel noise rather than natural leaf structure (corr={spatial_corr:.2f})."
        )

    if blur_score < blur_threshold:
        reasons.append(
            f"Image appears severely blurry or out of focus (sharpness score {blur_score:.1f})."
        )
    elif blur_score < blur_threshold * 2.0:
        warnings.append("Image is slightly soft; a sharper close-up leaf photo improves reliability.")

    if foliage_ratio < min_foliage_ratio:
        reasons.append(
            f"Very little green/yellow-green plant foliage detected ({foliage_ratio * 100:.1f}%). "
            "This may be a non-leaf photo (person, animal, vehicle, document, or indoor scene)."
        )

    return ImageQualityReport(
        is_valid=True,
        is_acceptable=len(reasons) == 0,
        width=w,
        height=h,
        mean_brightness=round(mean_brightness, 2),
        contrast_std=round(contrast_std, 2),
        blur_score=round(blur_score, 2),
        foliage_ratio=round(foliage_ratio, 4),
        saturation_mean=round(sat_mean, 4),
        rejection_reasons=reasons,
        warnings=warnings,
    )


def compute_prediction_entropy(probabilities: dict[str, float]) -> float:
    """Compute Shannon entropy (in nats) of the softmax probability distribution."""
    entropy = 0.0
    for p in probabilities.values():
        if p > 1e-12:
            entropy -= float(p) * math.log(float(p))
    return float(entropy)


def evaluate_ood_and_rejection(
    probabilities: dict[str, float],
    quality: ImageQualityReport,
    min_confidence: float = 0.55,
    max_entropy: float = OOD_ENTROPY_THRESHOLD,
    num_classes: int = 46,
) -> tuple[bool, str | None]:
    """
    Determine whether an input must be rejected rather than given a definitive diagnosis.
    Combines pre-inference image quality/foliage gates with post-inference confidence & entropy.
    """
    if not quality.is_acceptable:
        detail = " ".join(quality.rejection_reasons)
        return True, f"{REJECTED_IMAGE_WARNING} ({detail})"

    if not probabilities:
        return True, REJECTED_IMAGE_WARNING

    ordered = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    top_conf = ordered[0][1]
    second_conf = ordered[1][1] if len(ordered) > 1 else 0.0
    margin = top_conf - second_conf
    entropy = compute_prediction_entropy(probabilities)
    # Scale entropy threshold smoothly for smaller models (e.g. V1 4-class vs V2 40+ class)
    effective_max_entropy = max_entropy if num_classes >= 10 else 1.15

    if top_conf < min_confidence:
        return True, (
            f"{REJECTED_IMAGE_WARNING} (Model confidence {top_conf * 100:.1f}% is below "
            f"the {min_confidence * 100:.0f}% acceptance threshold.)"
        )

    if entropy > effective_max_entropy and top_conf < 0.65:
        return True, (
            f"{REJECTED_IMAGE_WARNING} (High predictive uncertainty / diffuse probability "
            f"distribution across unrelated classes, entropy={entropy:.2f}.)"
        )

    if margin < 0.05 and top_conf < 0.55:
        return True, (
            f"{REJECTED_IMAGE_WARNING} (Ambiguous top predictions with {margin * 100:.1f}% margin.)"
        )

    return False, None
