"""Recommendation engine handling validated diagnoses, crop mismatches, and rejected inputs."""

from __future__ import annotations

from typing import Any

from config import REJECTED_IMAGE_WARNING, get_crop_from_label
from disease_info import (
    AGRICULTURAL_REFERENCES,
    CONFIDENCE_VS_SEVERITY_NOTE,
    GENERAL_PRECAUTIONS,
    build_recommendation_bundle,
)


def build_inconclusive_recommendation_bundle(
    rejection_reason: str | None = None,
    selected_crop: str | None = None,
    quality_warnings: list[str] | None = None,
) -> dict[str, Any]:
    """
    Build an inconclusive advisory bundle when an uploaded image is rejected.
    Explicitly omits definitive disease diagnosis and disease-specific treatments.
    """
    reason_text = rejection_reason or REJECTED_IMAGE_WARNING
    crop_hint = (
        f" Selected crop filter: {selected_crop}."
        if selected_crop and selected_crop != "Auto-Detect (All Crops)"
        else ""
    )
    return {
        "is_rejected": True,
        "predicted_label": None,
        "confidence": 0.0,
        "confidence_percent": 0.0,
        "uncertainty_level": "rejected",
        "warning_message": f"{reason_text}{crop_hint}",
        "confidence_note": CONFIDENCE_VS_SEVERITY_NOTE,
        "precautions": list(GENERAL_PRECAUTIONS),
        "quality_warnings": list(quality_warnings or []),
        "safe_next_steps": [
            "Capture a sharp, well-lit close-up photograph of a single crop leaf against a simple background.",
            "Verify that the crop belongs to AgriShield's supported crop library.",
            "Do not apply fungicides, bactericides, or insecticides based on an inconclusive scan.",
            "Consult a local agricultural extension officer or plant clinic with physical leaf samples.",
        ],
        "references": AGRICULTURAL_REFERENCES,
        "info": {
            "crop": selected_crop if selected_crop and selected_crop != "Auto-Detect (All Crops)" else "Inconclusive",
            "condition": "Inconclusive / Rejected",
            "disease_name": "Inconclusive Screening — No Definitive Diagnosis",
            "scientific_name": "N/A",
            "disease_category": "Rejected / Out-of-Distribution",
            "is_healthy": False,
            "pathogen": "Not determined",
            "severity_badge": "Inconclusive Input",
            "summary": (
                "AgriShield withheld disease classification because the image failed quality, "
                "foliage-presence, confidence, or out-of-distribution uncertainty checks."
            ),
        },
    }


def generate_full_recommendation(
    *,
    predicted_label: str | None,
    confidence: float,
    uncertainty_level: str,
    warning_message: str | None = None,
    is_rejected: bool = False,
    selected_crop: str = "Auto-Detect (All Crops)",
    crop_mismatch: bool = False,
    quality_warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Produce the complete offline agronomic recommendation payload for UI and PDF export."""
    if is_rejected or not predicted_label:
        return build_inconclusive_recommendation_bundle(
            rejection_reason=warning_message,
            selected_crop=selected_crop,
            quality_warnings=quality_warnings,
        )

    bundle = build_recommendation_bundle(
        predicted_label=predicted_label,
        confidence=confidence,
        uncertainty_level=uncertainty_level,
        warning_message=warning_message,
    )
    bundle["is_rejected"] = False
    bundle["crop_mismatch"] = crop_mismatch
    bundle["selected_crop"] = selected_crop
    bundle["predicted_crop"] = get_crop_from_label(predicted_label)
    bundle["quality_warnings"] = list(quality_warnings or [])

    if crop_mismatch and selected_crop != "Auto-Detect (All Crops)":
        bundle["mismatch_note"] = (
            f"You selected '{selected_crop}', whereas the global multi-crop classifier's highest "
            f"overall match was '{predicted_label}' ({confidence * 100:.1f}%). AgriShield does not "
            f"force an incompatible label—please verify that the uploaded image is actually a "
            f"{selected_crop} leaf or review the {selected_crop}-scoped candidates below."
        )
    else:
        bundle["mismatch_note"] = None
    return bundle
