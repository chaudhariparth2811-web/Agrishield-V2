"""Offline multi-crop agronomic knowledge base interface for AgriShield V2."""

from __future__ import annotations

from typing import Any

from config import CROP_CLASSES_MAP, V2_CANONICAL_CLASSES, normalize_class_name
from knowledge_base import load_all_knowledge_records
from knowledge_base.references import GENERAL_REFERENCES

CONFIDENCE_VS_SEVERITY_NOTE: str = (
    "Model confidence (%) indicates how certain the CNN is that the uploaded leaf image "
    "matches one of the trained crop-disease categories. It does NOT measure disease severity, "
    "field infection percentage, or yield loss."
)

UNSUPPORTED_CLASS_CAUTION: str = (
    "AgriShield evaluates only its trained multi-crop categories. Leaves from unsupported "
    "crops, rare nutrient disorders, abiotic chemical/frost injuries, or non-leaf scenes "
    "may be rejected or misclassified—especially when confidence is low or ambiguous."
)

GENERAL_PRECAUTIONS: list[str] = [
    CONFIDENCE_VS_SEVERITY_NOTE,
    UNSUPPORTED_CLASS_CAUTION,
    "Do not apply unverified pesticide mixtures or exceed approved product label dosages; "
    "always follow local agricultural extension recommendations and registered product labels.",
    "Wear appropriate protective equipment (gloves, eye/skin protection) when handling crop "
    "protection products and strictly observe pre-harvest intervals (PHI).",
    "This system provides preliminary AI screening and educational guidance—consult a "
    "certified agronomist or local agricultural extension officer for critical field decisions.",
]

AGRICULTURAL_REFERENCES: list[str] = list(GENERAL_REFERENCES)

DISEASE_KNOWLEDGE: dict[str, dict[str, Any]] = load_all_knowledge_records()


def get_disease_info(label: str) -> dict[str, Any]:
    """Return structured disease knowledge for any supported V1 or V2 class label."""
    canonical = normalize_class_name(label, valid_classes=list(DISEASE_KNOWLEDGE.keys())) or label
    if canonical in DISEASE_KNOWLEDGE:
        return DISEASE_KNOWLEDGE[canonical]
    return {
        "class_id": "unknown",
        "class_label": label,
        "crop": "Unknown",
        "condition": label,
        "disease_name": label,
        "scientific_name": "Unclassified",
        "disease_category": "Unclassified",
        "is_healthy": False,
        "pathogen": "Not specified",
        "severity_badge": "Review Recommended",
        "summary": f"Prediction class '{label}' does not have a configured knowledge record.",
        "cause": "Unrecognized crop or disease category outside AgriShield's validated dataset classes.",
        "favorable_conditions": "Not applicable.",
        "symptoms": ["Inspect leaf manually for lesions, discoloration, or pest activity."],
        "production_impact": "Consult an agricultural specialist to evaluate potential crop impact.",
        "immediate_action_plan": [
            {
                "step": "Step 1: Manual Inspection",
                "detail": "Visually inspect the plant and photograph multiple leaves in clear daylight.",
            },
            {
                "step": "Step 2: Expert Verification",
                "detail": "Share samples with a local agricultural extension officer before applying treatments.",
            },
        ],
        "treatment_and_recovery": {
            "recommended_options": ["Verify crop species and symptoms with a qualified agronomist before treatment."],
            "organic_biological_options": ["Avoid unverified sprays until diagnosis is confirmed."],
            "fungicide_guidance": "Only use locally registered products per approved labels after expert confirmation.",
            "irrigation_management": "Water at the root zone in the morning to avoid unnecessary leaf wetness.",
            "soil_and_nutrient_management": "Maintain balanced soil fertility and drainage.",
            "crop_recovery_and_monitoring": "Monitor adjacent plants closely for symptom progression.",
            "when_to_consult_expert": "Consult a local agricultural expert immediately for unrecognized categories.",
        },
        "prevention_measures": {
            "plant_spacing": "Maintain adequate spacing for airflow.",
            "crop_rotation": "Follow multi-season crop rotation.",
            "watering_practices": "Prefer morning root-zone watering.",
            "regular_inspection": "Scout foliage weekly.",
            "field_sanitation": "Remove infected debris and sanitize tools.",
            "balanced_fertilization": "Apply soil-test-based balanced nutrients.",
            "resistant_varieties": "Use certified disease-free seed/transplants.",
        },
        "prevention": [
            "Follow standard crop rotation, field sanitation, and root-zone irrigation.",
            "Inspect leaves weekly for early lesions or pest activity.",
            "Use certified disease-free planting material.",
        ],
        "recommendations": [
            "Consult an agricultural specialist for confirmation.",
            "Avoid unverified chemical applications.",
        ],
        "recovery_monitoring_plan": {
            "schedule_disclaimer": "Monitoring schedule only; seek local expert confirmation for unrecognized classes.",
            "timeline": [
                {"window": "Day 1: Immediate Action", "action": "Document symptoms and isolate severely affected foliage if appropriate."},
                {"window": "Days 2–3: Treatment & Monitoring", "action": "Consult an agricultural extension officer for diagnosis."},
                {"window": "Day 7: Check for New Symptoms", "action": "Re-inspect surrounding plants for spread."},
                {"window": "Day 14: Review Crop Condition", "action": "Review plant vigor with extension guidance."},
            ],
        },
        "healthy_guidance": None,
        "limitations": "Category not present in validated training dataset.",
        "references": AGRICULTURAL_REFERENCES,
    }


def get_crop_library_summary(active_classes: list[str] | None = None) -> list[dict[str, Any]]:
    """Return structured crop library rows for the UI crop browser."""
    classes = active_classes or list(V2_CANONICAL_CLASSES)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for cls in classes:
        info = get_disease_info(cls)
        crop = info.get("crop", cls.split(" ", 1)[0])
        grouped.setdefault(crop, []).append(
            {
                "class_label": cls,
                "disease_name": info.get("disease_name", cls),
                "scientific_name": info.get("scientific_name", ""),
                "disease_category": info.get("disease_category", ""),
                "is_healthy": bool(info.get("is_healthy", False)),
                "summary": info.get("summary", ""),
                "limitations": info.get("limitations", ""),
            }
        )
    return [
        {"crop": crop, "categories": items, "count": len(items)}
        for crop, items in sorted(grouped.items())
    ]


def build_recommendation_bundle(
    predicted_label: str,
    confidence: float,
    uncertainty_level: str = "confident",
    warning_message: str | None = None,
) -> dict[str, Any]:
    """Build a complete, offline recommendation payload for UI display and PDF export."""
    info = get_disease_info(predicted_label)
    return {
        "predicted_label": predicted_label,
        "confidence": float(confidence),
        "confidence_percent": round(float(confidence) * 100.0, 2),
        "uncertainty_level": uncertainty_level,
        "warning_message": warning_message,
        "confidence_note": CONFIDENCE_VS_SEVERITY_NOTE,
        "precautions": list(GENERAL_PRECAUTIONS),
        "info": info,
    }
