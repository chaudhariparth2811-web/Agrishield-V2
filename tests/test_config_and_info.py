"""Tests for V1/V2 configuration, class normalization, and 46-class knowledge base coverage."""

from config import (
    CANONICAL_TO_PLANTVILLAGE,
    SUPPORTED_CROPS,
    V1_CANONICAL_CLASSES,
    V2_CANONICAL_CLASSES,
    normalize_class_name,
)
from disease_info import DISEASE_KNOWLEDGE, get_crop_library_summary, get_disease_info


def test_v1_and_v2_canonical_classes_complete():
    assert V1_CANONICAL_CLASSES == [
        "Potato Early Blight",
        "Potato Healthy",
        "Tomato Early Blight",
        "Tomato Healthy",
    ]
    assert set(CANONICAL_TO_PLANTVILLAGE.keys()) == set(V1_CANONICAL_CLASSES)
    assert len(SUPPORTED_CROPS) >= 10
    assert len(V2_CANONICAL_CLASSES) >= 30
    assert V2_CANONICAL_CLASSES == sorted(V2_CANONICAL_CLASSES)


def test_normalize_class_name_variants():
    assert normalize_class_name("Potato___Early_blight") == "Potato Early Blight"
    assert normalize_class_name("Potato___healthy") == "Potato Healthy"
    assert normalize_class_name("Tomato___Early_blight") == "Tomato Early Blight"
    assert normalize_class_name("Tomato___healthy") == "Tomato Healthy"
    assert normalize_class_name("Corn_(maize)___Common_rust_") == "Maize Common Rust"
    assert normalize_class_name("Apple___Apple_scab") == "Apple Scab"
    assert normalize_class_name("tomato early blight") == "Tomato Early Blight"
    assert normalize_class_name("Nonexistent_Crop___Fake", valid_classes=V1_CANONICAL_CLASSES) is None


def test_disease_knowledge_complete_for_all_v2_classes():
    for cls in V2_CANONICAL_CLASSES:
        assert cls in DISEASE_KNOWLEDGE, f"Missing knowledge record for {cls}"
        info = get_disease_info(cls)
        assert info["class_id"]
        assert info["crop"] in SUPPORTED_CROPS
        assert info["scientific_name"]
        assert info["disease_category"]
        assert info["summary"]
        assert info["favorable_conditions"]
        assert len(info["symptoms"]) >= 2
        assert len(info["prevention"]) >= 3
        assert len(info["recommendations"]) >= 2
        assert isinstance(info["is_healthy"], bool)
        assert len(info["references"]) >= 2
        if info["is_healthy"]:
            assert info["healthy_guidance"] is not None
        else:
            assert info["healthy_guidance"] is None

    lib = get_crop_library_summary(V2_CANONICAL_CLASSES)
    assert len(lib) == len(SUPPORTED_CROPS)

    fallback = get_disease_info("Unrecognized Class")
    assert fallback["crop"] == "Unknown"
    assert fallback["recommendations"]
