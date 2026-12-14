"""Tests for configuration constants, class normalization, and disease knowledge."""

from config import CANONICAL_CLASSES, CANONICAL_TO_PLANTVILLAGE, normalize_class_name
from disease_info import DISEASE_KNOWLEDGE, get_disease_info


def test_canonical_classes_complete():
    assert CANONICAL_CLASSES == [
        "Potato Early Blight",
        "Potato Healthy",
        "Tomato Early Blight",
        "Tomato Healthy",
    ]
    assert set(CANONICAL_TO_PLANTVILLAGE.keys()) == set(CANONICAL_CLASSES)


def test_normalize_class_name_variants():
    assert normalize_class_name("Potato___Early_blight") == "Potato Early Blight"
    assert normalize_class_name("Potato___healthy") == "Potato Healthy"
    assert normalize_class_name("Tomato___Early_blight") == "Tomato Early Blight"
    assert normalize_class_name("Tomato___healthy") == "Tomato Healthy"
    assert normalize_class_name("tomato early blight") == "Tomato Early Blight"
    assert normalize_class_name("Apple___Black_rot") is None


def test_disease_knowledge_complete():
    for cls in CANONICAL_CLASSES:
        assert cls in DISEASE_KNOWLEDGE
        info = get_disease_info(cls)
        assert info["summary"]
        assert len(info["symptoms"]) >= 2
        assert len(info["prevention"]) >= 3
        assert len(info["recommendations"]) >= 2
        assert isinstance(info["is_healthy"], bool)

    fallback = get_disease_info("Unrecognized Class")
    assert fallback["crop"] == "Unknown"
    assert fallback["recommendations"]
