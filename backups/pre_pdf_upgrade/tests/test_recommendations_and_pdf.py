"""Tests for the Disease Treatment, Prevention, Recovery & PDF Recommendation System."""

from PIL import Image

from config import CANONICAL_CLASSES
from disease_info import (
    CONFIDENCE_VS_SEVERITY_NOTE,
    build_recommendation_bundle,
    get_disease_info,
)
from report_generator import generate_diagnosis_pdf


def test_all_four_classes_have_distinct_complete_recommendations():
    seen_causes = set()
    seen_summaries = set()

    for cls in CANONICAL_CLASSES:
        info = get_disease_info(cls)
        assert info["crop"] in ("Potato", "Tomato")
        assert info["disease_name"]
        assert info["cause"]
        assert info["production_impact"]
        assert len(info["symptoms"]) >= 2
        assert len(info["immediate_action_plan"]) >= 3

        tr = info["treatment_and_recovery"]
        for key in (
            "recommended_options",
            "organic_biological_options",
            "fungicide_guidance",
            "irrigation_management",
            "soil_and_nutrient_management",
            "crop_recovery_and_monitoring",
            "when_to_consult_expert",
        ):
            assert tr.get(key), f"Missing treatment key '{key}' for {cls}"

        pm = info["prevention_measures"]
        for key in (
            "plant_spacing",
            "crop_rotation",
            "watering_practices",
            "regular_inspection",
            "field_sanitation",
            "balanced_fertilization",
            "resistant_varieties",
        ):
            assert pm.get(key), f"Missing prevention key '{key}' for {cls}"

        rp = info["recovery_monitoring_plan"]
        disclaimer_lower = rp["schedule_disclaimer"].lower()
        assert "not a guaranteed recovery" in disclaimer_lower or "not a disease recovery" in disclaimer_lower
        windows = [item["window"] for item in rp["timeline"]]
        assert len(windows) == 4
        assert windows[0].startswith("Day 1")
        assert "Days 2" in windows[1]
        assert windows[2].startswith("Day 7")
        assert windows[3].startswith("Day 14")

        if info["is_healthy"]:
            hg = info["healthy_guidance"]
            assert hg is not None
            assert hg["status_summary"]
            assert len(hg["crop_maintenance_tips"]) >= 2
            assert len(hg["disease_prevention_measures"]) >= 2
            assert len(hg["water_and_nutrient_guidance"]) >= 2
        else:
            assert info["healthy_guidance"] is None

        assert len(info["references"]) >= 2
        seen_causes.add(info["cause"])
        seen_summaries.add(info["summary"])

    # Confirm recommendations are tailored rather than identical across classes.
    assert len(seen_causes) == 4
    assert len(seen_summaries) == 4


def test_recommendation_bundle_distinguishes_confidence_from_severity():
    bundle = build_recommendation_bundle(
        predicted_label="Tomato Early Blight",
        confidence=0.52,
        uncertainty_level="high_uncertainty",
        warning_message="Low confidence (52.0%).",
    )
    assert bundle["confidence_note"] == CONFIDENCE_VS_SEVERITY_NOTE
    assert "does not measure disease severity" in bundle["confidence_note"].lower()
    assert any("other crops" in p.lower() and "misclassified" in p.lower() for p in bundle["precautions"])
    assert bundle["warning_message"] == "Low confidence (52.0%)."


def test_generate_diagnosis_pdf_for_all_classes():
    dummy_leaf = Image.new("RGB", (224, 224), color=(55, 145, 70))
    for cls in CANONICAL_CLASSES:
        probs = {c: (0.91 if c == cls else 0.03) for c in CANONICAL_CLASSES}
        pdf_bytes = generate_diagnosis_pdf(
            predicted_label=cls,
            confidence=0.91,
            probabilities=probs,
            uncertainty_level="confident",
            warning_message=None,
            source_name=f"{cls} sample",
            leaf_image=dummy_leaf,
        )
        assert isinstance(pdf_bytes, bytes)
        assert pdf_bytes.startswith(b"%PDF-")
        assert len(pdf_bytes) > 2000


def test_generate_diagnosis_pdf_handles_unicode_and_uncertainty_without_image():
    pdf_bytes = generate_diagnosis_pdf(
        predicted_label="Potato Early Blight",
        confidence=0.55,
        probabilities={"Potato Early Blight": 0.55, "Tomato Early Blight": 0.45},
        uncertainty_level="high_uncertainty",
        warning_message="Low confidence — check temperature 24–29 °C • monitor closely.",
        source_name="field_leaf_01.jpg",
        leaf_image=None,
    )
    assert pdf_bytes.startswith(b"%PDF-")
