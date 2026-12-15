"""Tests for V2 disease recommendations, crop mismatch handling, and ReportLab A4 PDF generation."""

from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from config import V2_CANONICAL_CLASSES
from disease_info import CONFIDENCE_VS_SEVERITY_NOTE, build_recommendation_bundle, get_disease_info
from recommendation_engine import generate_full_recommendation
from report_generator import build_report_filename, generate_diagnosis_pdf, generate_report_id


def test_all_v2_classes_have_distinct_complete_recommendations():
    seen_summaries = set()

    for cls in V2_CANONICAL_CLASSES:
        info = get_disease_info(cls)
        assert info["crop"]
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
        assert len(rp["timeline"]) == 4

        if info["is_healthy"]:
            hg = info["healthy_guidance"]
            assert hg is not None and hg["status_summary"]
        else:
            assert info["healthy_guidance"] is None

        assert len(info["references"]) >= 2
        seen_summaries.add(info["summary"])

    assert len(seen_summaries) == len(V2_CANONICAL_CLASSES)


def test_recommendation_bundle_and_inconclusive_handling():
    bundle = build_recommendation_bundle(
        predicted_label="Rice Leaf Blast",
        confidence=0.52,
        uncertainty_level="high_uncertainty",
        warning_message="Low confidence (52.0%).",
    )
    assert bundle["confidence_note"] == CONFIDENCE_VS_SEVERITY_NOTE
    assert "does not measure disease severity" in bundle["confidence_note"].lower()

    inc = generate_full_recommendation(
        predicted_label=None,
        confidence=0.0,
        uncertainty_level="rejected",
        warning_message="Rejected test input.",
        is_rejected=True,
        selected_crop="Cotton",
    )
    assert inc["is_rejected"] is True
    assert inc["predicted_label"] is None
    assert "treatment_and_recovery" not in inc["info"]


def test_report_filename_and_unique_id_format():
    dt = datetime(2026, 12, 14, 21, 42, 10, tzinfo=timezone.utc)
    assert build_report_filename("Potato Early Blight", dt) == "AgriShield_Potato_Early_Blight_20261214.pdf"
    assert build_report_filename("Rice Leaf Blast", dt) == "AgriShield_Rice_Leaf_Blast_20261214.pdf"
    assert build_report_filename(None, dt, is_rejected=True) == "AgriShield_Inconclusive_Screening_20261214.pdf"

    rid1 = generate_report_id(dt)
    rid2 = generate_report_id(dt)
    assert rid1.startswith("AGRI-20261214-214210-") and rid1 != rid2


def test_generate_diagnosis_pdf_for_all_v2_classes_and_rejected():
    dummy_leaf = Image.new("RGB", (224, 224), color=(55, 145, 70))
    for cls in V2_CANONICAL_CLASSES:
        probs = {cls: 0.94, "Tomato Healthy": 0.04, "Potato Healthy": 0.02}
        pdf_bytes = generate_diagnosis_pdf(
            predicted_label=cls,
            confidence=0.94,
            probabilities=probs,
            uncertainty_level="confident",
            source_name=f"{cls} sample",
            leaf_image=dummy_leaf,
        )
        assert pdf_bytes.startswith(b"%PDF-")
        assert b"ReportLab" in pdf_bytes
        assert len(pdf_bytes) > 5000

    rej_pdf = generate_diagnosis_pdf(
        predicted_label=None,
        confidence=0.0,
        probabilities={},
        uncertainty_level="rejected",
        warning_message="Blurry & non-leaf input.",
        source_name="non_leaf_<01>&test.jpg",
        leaf_image=None,
        is_rejected=True,
    )
    assert rej_pdf.startswith(b"%PDF-")
    assert len(rej_pdf) > 2500


def test_app_contains_required_download_button_label():
    app_src = Path(r"D:\AgriShield_V2\app.py").read_text(encoding="utf-8")
    assert 'label="Download Crop Diagnosis Report (PDF)"' in app_src
