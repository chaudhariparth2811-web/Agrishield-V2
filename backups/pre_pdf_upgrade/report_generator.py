"""Offline PDF diagnosis and agronomic recommendation report generator."""

from __future__ import annotations

from datetime import datetime, timezone
import io
from typing import Any

from fpdf import FPDF
from fpdf.enums import XPos, YPos
from PIL import Image

from disease_info import build_recommendation_bundle


def _pdf_safe(text: Any) -> str:
    """Sanitize text for FPDF core Latin-1 fonts without losing readability."""
    s = str(text or "")
    replacements = {
        "\u2013": "-",
        "\u2014": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "-",
        "\u00b0": " deg ",
        "\u00d7": "x",
        "\u2192": "->",
        "\u00e9": "e",
    }
    for src, dst in replacements.items():
        s = s.replace(src, dst)
    return s.encode("latin-1", errors="replace").decode("latin-1")


class _AgriShieldPDF(FPDF):
    """Custom styled PDF layout with AgriShield header and page footer."""

    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(45, 106, 79)
        self.cell(0, 6, "AgriShield: Early Blight Detection & Crop Care Report", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_draw_color(203, 231, 211)
        self.line(12, self.get_y(), 198, self.get_y())
        self.ln(3)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(90, 110, 98)
        self.cell(
            0,
            8,
            f"AgriShield Offline Advisory Report | Educational Screening Aid | Page {self.page_no()}",
            align="C",
        )


def _add_section_heading(pdf: FPDF, title: str, r: int = 27, g: int = 67, b: int = 50) -> None:
    """Render a clean colored section heading bar."""
    if pdf.get_y() > 258:
        pdf.add_page()
    pdf.ln(2)
    pdf.set_fill_color(235, 245, 238)
    pdf.set_text_color(r, g, b)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7.5, _pdf_safe(f"  {title}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=True)
    pdf.ln(1.5)
    pdf.set_text_color(20, 40, 29)


def _add_paragraph(pdf: FPDF, label: str | None, text: str) -> None:
    """Render a wrapped paragraph with optional bold prefix."""
    if label:
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.write(5, _pdf_safe(f"{label}: "))
    pdf.set_font("Helvetica", "", 9.5)
    pdf.multi_cell(0, 5, _pdf_safe(text))
    pdf.ln(1)


def _add_bullets(pdf: FPDF, items: list[str]) -> None:
    """Render clean bullet items."""
    pdf.set_font("Helvetica", "", 9.5)
    for item in items:
        pdf.set_x(14)
        pdf.multi_cell(0, 5, _pdf_safe(f"- {item}"))
    pdf.ln(1)


def generate_diagnosis_pdf(
    predicted_label: str,
    confidence: float,
    probabilities: dict[str, float],
    uncertainty_level: str = "confident",
    warning_message: str | None = None,
    source_name: str = "Uploaded Leaf Image",
    leaf_image: Image.Image | None = None,
) -> bytes:
    """Generate an offline downloadable PDF diagnosis and recommendation report."""
    bundle = build_recommendation_bundle(
        predicted_label=predicted_label,
        confidence=confidence,
        uncertainty_level=uncertainty_level,
        warning_message=warning_message,
    )
    info = bundle["info"]
    is_healthy = bool(info.get("is_healthy", False))

    pdf = _AgriShieldPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.set_margins(12, 12, 12)
    pdf.add_page()

    # Title Banner
    pdf.set_fill_color(27, 67, 50)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 11, "  AgriShield: Leaf Diagnosis & Crop Care Report", new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=True)
    pdf.set_font("Helvetica", "", 9)
    generated_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    pdf.cell(
        0,
        6.5,
        _pdf_safe(f"  Generated: {generated_ts} | Sample: {source_name} | Offline CNN Screening"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
        fill=True,
    )
    pdf.ln(4)

    # Summary + Thumbnail block
    start_y = pdf.get_y()
    thumb_width = 40
    text_width = 186 - (thumb_width + 6 if leaf_image is not None else 0)

    if leaf_image is not None:
        thumb = leaf_image.convert("RGB").copy()
        thumb.thumbnail((320, 320))
        img_buf = io.BytesIO()
        thumb.save(img_buf, format="JPEG", quality=88)
        img_buf.seek(0)
        pdf.image(img_buf, x=156, y=start_y, w=thumb_width)

    pdf.set_xy(12, start_y)
    if is_healthy:
        pdf.set_fill_color(236, 253, 243)
        pdf.set_text_color(27, 67, 50)
    else:
        pdf.set_fill_color(254, 242, 242)
        pdf.set_text_color(153, 27, 27)

    pdf.set_font("Helvetica", "B", 12)
    pdf.multi_cell(text_width, 6.5, _pdf_safe(f"Prediction: {predicted_label}"), fill=True)
    pdf.set_text_color(20, 40, 29)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.multi_cell(text_width, 5.2, _pdf_safe(f"Crop: {info.get('crop', 'N/A')}"))
    pdf.multi_cell(text_width, 5.2, _pdf_safe(f"Condition: {info.get('disease_name', predicted_label)}"))
    pdf.multi_cell(text_width, 5.2, _pdf_safe(f"Model Confidence: {confidence * 100:.2f}%"))
    pdf.multi_cell(text_width, 5.2, _pdf_safe(f"Pathogen / Status: {info.get('pathogen', 'N/A')}"))

    if leaf_image is not None:
        pdf.set_y(max(pdf.get_y(), start_y + thumb_width + 2))
    else:
        pdf.ln(2)

    if warning_message:
        pdf.set_fill_color(255, 247, 237)
        pdf.set_text_color(154, 52, 18)
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.multi_cell(0, 5.2, _pdf_safe(f"Uncertainty Notice: {warning_message}"), fill=True)
        pdf.set_text_color(20, 40, 29)
        pdf.ln(1.5)

    # Confidence vs Severity reminder
    pdf.set_font("Helvetica", "I", 8.8)
    pdf.set_text_color(74, 99, 85)
    pdf.multi_cell(0, 4.5, _pdf_safe(bundle["confidence_note"]))
    pdf.set_text_color(20, 40, 29)

    # Probability breakdown
    _add_section_heading(pdf, "Class Probability Distribution")
    for cls_name, prob in probabilities.items():
        pdf.set_font("Helvetica", "B" if cls_name == predicted_label else "", 9.2)
        pdf.cell(75, 5, _pdf_safe(cls_name))
        pdf.cell(30, 5, f"{prob * 100:.2f}%", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # Disease / Healthy Overview
    _add_section_heading(pdf, "1. Disease Overview" if not is_healthy else "1. Foliage Health Overview")
    _add_paragraph(pdf, "Summary", info.get("summary", ""))
    _add_paragraph(pdf, "Cause / Background", info.get("cause", ""))
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.cell(0, 5, "Common Symptoms / Indicators:", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    _add_bullets(pdf, info.get("symptoms", []))
    _add_paragraph(pdf, "Possible Crop Production Impact", info.get("production_impact", ""))

    # Immediate Action Plan
    _add_section_heading(pdf, "2. Immediate Action Plan")
    for step in info.get("immediate_action_plan", []):
        _add_paragraph(pdf, step.get("step"), step.get("detail", ""))

    # Treatment & Recovery OR Healthy Plant Guidance
    if is_healthy and info.get("healthy_guidance"):
        hg = info["healthy_guidance"]
        _add_section_heading(pdf, "3. Healthy Plant Care & Maintenance")
        _add_paragraph(pdf, "Status", hg.get("status_summary", ""))
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.cell(0, 5, "Crop Maintenance Tips:", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        _add_bullets(pdf, hg.get("crop_maintenance_tips", []))
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.cell(0, 5, "Water & Nutrient Management:", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        _add_bullets(pdf, hg.get("water_and_nutrient_guidance", []))
    else:
        tr = info.get("treatment_and_recovery", {})
        _add_section_heading(pdf, "3. Disease Treatment & Crop Recovery")
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.cell(0, 5, "Recommended Treatment Options:", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        _add_bullets(pdf, tr.get("recommended_options", []))
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.cell(0, 5, "Organic & Biological Control Options:", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        _add_bullets(pdf, tr.get("organic_biological_options", []))
        _add_paragraph(pdf, "General Fungicide Guidance", tr.get("fungicide_guidance", ""))
        _add_paragraph(pdf, "Irrigation Management", tr.get("irrigation_management", ""))
        _add_paragraph(pdf, "Soil & Nutrient Management", tr.get("soil_and_nutrient_management", ""))
        _add_paragraph(pdf, "Crop Recovery & Monitoring", tr.get("crop_recovery_and_monitoring", ""))
        _add_paragraph(pdf, "When to Consult an Agricultural Expert", tr.get("when_to_consult_expert", ""))

    # Prevention Measures
    pm = info.get("prevention_measures", {})
    _add_section_heading(pdf, "4. Crop-Specific Prevention Measures")
    prevention_labels = [
        ("Plant Spacing", pm.get("plant_spacing", "")),
        ("Crop Rotation", pm.get("crop_rotation", "")),
        ("Watering Practices", pm.get("watering_practices", "")),
        ("Regular Inspection", pm.get("regular_inspection", "")),
        ("Field Sanitation", pm.get("field_sanitation", "")),
        ("Balanced Fertilization", pm.get("balanced_fertilization", "")),
        ("Disease-Resistant Varieties", pm.get("resistant_varieties", "")),
    ]
    for label, text in prevention_labels:
        if text:
            _add_paragraph(pdf, label, text)

    # Recovery & Monitoring Plan
    rp = info.get("recovery_monitoring_plan", {})
    _add_section_heading(pdf, "5. Recovery & Monitoring Schedule")
    if rp.get("schedule_disclaimer"):
        pdf.set_font("Helvetica", "I", 9)
        pdf.set_text_color(154, 52, 18)
        pdf.multi_cell(0, 4.8, _pdf_safe(rp["schedule_disclaimer"]))
        pdf.set_text_color(20, 40, 29)
        pdf.ln(1)
    for item in rp.get("timeline", []):
        _add_paragraph(pdf, item.get("window"), item.get("action", ""))

    # Important Precautions & References
    _add_section_heading(pdf, "6. Important Precautions & References", r=153, g=27, b=27)
    _add_bullets(pdf, bundle["precautions"])
    refs = info.get("references", [])
    if refs:
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.cell(0, 5, "Agricultural Knowledge References:", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        _add_bullets(pdf, refs)

    raw_pdf = pdf.output()
    return bytes(raw_pdf)
