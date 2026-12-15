"""Offline A4 PDF crop diagnosis and agronomic recommendation report generator for AgriShield V2."""

from __future__ import annotations

from datetime import datetime
import io
import re
from typing import Any
import uuid
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.graphics.shapes import Drawing, Path as RLPath, Polygon, Rect
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config import REJECTED_IMAGE_WARNING
from disease_info import AGRICULTURAL_REFERENCES, build_recommendation_bundle
from recommendation_engine import build_inconclusive_recommendation_bundle

GREEN_DARK = colors.HexColor("#1B4332")
GREEN_PRIMARY = colors.HexColor("#2D6A4F")
GREEN_ACCENT = colors.HexColor("#40916C")
GREEN_LIGHT = colors.HexColor("#ECFDF3")
GREEN_MINT = colors.HexColor("#D8F3DC")
GREEN_BORDER = colors.HexColor("#95D5B2")

ORANGE_BG = colors.HexColor("#FFF7ED")
ORANGE_BORDER = colors.HexColor("#EA580C")
ORANGE_TEXT = colors.HexColor("#9A3412")

RED_BG = colors.HexColor("#FEF2F2")
RED_BORDER = colors.HexColor("#DC2626")
RED_TEXT = colors.HexColor("#991B1B")

TEXT_DARK = colors.HexColor("#14281D")
TEXT_MUTED = colors.HexColor("#4A6355")
BORDER_SOFT = colors.HexColor("#CBE7D3")


def generate_report_id(now: datetime | None = None) -> str:
    """Create a unique report identifier for traceability."""
    dt = now or datetime.now().astimezone()
    short_uid = uuid.uuid4().hex[:6].upper()
    return f"AGRI-{dt.strftime('%Y%m%d-%H%M%S')}-{short_uid}"


def build_report_filename(
    predicted_label: str | None,
    report_dt: datetime | None = None,
    is_rejected: bool = False,
) -> str:
    """Build standardized PDF filename like AgriShield_Potato_Early_Blight_20261214.pdf."""
    dt = report_dt or datetime.now().astimezone()
    if is_rejected or not predicted_label:
        return f"AgriShield_Inconclusive_Screening_{dt.strftime('%Y%m%d')}.pdf"
    slug = re.sub(r"[^A-Za-z0-9]+", "_", predicted_label.strip()).strip("_") or "Diagnosis"
    return f"AgriShield_{slug}_{dt.strftime('%Y%m%d')}.pdf"


def _safe_html(text: Any) -> str:
    """Escape XML special characters for safe ReportLab Paragraph rendering."""
    return escape(str(text or ""))


def _create_agrishield_logo(size: float = 36.0) -> Drawing:
    """Render a crisp vector shield-and-leaf emblem for the report header."""
    d = Drawing(size, size)
    d.add(Rect(0, 0, size, size, rx=7, ry=7, fillColor=GREEN_DARK, strokeColor=GREEN_MINT, strokeWidth=1.0))
    shield = Polygon(
        [
            size * 0.50, size * 0.86,
            size * 0.82, size * 0.72,
            size * 0.76, size * 0.34,
            size * 0.50, size * 0.14,
            size * 0.24, size * 0.34,
            size * 0.18, size * 0.72,
        ],
        fillColor=GREEN_PRIMARY,
        strokeColor=colors.white,
        strokeWidth=1.2,
    )
    d.add(shield)
    leaf = RLPath(fillColor=GREEN_MINT, strokeColor=colors.white, strokeWidth=0.6)
    leaf.moveTo(size * 0.50, size * 0.26)
    leaf.curveTo(size * 0.70, size * 0.38, size * 0.68, size * 0.62, size * 0.50, size * 0.72)
    leaf.curveTo(size * 0.32, size * 0.62, size * 0.30, size * 0.38, size * 0.50, size * 0.26)
    leaf.closePath()
    d.add(leaf)
    vein = RLPath(strokeColor=GREEN_DARK, strokeWidth=1.1)
    vein.moveTo(size * 0.50, size * 0.28)
    vein.lineTo(size * 0.50, size * 0.66)
    d.add(vein)
    return d


class _NumberedCanvas(canvas.Canvas):
    """Canvas subclass that stamps running header/footer and 'Page X of Y'."""

    def __init__(self, *args: Any, report_id: str = "", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []
        self._report_id = report_id

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_header_footer(total_pages)
            super().showPage()
        super().save()

    def _draw_header_footer(self, total_pages: int) -> None:
        page_w, page_h = A4
        margin_x = 15 * mm

        self.saveState()
        if self._pageNumber > 1:
            self.setFont("Helvetica-Bold", 8.5)
            self.setFillColor(GREEN_PRIMARY)
            self.drawString(margin_x, page_h - 11 * mm, "AgriShield v2.0: Multi-Crop Disease AI Detection System")
            self.setFont("Helvetica", 8.5)
            self.setFillColor(TEXT_MUTED)
            self.drawRightString(page_w - margin_x, page_h - 11 * mm, f"Report ID: {self._report_id}")
            self.setStrokeColor(BORDER_SOFT)
            self.setLineWidth(0.6)
            self.line(margin_x, page_h - 13 * mm, page_w - margin_x, page_h - 13 * mm)

        self.setStrokeColor(BORDER_SOFT)
        self.setLineWidth(0.6)
        self.line(margin_x, 14 * mm, page_w - margin_x, 14 * mm)
        self.setFont("Helvetica", 8)
        self.setFillColor(TEXT_MUTED)
        self.drawString(
            margin_x,
            9.5 * mm,
            "AgriShield Offline Advisory Report • Preliminary AI Screening Aid (Not a substitute for agronomist advice)",
        )
        self.setFont("Helvetica-Bold", 8)
        self.setFillColor(GREEN_DARK)
        self.drawRightString(page_w - margin_x, 9.5 * mm, f"Page {self._pageNumber} of {total_pages}")
        self.restoreState()


def _build_styles() -> dict[str, ParagraphStyle]:
    """Create readable typography styles for the A4 report."""
    base = getSampleStyleSheet()
    return {
        "banner_title": ParagraphStyle(
            "BannerTitle", parent=base["Heading1"], fontName="Helvetica-Bold",
            fontSize=15.0, leading=18.5, textColor=colors.white, spaceAfter=2,
        ),
        "banner_sub": ParagraphStyle(
            "BannerSub", parent=base["Normal"], fontName="Helvetica",
            fontSize=9.0, leading=11.8, textColor=GREEN_MINT,
        ),
        "section": ParagraphStyle(
            "SectionHeading", parent=base["Heading2"], fontName="Helvetica-Bold",
            fontSize=11, leading=14, textColor=GREEN_DARK,
        ),
        "section_alert": ParagraphStyle(
            "SectionAlert", parent=base["Heading2"], fontName="Helvetica-Bold",
            fontSize=11, leading=14, textColor=RED_TEXT,
        ),
        "body": ParagraphStyle(
            "BodyText", parent=base["Normal"], fontName="Helvetica",
            fontSize=9.2, leading=13.0, textColor=TEXT_DARK, spaceAfter=3,
        ),
        "body_small": ParagraphStyle(
            "BodySmall", parent=base["Normal"], fontName="Helvetica",
            fontSize=8.4, leading=11.4, textColor=TEXT_MUTED,
        ),
        "bullet": ParagraphStyle(
            "BulletItem", parent=base["Normal"], fontName="Helvetica",
            fontSize=9.1, leading=12.6, leftIndent=10, firstLineIndent=-7,
            textColor=TEXT_DARK, spaceAfter=2.0,
        ),
        "status_healthy": ParagraphStyle(
            "StatusHealthy", parent=base["Heading2"], fontName="Helvetica-Bold",
            fontSize=12.0, leading=15, textColor=GREEN_DARK,
        ),
        "status_disease": ParagraphStyle(
            "StatusDisease", parent=base["Heading2"], fontName="Helvetica-Bold",
            fontSize=12.0, leading=15, textColor=RED_TEXT,
        ),
        "status_inconclusive": ParagraphStyle(
            "StatusInconclusive", parent=base["Heading2"], fontName="Helvetica-Bold",
            fontSize=12.0, leading=15, textColor=ORANGE_TEXT,
        ),
        "right_meta": ParagraphStyle(
            "RightMeta", parent=base["Normal"], fontName="Helvetica",
            fontSize=8.3, leading=11.2, alignment=TA_RIGHT, textColor=colors.white,
        ),
        "table_hdr": ParagraphStyle(
            "TableHdr", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=9.0, leading=11.5, textColor=colors.white, alignment=TA_LEFT,
        ),
    }


def _section_bar(title: str, styles: dict[str, ParagraphStyle], width: float, alert: bool = False) -> Table:
    style = styles["section_alert"] if alert else styles["section"]
    bg = RED_BG if alert else GREEN_MINT
    border = RED_BORDER if alert else GREEN_PRIMARY
    tbl = Table([[Paragraph(_safe_html(title), style)]], colWidths=[width])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg),
                ("LINEBEFORE", (0, 0), (0, -1), 3.5, border),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return tbl


def _callout_box(
    title: str,
    body_html: str,
    styles: dict[str, ParagraphStyle],
    width: float,
    bg_color: colors.Color,
    border_color: colors.Color,
    text_color: colors.Color,
) -> Table:
    p_style = ParagraphStyle("CalloutInner", parent=styles["body"], textColor=text_color, spaceAfter=0)
    content = Paragraph(f"<b>{_safe_html(title)}</b><br/>{body_html}", p_style)
    tbl = Table([[content]], colWidths=[width])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg_color),
                ("BOX", (0, 0), (-1, -1), 0.75, border_color),
                ("LINEBEFORE", (0, 0), (0, -1), 4.0, border_color),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    return tbl


def _build_leaf_image_box(leaf_image: PILImage.Image, styles: dict[str, ParagraphStyle]) -> Table:
    img_buf = io.BytesIO()
    preview_copy = leaf_image.convert("RGB").copy()
    preview_copy.thumbnail((420, 420))
    preview_copy.save(img_buf, format="JPEG", quality=90)
    img_buf.seek(0)

    img_w = 42 * mm
    aspect = preview_copy.height / max(preview_copy.width, 1)
    img_h = min(46 * mm, img_w * aspect)
    rl_img = RLImage(img_buf, width=img_w, height=img_h)
    img_caption = Paragraph("<b>Analyzed Leaf Image</b>", styles["body_small"])
    img_box = Table([[rl_img], [img_caption]], colWidths=[46 * mm])
    img_box.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOX", (0, 0), (-1, -1), 0.75, BORDER_SOFT),
                ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return img_box


def generate_diagnosis_pdf(
    predicted_label: str | None,
    confidence: float,
    probabilities: dict[str, float],
    uncertainty_level: str = "confident",
    warning_message: str | None = None,
    source_name: str = "Uploaded Leaf Image",
    leaf_image: PILImage.Image | None = None,
    report_id: str | None = None,
    diagnosed_at: datetime | None = None,
    model_version: str = "2.0",
    architecture: str = "MobileNetV2",
    is_rejected: bool = False,
    selected_crop: str = "Auto-Detect (All Crops)",
) -> bytes:
    """Generate a print-ready A4 PDF diagnosis and recommendation report completely offline."""
    now = diagnosed_at or datetime.now().astimezone()
    rid = report_id or generate_report_id(now)
    diagnosed_str = now.strftime("%Y-%m-%d %H:%M:%S %Z").strip()

    buf = io.BytesIO()
    margin = 15 * mm
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=16 * mm,
        bottomMargin=18 * mm,
        title=f"AgriShield Diagnosis Report - {predicted_label or 'Inconclusive'}",
        author="AgriShield v2.0: Multi-Crop and Multi-Disease AI Detection System",
    )
    content_width = doc.width
    styles = _build_styles()
    story: list[Any] = []

    # 1. Header Banner
    logo = _create_agrishield_logo(36)
    title_block = [
        Paragraph("AgriShield v2.0: Multi-Crop Disease AI System", styles["banner_title"]),
        Paragraph(
            "Crop Leaf Diagnosis, Treatment, Prevention &amp; Monitoring Advisory Report",
            styles["banner_sub"],
        ),
    ]
    meta_block = Paragraph(
        f"<b>Report ID:</b> {_safe_html(rid)}<br/>"
        f"<b>Diagnosed:</b> {_safe_html(diagnosed_str)}<br/>"
        f"<b>Model:</b> v{_safe_html(model_version)} ({_safe_html(architecture)})",
        styles["right_meta"],
    )
    header_table = Table([[logo, title_block, meta_block]], colWidths=[44, content_width - 44 - 165, 165])
    header_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), GREEN_DARK),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                ("LEFTPADDING", (0, 0), (0, -1), 10),
                ("LEFTPADDING", (1, 0), (1, -1), 6),
                ("RIGHTPADDING", (-1, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(header_table)
    story.append(Spacer(1, 7))

    # Handle Rejected / Inconclusive Report cleanly (no definitive diagnosis or treatments)
    if is_rejected or not predicted_label or uncertainty_level == "rejected":
        inc = build_inconclusive_recommendation_bundle(
            rejection_reason=warning_message or REJECTED_IMAGE_WARNING,
            selected_crop=selected_crop,
        )
        summary_rows = [
            [Paragraph("INCONCLUSIVE SCREENING: NO DEFINITIVE DIAGNOSIS", styles["status_inconclusive"]), ""],
            [Paragraph("<b>Screening Outcome</b>", styles["body"]), Paragraph("Rejected / Inconclusive Input", styles["body"])],
            [Paragraph("<b>Selected Crop Filter</b>", styles["body"]), Paragraph(_safe_html(selected_crop), styles["body"])],
            [Paragraph("<b>Model Version</b>", styles["body"]), Paragraph(f"AgriShield v{_safe_html(model_version)} ({_safe_html(architecture)})", styles["body"])],
            [Paragraph("<b>Input Sample</b>", styles["body"]), Paragraph(_safe_html(source_name), styles["body"])],
        ]
        if leaf_image is not None:
            left_col_w = content_width - (48 * mm)
            summary_tbl = Table(summary_rows, colWidths=[44 * mm, left_col_w - 44 * mm])
            summary_tbl.setStyle(
                TableStyle(
                    [
                        ("SPAN", (0, 0), (1, 0)),
                        ("BACKGROUND", (0, 0), (1, 0), ORANGE_BG),
                        ("LINEBELOW", (0, 0), (1, 0), 1.2, ORANGE_BORDER),
                        ("LINEBELOW", (0, 1), (1, -2), 0.4, BORDER_SOFT),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                        ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            hero_pair = Table([[summary_tbl, _build_leaf_image_box(leaf_image, styles)]], colWidths=[left_col_w, 48 * mm])
            hero_pair.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("BOX", (0, 0), (0, 0), 0.85, ORANGE_BORDER), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0), ("LEFTPADDING", (1, 0), (1, 0), 6)]))
            story.append(hero_pair)
        else:
            summary_tbl = Table(summary_rows, colWidths=[48 * mm, content_width - 48 * mm])
            summary_tbl.setStyle(TableStyle([("SPAN", (0, 0), (1, 0)), ("BACKGROUND", (0, 0), (1, 0), ORANGE_BG), ("BOX", (0, 0), (-1, -1), 0.85, ORANGE_BORDER), ("LINEBELOW", (0, 0), (-1, -2), 0.4, BORDER_SOFT), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4), ("LEFTPADDING", (0, 0), (-1, -1), 6)]))
            story.append(summary_tbl)

        story.append(Spacer(1, 7))
        story.append(
            _callout_box(
                "Inconclusive Result Notice (No Disease Diagnosis Issued)",
                _safe_html(inc["warning_message"]),
                styles,
                content_width,
                ORANGE_BG,
                ORANGE_BORDER,
                ORANGE_TEXT,
            )
        )
        story.append(Spacer(1, 7))
        story.append(_section_bar("Recommended Safe Next Steps", styles, content_width))
        story.append(Spacer(1, 4))
        for step in inc["safe_next_steps"]:
            story.append(Paragraph(f"&bull; {_safe_html(step)}", styles["bullet"]))
        story.append(Spacer(1, 7))
        story.append(
            _callout_box(
                "AI Diagnosis Limitations",
                "AgriShield withholds disease labels and treatment recommendations whenever image quality, "
                "foliage presence, or out-of-distribution uncertainty checks indicate an unreliable input. "
                "Please retake a sharp close-up photograph of a supported crop leaf or consult an agricultural expert.",
                styles,
                content_width,
                RED_BG,
                RED_BORDER,
                RED_TEXT,
            )
        )
        doc.build(story, canvasmaker=lambda *args, **kwargs: _NumberedCanvas(*args, report_id=rid, **kwargs))
        return buf.getvalue()

    # Standard Validated Diagnosis Report
    bundle = build_recommendation_bundle(
        predicted_label=predicted_label,
        confidence=confidence,
        uncertainty_level=uncertainty_level,
        warning_message=warning_message,
    )
    info = bundle["info"]
    is_healthy = bool(info.get("is_healthy", False))

    status_style = styles["status_healthy"] if is_healthy else styles["status_disease"]
    status_bg = GREEN_LIGHT if is_healthy else RED_BG
    status_border = GREEN_PRIMARY if is_healthy else RED_BORDER
    status_tag = "HEALTHY FOLIAGE" if is_healthy else "DISEASE ALERT"

    summary_rows = [
        [Paragraph(f"{status_tag}: {_safe_html(info.get('disease_name', predicted_label))}", status_style), ""],
        [Paragraph("<b>Crop Name</b>", styles["body"]), Paragraph(_safe_html(info.get("crop", "N/A")), styles["body"])],
        [Paragraph("<b>Detected Status</b>", styles["body"]), Paragraph(_safe_html(predicted_label), styles["body"])],
        [Paragraph("<b>Scientific / Category</b>", styles["body"]), Paragraph(f"<i>{_safe_html(info.get('scientific_name', 'N/A'))}</i> ({_safe_html(info.get('disease_category', 'N/A'))})", styles["body"])],
        [Paragraph("<b>AI Prediction Confidence</b>", styles["body"]), Paragraph(f"<b>{confidence * 100:.2f}%</b> (classification certainty, not severity)", styles["body"])],
        [Paragraph("<b>Model Version</b>", styles["body"]), Paragraph(f"AgriShield v{_safe_html(model_version)} ({_safe_html(architecture)})", styles["body"])],
        [Paragraph("<b>Input Sample</b>", styles["body"]), Paragraph(_safe_html(source_name), styles["body"])],
    ]

    if leaf_image is not None:
        left_col_w = content_width - (48 * mm)
        summary_tbl = Table(summary_rows, colWidths=[44 * mm, left_col_w - 44 * mm])
        summary_tbl.setStyle(
            TableStyle(
                [
                    ("SPAN", (0, 0), (1, 0)),
                    ("BACKGROUND", (0, 0), (1, 0), status_bg),
                    ("LINEBELOW", (0, 0), (1, 0), 1.2, status_border),
                    ("LINEBELOW", (0, 1), (1, -2), 0.4, BORDER_SOFT),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        hero_pair = Table([[summary_tbl, _build_leaf_image_box(leaf_image, styles)]], colWidths=[left_col_w, 48 * mm])
        hero_pair.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("BOX", (0, 0), (0, 0), 0.85, status_border),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                    ("TOPPADDING", (0, 0), (-1, -1), 0),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                    ("LEFTPADDING", (1, 0), (1, 0), 6),
                ]
            )
        )
        story.append(hero_pair)
    else:
        summary_tbl = Table(summary_rows, colWidths=[48 * mm, content_width - 48 * mm])
        summary_tbl.setStyle(
            TableStyle(
                [
                    ("SPAN", (0, 0), (1, 0)),
                    ("BACKGROUND", (0, 0), (1, 0), status_bg),
                    ("BOX", (0, 0), (-1, -1), 0.85, status_border),
                    ("LINEBELOW", (0, 0), (-1, -2), 0.4, BORDER_SOFT),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(summary_tbl)

    story.append(Spacer(1, 6))

    if warning_message:
        story.append(
            _callout_box(
                "Uncertainty & Scope Warning",
                _safe_html(warning_message),
                styles,
                content_width,
                ORANGE_BG,
                ORANGE_BORDER,
                ORANGE_TEXT,
            )
        )
        story.append(Spacer(1, 5))

    story.append(Paragraph(f"<i>{_safe_html(bundle['confidence_note'])}</i>", styles["body_small"]))
    story.append(Spacer(1, 6))

    # 3. Top Class Probability Breakdown Table (show top 8 classes for clean multi-crop readability)
    top_probs = list(probabilities.items())[:8]
    prob_rows = [[Paragraph("Top Predicted Model Classes", styles["table_hdr"]), Paragraph("Probability", styles["table_hdr"])]]
    for cls_name, prob in top_probs:
        prefix = "<b>" if cls_name == predicted_label else ""
        suffix = "</b>" if cls_name == predicted_label else ""
        prob_rows.append(
            [
                Paragraph(f"{prefix}{_safe_html(cls_name)}{suffix}", styles["body"]),
                Paragraph(f"{prefix}{prob * 100:.2f}%{suffix}", styles["body"]),
            ]
        )
    prob_tbl = Table(prob_rows, colWidths=[content_width * 0.70, content_width * 0.30])
    prob_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), GREEN_PRIMARY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, GREEN_LIGHT]),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER_SOFT),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER_SOFT),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(KeepTogether([_section_bar("Top Class Probability Distribution", styles, content_width), Spacer(1, 4), prob_tbl]))
    story.append(Spacer(1, 7))

    # 4. Disease Overview
    overview_title = "1. Foliage Health Overview & Indicators" if is_healthy else "1. Disease Description, Causes & Symptoms"
    overview_flow: list[Any] = [
        _section_bar(overview_title, styles, content_width, alert=not is_healthy),
        Spacer(1, 4),
        Paragraph(f"<b>Description:</b> {_safe_html(info.get('summary', ''))}", styles["body"]),
        Paragraph(f"<b>Pathogen / Cause:</b> {_safe_html(info.get('pathogen', 'N/A'))} — {_safe_html(info.get('cause', ''))}", styles["body"]),
        Paragraph(f"<b>Favorable Conditions:</b> {_safe_html(info.get('favorable_conditions', 'N/A'))}", styles["body"]),
        Paragraph("<b>Common Symptoms / Visual Indicators:</b>", styles["body"]),
    ]
    for sym in info.get("symptoms", []):
        overview_flow.append(Paragraph(f"&bull; {_safe_html(sym)}", styles["bullet"]))
    overview_flow.append(
        Paragraph(f"<b>Possible Agricultural Impact:</b> {_safe_html(info.get('production_impact', ''))}", styles["body"])
    )
    story.append(KeepTogether(overview_flow[:4]))
    for item in overview_flow[4:]:
        story.append(item)
    story.append(Spacer(1, 6))

    # 5. Immediate Action Steps
    action_flow: list[Any] = [_section_bar("2. Immediate Action Plan", styles, content_width, alert=not is_healthy), Spacer(1, 4)]
    for step in info.get("immediate_action_plan", []):
        action_flow.append(
            Paragraph(f"<b>{_safe_html(step.get('step', ''))}:</b> {_safe_html(step.get('detail', ''))}", styles["body"])
        )
    story.append(KeepTogether(action_flow))
    story.append(Spacer(1, 6))

    # 6. Treatment or Healthy Care
    tr = info.get("treatment_and_recovery", {})
    if is_healthy and info.get("healthy_guidance"):
        hg = info["healthy_guidance"]
        treat_hdr = _section_bar("3. Healthy Plant Maintenance & Preventive Care", styles, content_width)
        story.append(KeepTogether([treat_hdr, Spacer(1, 4), Paragraph(f"<b>Status:</b> {_safe_html(hg.get('status_summary', ''))}", styles["body"])]))
        story.append(Paragraph("<b>Crop Maintenance Tips:</b>", styles["body"]))
        for tip in hg.get("crop_maintenance_tips", []):
            story.append(Paragraph(f"&bull; {_safe_html(tip)}", styles["bullet"]))
        story.append(Paragraph("<b>Preventive Care Measures:</b>", styles["body"]))
        for item in hg.get("disease_prevention_measures", []):
            story.append(Paragraph(f"&bull; {_safe_html(item)}", styles["bullet"]))
        story.append(Paragraph("<b>Water &amp; Nutrient Management:</b>", styles["body"]))
        for item in hg.get("water_and_nutrient_guidance", []):
            story.append(Paragraph(f"&bull; {_safe_html(item)}", styles["bullet"]))
    else:
        treat_hdr = _section_bar("3. Treatment Recommendations & Crop Recovery", styles, content_width)
        story.append(KeepTogether([treat_hdr, Spacer(1, 4), Paragraph("<b>Recommended IPM Treatment Options:</b>", styles["body"])]))
        for opt in tr.get("recommended_options", []):
            story.append(Paragraph(f"&bull; {_safe_html(opt)}", styles["bullet"]))
        story.append(Paragraph("<b>Organic &amp; Biological Control Options:</b>", styles["body"]))
        for bio in tr.get("organic_biological_options", []):
            story.append(Paragraph(f"&bull; {_safe_html(bio)}", styles["bullet"]))
        story.append(Paragraph(f"<b>Chemical / Label Guidance:</b> {_safe_html(tr.get('fungicide_guidance', ''))}", styles["body"]))
        story.append(Paragraph(f"<b>Irrigation Management:</b> {_safe_html(tr.get('irrigation_management', ''))}", styles["body"]))
        story.append(Paragraph(f"<b>Soil &amp; Nutrient Management:</b> {_safe_html(tr.get('soil_and_nutrient_management', ''))}", styles["body"]))
        story.append(Paragraph(f"<b>Crop Recovery &amp; Monitoring:</b> {_safe_html(tr.get('crop_recovery_and_monitoring', ''))}", styles["body"]))

    story.append(Spacer(1, 4))
    story.append(
        _callout_box(
            "Agricultural Expert Consultation Guidance",
            _safe_html(tr.get("when_to_consult_expert", "Consult a local agricultural extension specialist when unsure.")),
            styles,
            content_width,
            RED_BG if not is_healthy else GREEN_LIGHT,
            RED_BORDER if not is_healthy else GREEN_PRIMARY,
            RED_TEXT if not is_healthy else GREEN_DARK,
        )
    )
    story.append(Spacer(1, 7))

    # 7. Prevention Measures Table
    pm = info.get("prevention_measures", {})
    pm_rows = [[Paragraph("Prevention Area", styles["table_hdr"]), Paragraph("Recommended Practice", styles["table_hdr"])]]
    for label, key in [
        ("Plant Spacing", "plant_spacing"),
        ("Crop Rotation", "crop_rotation"),
        ("Watering Practices", "watering_practices"),
        ("Regular Inspection", "regular_inspection"),
        ("Field Sanitation", "field_sanitation"),
        ("Balanced Fertilization", "balanced_fertilization"),
        ("Resistant Varieties", "resistant_varieties"),
    ]:
        val = pm.get(key, "")
        if val:
            pm_rows.append([Paragraph(f"<b>{_safe_html(label)}</b>", styles["body"]), Paragraph(_safe_html(val), styles["body"])])

    pm_tbl = Table(pm_rows, colWidths=[42 * mm, content_width - 42 * mm])
    pm_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), GREEN_PRIMARY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, GREEN_LIGHT]),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER_SOFT),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER_SOFT),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(KeepTogether([_section_bar("4. Crop-Specific Prevention Measures", styles, content_width), Spacer(1, 4), pm_tbl]))
    story.append(Spacer(1, 7))

    # 8. Monitoring Timeline
    rp = info.get("recovery_monitoring_plan", {})
    tl_rows = [[Paragraph("Monitoring Window", styles["table_hdr"]), Paragraph("Recommended Check & Action", styles["table_hdr"])]]
    for item in rp.get("timeline", []):
        tl_rows.append(
            [
                Paragraph(f"<b>{_safe_html(item.get('window', ''))}</b>", styles["body"]),
                Paragraph(_safe_html(item.get("action", "")), styles["body"]),
            ]
        )
    tl_tbl = Table(tl_rows, colWidths=[48 * mm, content_width - 48 * mm])
    tl_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), GREEN_PRIMARY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, GREEN_LIGHT]),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER_SOFT),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER_SOFT),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    schedule_hdr = _section_bar("5. Crop Recovery & Monitoring Schedule", styles, content_width)
    disclaimer_box = _callout_box(
        "Schedule Disclaimer",
        _safe_html(rp.get("schedule_disclaimer", "This is a monitoring schedule, not a guaranteed recovery period.")),
        styles,
        content_width,
        ORANGE_BG,
        ORANGE_BORDER,
        ORANGE_TEXT,
    )
    story.append(KeepTogether([schedule_hdr, Spacer(1, 4), disclaimer_box, Spacer(1, 4), tl_tbl]))
    story.append(Spacer(1, 7))

    # 9. Precautions, AI Diagnosis Limitations & References
    limitation_text = info.get("limitations", "")
    precautions_list = list(bundle["precautions"])
    if limitation_text:
        precautions_list.append(f"Diagnostic Scope Limitation: {limitation_text}")
    precautions_html = "<br/>".join(f"&bull; {_safe_html(p)}" for p in precautions_list)
    prec_hdr = _section_bar("6. Precautions, AI Limitations & References", styles, content_width, alert=True)
    prec_box = _callout_box(
        "Safety, Confidence Measurement & AI Diagnosis Limitations",
        precautions_html,
        styles,
        content_width,
        RED_BG,
        RED_BORDER,
        RED_TEXT,
    )
    story.append(KeepTogether([prec_hdr, Spacer(1, 4), prec_box]))
    story.append(Spacer(1, 5))
    story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER_SOFT))
    story.append(Spacer(1, 3))
    story.append(Paragraph("<b>Agricultural Knowledge References:</b>", styles["body"]))
    for ref in info.get("references", AGRICULTURAL_REFERENCES):
        story.append(Paragraph(f"&bull; {_safe_html(ref)}", styles["body_small"]))

    doc.build(story, canvasmaker=lambda *args, **kwargs: _NumberedCanvas(*args, report_id=rid, **kwargs))
    return buf.getvalue()
