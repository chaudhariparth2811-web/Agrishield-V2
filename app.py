"""AgriShield v2.0: Multi-Crop and Multi-Disease AI Detection System — Streamlit Web Application."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st

from config import (
    ALLOWED_IMAGE_EXTENSIONS,
    DATASET_DIR,
    DATASET_REGISTRY_PATH,
    MODEL_REGISTRY_PATH,
    QUALITY_REPORT_PATH,
    REJECTED_IMAGE_WARNING,
    SAMPLES_DIR,
    V1_CLASS_LABELS_PATH,
    V1_METRICS_PATH,
    V1_MODEL_PATH,
    V2_CLASS_LABELS_PATH,
    V2_METRICS_PATH,
    V2_MODEL_PATH,
)
from dataset_registry import load_dataset_registry
from dataset_utils import get_split_counts
from disease_info import (
    AGRICULTURAL_REFERENCES,
    CONFIDENCE_VS_SEVERITY_NOTE,
    get_crop_library_summary,
)
from image_validation import sanitize_filename, validate_uploaded_file_metadata
from model_registry import build_model_registry, get_version_paths
from predict import PredictionResult, load_model_bundle, open_rgb_image, predict_image
from recommendation_engine import generate_full_recommendation
from report_generator import (
    build_report_filename,
    generate_diagnosis_pdf,
    generate_report_id,
)

st.set_page_config(
    page_title="AgriShield v2.0 | Multi-Crop Disease AI Detection",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
    :root {
        --agri-dark: #1B4332;
        --agri-primary: #2D6A4F;
        --agri-accent: #40916C;
        --agri-mint: #D8F3DC;
        --agri-soft: #F3FAF5;
        --agri-border: #CBE7D3;
        --agri-text: #14281D;
        --agri-muted: #4A6355;
    }

    .stApp {
        background-color: #F8FBF9;
        color: var(--agri-text);
    }

    .block-container {
        padding-top: 1.35rem;
        padding-bottom: 3rem;
        max-width: 1220px;
    }

    .hero-banner {
        background: linear-gradient(135deg, #1B4332 0%, #2D6A4F 65%, #40916C 100%);
        color: #FFFFFF;
        padding: 1.85rem 2.1rem;
        border-radius: 18px;
        box-shadow: 0 10px 28px rgba(27, 67, 50, 0.14);
        margin-bottom: 1.3rem;
    }

    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.30);
        color: #FFFFFF;
        font-size: 0.80rem;
        font-weight: 600;
        padding: 0.25rem 0.78rem;
        border-radius: 999px;
        letter-spacing: 0.03em;
        margin-bottom: 0.65rem;
    }

    .hero-title {
        font-size: 2.05rem;
        font-weight: 800;
        line-height: 1.2;
        margin: 0 0 0.45rem 0;
        color: #FFFFFF;
    }

    .hero-subtitle {
        font-size: 1.0rem;
        line-height: 1.55;
        color: #E9F7EE;
        margin: 0 0 0.95rem 0;
        max-width: 880px;
    }

    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }

    .class-pill {
        background: rgba(255, 255, 255, 0.14);
        color: #FFFFFF;
        border: 1px solid rgba(255, 255, 255, 0.24);
        padding: 0.24rem 0.68rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 500;
    }

    .agri-card {
        background: #FFFFFF;
        border: 1px solid var(--agri-border);
        border-radius: 14px;
        padding: 1.25rem 1.35rem;
        box-shadow: 0 4px 14px rgba(27, 67, 50, 0.05);
        margin-bottom: 1rem;
    }

    .agri-card h3, .agri-card h4 {
        color: var(--agri-dark);
        margin-top: 0;
    }

    .status-pill-ready {
        display: inline-block;
        background: #D8F3DC;
        color: #1B4332;
        border: 1px solid #95D5B2;
        padding: 0.28rem 0.78rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.83rem;
    }

    .status-pill-missing {
        display: inline-block;
        background: #FEF3C7;
        color: #92400E;
        border: 1px solid #FCD34D;
        padding: 0.28rem 0.78rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.83rem;
    }

    .result-banner-healthy {
        background: #ECFDF3;
        border: 1px solid #86EFAC;
        border-left: 6px solid #2D6A4F;
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 0.9rem;
    }

    .result-banner-disease {
        background: #FEF2F2;
        border: 1px solid #FCA5A5;
        border-left: 6px solid #DC2626;
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 0.9rem;
    }

    .result-banner-rejected {
        background: #FFF7ED;
        border: 1px solid #FDBA74;
        border-left: 6px solid #EA580C;
        border-radius: 12px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 0.9rem;
    }

    .card-green {
        background: #ECFDF3;
        border: 1px solid #A7F3D0;
        border-left: 5px solid #2D6A4F;
        border-radius: 14px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 1rem;
    }

    .card-orange {
        background: #FFF7ED;
        border: 1px solid #FDBA74;
        border-left: 5px solid #EA580C;
        border-radius: 14px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 1rem;
    }

    .card-red {
        background: #FEF2F2;
        border: 1px solid #FECACA;
        border-left: 5px solid #DC2626;
        border-radius: 14px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 1rem;
    }

    .timeline-card {
        background: #FFFFFF;
        border: 1px solid var(--agri-border);
        border-top: 4px solid #2D6A4F;
        border-radius: 12px;
        padding: 1rem 1.05rem;
        height: 100%;
        box-shadow: 0 3px 10px rgba(27, 67, 50, 0.05);
    }

    .timeline-card-alert {
        background: #FFFFFF;
        border: 1px solid #FECACA;
        border-top: 4px solid #DC2626;
        border-radius: 12px;
        padding: 1rem 1.05rem;
        height: 100%;
        box-shadow: 0 3px 10px rgba(220, 38, 38, 0.05);
    }

    .metric-box {
        background: #FFFFFF;
        border: 1px solid var(--agri-border);
        border-radius: 12px;
        padding: 0.95rem 1.05rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(27, 67, 50, 0.04);
    }

    .metric-label {
        font-size: 0.80rem;
        color: var(--agri-muted);
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }

    .metric-value {
        font-size: 1.55rem;
        font-weight: 800;
        color: var(--agri-dark);
        margin-top: 0.2rem;
    }

    .step-card {
        background: #FFFFFF;
        border: 1px solid var(--agri-border);
        border-top: 4px solid var(--agri-primary);
        border-radius: 12px;
        padding: 1.15rem;
        height: 100%;
    }

    .footer-note {
        text-align: center;
        color: var(--agri-muted);
        font-size: 0.85rem;
        margin-top: 2.2rem;
        padding-top: 1rem;
        border-top: 1px solid var(--agri-border);
    }

    div.stDownloadButton > button {
        background: linear-gradient(135deg, #1B4332 0%, #2D6A4F 100%) !important;
        color: #FFFFFF !important;
        border: 1px solid #1B4332 !important;
        border-radius: 10px !important;
        padding: 0.72rem 1.4rem !important;
        font-weight: 700 !important;
        font-size: 1.02rem !important;
        box-shadow: 0 6px 16px rgba(27, 67, 50, 0.18) !important;
    }

    div.stDownloadButton > button:hover {
        background: linear-gradient(135deg, #153527 0%, #245741 100%) !important;
        color: #FFFFFF !important;
    }

    @media (max-width: 768px) {
        .hero-banner {
            padding: 1.35rem 1.15rem;
        }
        .hero-title {
            font-size: 1.48rem;
        }
        .metric-value {
            font-size: 1.3rem;
        }
    }
</style>
"""


def _file_mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else -1.0


@st.cache_resource(show_spinner=False)
def get_cached_model_bundle(
    version: str,
    model_mtime: float,
    labels_mtime: float,
) -> tuple[Any, list[str] | None, str | None]:
    """Cache loaded model and class labels per version, invalidating if files update."""
    _ = (model_mtime, labels_mtime)
    paths = get_version_paths(version)
    return load_model_bundle(paths["model"], paths["labels"])


def load_legitimate_samples() -> list[dict[str, Any]]:
    """Return legitimate held-out test sample images present in assets/samples/."""
    if not SAMPLES_DIR.exists():
        return []

    manifest_map: dict[str, dict[str, str]] = {}
    manifest_path = SAMPLES_DIR / "manifest.json"
    if manifest_path.exists():
        try:
            entries = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(entries, list):
                manifest_map = {
                    str(item.get("filename")): item
                    for item in entries
                    if isinstance(item, dict) and item.get("filename")
                }
        except (json.JSONDecodeError, OSError):
            manifest_map = {}

    samples: list[dict[str, Any]] = []
    for file_path in sorted(SAMPLES_DIR.iterdir()):
        if not file_path.is_file() or file_path.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
            continue
        meta = manifest_map.get(file_path.name, {})
        true_label = meta.get("true_label", "Sample Leaf")
        crop = meta.get("crop") or (true_label.split(" ", 1)[0] if " " in true_label else "General")
        samples.append(
            {
                "path": file_path,
                "filename": file_path.name,
                "crop": crop,
                "display_name": f"[{crop}] {true_label} — {file_path.name}",
                "true_label": meta.get("true_label"),
                "source": meta.get("source", "Held-out independent test sample"),
            }
        )
    return samples


def load_real_metrics(version: str = "v2") -> dict[str, Any] | None:
    """Load saved evaluation metrics JSON for v1 or v2 if present and valid."""
    metrics_path = V1_METRICS_PATH if version == "v1" else V2_METRICS_PATH
    if not metrics_path.exists():
        return None
    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (json.JSONDecodeError, OSError):
        return None


def render_setup_instructions() -> None:
    """Display setup instructions when neither V2 nor V1 trained models are found."""
    st.warning(
        "No trained AgriShield model was found. AgriShield never fabricates or simulates "
        "predictions—please prepare the dataset and train the model locally or via Colab."
    )
    with st.expander("Setup Instructions: Train Locally or in Google Colab", expanded=True):
        st.markdown(
            """
            **Option A — Train Locally (Command Line)**
            1. Download datasets, clean duplicates, and generate leak-free splits:
               ```powershell
               python dataset_utils.py --download-plantvillage --download-crops --download-plantdoc --clean-and-split --export-samples
               ```
            2. Train AgriShield V2 and evaluate on the unseen test split:
               ```powershell
               python train_model.py
               ```
            **Option B — Train on Free GPU in Google Colab**
            1. Open `notebooks/AgriShield_V2_Colab_Training.ipynb` in Google Colab with a **T4 GPU**.
            2. Run all cells and extract the exported `models/v2/` bundle into `D:\\AgriShield_V2\\models\\v2\\`.
            """
        )


def render_rejected_panel(result: PredictionResult, preview_image: Image.Image, source_caption: str) -> None:
    """Display clear warning and safe inconclusive PDF option when input is rejected."""
    inc = generate_full_recommendation(
        predicted_label=None,
        confidence=0.0,
        uncertainty_level="rejected",
        warning_message=result.rejection_reason or result.warning_message,
        is_rejected=True,
        selected_crop=result.selected_crop,
        quality_warnings=result.quality_report.warnings if result.quality_report else [],
    )
    st.markdown(
        f"""
        <div class="result-banner-rejected">
            <div style="font-size:0.85rem; font-weight:700; text-transform:uppercase; color:#9A3412;">
                ⚠️ Inconclusive / Rejected Input
            </div>
            <div style="font-size:1.35rem; font-weight:800; color:#7C2D12; margin:0.25rem 0;">
                {REJECTED_IMAGE_WARNING}
            </div>
            <div style="font-size:0.95rem; color:#431407;">
                {result.rejection_reason or "Image failed quality, foliage-presence, or out-of-distribution checks."}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if result.quality_report:
        qr = result.quality_report
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Resolution", f"{qr.width}×{qr.height}")
        q2.metric("Brightness", f"{qr.mean_brightness:.0f}/255")
        q3.metric("Sharpness", f"{qr.blur_score:.1f}")
        q4.metric("Leaf Foliage %", f"{qr.foliage_ratio * 100:.1f}%")

    st.markdown("#### Recommended Safe Next Steps")
    for step in inc["safe_next_steps"]:
        st.markdown(f"- {step}")

    diagnosed_at = datetime.now().astimezone()
    report_id = generate_report_id(diagnosed_at)
    report_filename = build_report_filename(None, report_dt=diagnosed_at, is_rejected=True)
    pdf_bytes = generate_diagnosis_pdf(
        predicted_label=None,
        confidence=0.0,
        probabilities=result.probabilities,
        uncertainty_level="rejected",
        warning_message=result.rejection_reason or REJECTED_IMAGE_WARNING,
        source_name=source_caption,
        leaf_image=preview_image,
        report_id=report_id,
        diagnosed_at=diagnosed_at,
        model_version="2.0" if result.model_version == "v2" else "1.0",
        architecture=result.architecture,
        is_rejected=True,
        selected_crop=result.selected_crop,
    )
    st.download_button(
        label="Download Crop Diagnosis Report (PDF)",
        data=pdf_bytes,
        file_name=report_filename,
        mime="application/pdf",
        type="primary",
        width="stretch",
    )


def render_prediction_panel(result: PredictionResult, preview_image: Image.Image, source_caption: str) -> None:
    """Render uploaded image preview, confidence, crop mismatch, recommendations, and PDF export."""
    col_img, col_res = st.columns([1.0, 1.38], gap="large")

    with col_img:
        st.markdown('<div class="agri-card">', unsafe_allow_html=True)
        st.markdown("#### Uploaded Leaf Preview")
        st.image(preview_image, width="stretch", caption=source_caption)
        st.caption(
            f"Resolution: {preview_image.width} × {preview_image.height} px • "
            f"RGB Standardized (224 × 224) • Model v{'2.0' if result.model_version == 'v2' else '1.0'}"
        )
        if result.quality_report and result.quality_report.warnings:
            for qw in result.quality_report.warnings:
                st.caption(f"ℹ️ {qw}")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_res:
        if not result.success:
            st.error(result.error_message or "Unable to complete prediction.")
            return

        if result.is_rejected or not result.predicted_label:
            render_rejected_panel(result, preview_image, source_caption)
            return

        bundle = generate_full_recommendation(
            predicted_label=result.predicted_label,
            confidence=result.confidence,
            uncertainty_level=result.uncertainty_level,
            warning_message=result.warning_message,
            is_rejected=False,
            selected_crop=result.selected_crop,
            crop_mismatch=result.crop_mismatch,
            quality_warnings=result.quality_report.warnings if result.quality_report else [],
        )
        info = bundle["info"]
        is_healthy = bool(info.get("is_healthy", False))
        banner_cls = "result-banner-healthy" if is_healthy else "result-banner-disease"
        status_icon = "✅" if is_healthy else "🚨"

        st.markdown(
            f"""
            <div class="{banner_cls}">
                <div style="font-size:0.84rem; font-weight:700; text-transform:uppercase; letter-spacing:0.04em; color:#374151;">
                    {info.get("severity_badge", "Prediction Result")} • {info.get("disease_category", "")}
                </div>
                <div style="font-size:1.58rem; font-weight:800; color:#14281D; margin:0.2rem 0;">
                    {status_icon} {info.get("disease_name", result.predicted_label)}
                </div>
                <div style="font-size:0.98rem; color:#1F2937;">
                    Crop: <strong>{info.get("crop", "N/A")}</strong>
                    &nbsp;|&nbsp; Class: <strong>{result.predicted_label}</strong>
                    &nbsp;|&nbsp; Confidence: <strong>{result.confidence * 100:.2f}%</strong>
                </div>
                <div style="font-size:0.88rem; color:#4A6355; margin-top:0.2rem;">
                    <em>Scientific Name: {info.get("scientific_name", "N/A")}</em>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.progress(min(max(result.confidence, 0.0), 1.0))

        if bundle.get("mismatch_note"):
            st.markdown(
                f"""
                <div class="card-orange">
                    <strong>🌾 Manual Crop Selection Discrepancy</strong><br>
                    {bundle["mismatch_note"]}
                </div>
                """,
                unsafe_allow_html=True,
            )

        if result.uncertainty_level == "high_uncertainty" and result.warning_message:
            st.markdown(
                f"""
                <div class="card-orange">
                    <strong>⚠️ Low-Confidence Uncertainty Warning</strong><br>
                    {result.warning_message}
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif result.uncertainty_level == "moderate_uncertainty" and result.warning_message:
            st.markdown(
                f"""
                <div class="card-orange">
                    <strong>⚠️ Moderate Confidence Caution</strong><br>
                    {result.warning_message}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="card-green">
                    <strong>✅ High-Confidence Classification ({result.confidence * 100:.2f}%)</strong><br>
                    {CONFIDENCE_VS_SEVERITY_NOTE}
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("#### Top Alternative Predictions")
        top_items = list(result.probabilities.items())[:6]
        prob_df = pd.DataFrame(
            [{"Class": lbl, "Probability (%)": round(prob * 100, 2)} for lbl, prob in top_items]
        )
        st.dataframe(
            prob_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Probability (%)": st.column_config.ProgressColumn(
                    "Confidence (%)", format="%.2f%%", min_value=0.0, max_value=100.0
                )
            },
        )

        if result.crop_mismatch and result.crop_scoped_probabilities:
            st.markdown(f"#### Top Candidates Within Selected Crop ({result.selected_crop})")
            scoped_df = pd.DataFrame(
                [
                    {"Class": lbl, "Global Score (%)": round(prob * 100, 2)}
                    for lbl, prob in list(result.crop_scoped_probabilities.items())[:5]
                ]
            )
            st.dataframe(scoped_df, width="stretch", hide_index=True)

    st.markdown("---")

    # 1. Disease / Foliage Health Overview
    st.markdown("### 🔬 1. Disease Overview" if not is_healthy else "### 🌱 1. Foliage Health Overview")
    ov_card_cls = "card-green" if is_healthy else "card-red"
    st.markdown(
        f"""
        <div class="{ov_card_cls}">
            <div style="display:flex; flex-wrap:wrap; gap:1.2rem; margin-bottom:0.5rem;">
                <div><strong>Crop:</strong> {info.get("crop", "N/A")}</div>
                <div><strong>Condition:</strong> {info.get("disease_name", result.predicted_label)}</div>
                <div><strong>Confidence:</strong> {result.confidence * 100:.2f}% <em>(certainty, not severity)</em></div>
                <div><strong>Pathogen:</strong> {info.get("pathogen", "N/A")}</div>
            </div>
            <p style="margin-bottom:0.35rem;">{info.get("summary", "")}</p>
            <p style="margin-bottom:0; font-size:0.9rem;"><strong>Favorable Conditions:</strong> {info.get("favorable_conditions", "N/A")}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ov_col1, ov_col2, ov_col3 = st.columns(3, gap="medium")
    with ov_col1:
        st.markdown('<div class="agri-card">', unsafe_allow_html=True)
        st.markdown("#### 🦠 Cause & Epidemiology")
        st.write(info.get("cause", ""))
        st.markdown("</div>", unsafe_allow_html=True)
    with ov_col2:
        st.markdown('<div class="agri-card">', unsafe_allow_html=True)
        st.markdown("#### 🍃 Common Symptoms")
        for sym in info.get("symptoms", []):
            st.markdown(f"- {sym}")
        st.markdown("</div>", unsafe_allow_html=True)
    with ov_col3:
        st.markdown('<div class="agri-card">', unsafe_allow_html=True)
        st.markdown("#### 🌾 Possible Agricultural Impact")
        st.write(info.get("production_impact", ""))
        st.markdown("</div>", unsafe_allow_html=True)

    # 2. Immediate Action Plan
    st.markdown("### ⚡ 2. Immediate Action Plan")
    action_steps = info.get("immediate_action_plan", [])
    if action_steps:
        step_cols = st.columns(len(action_steps), gap="medium")
        card_style = "timeline-card" if is_healthy else "timeline-card-alert"
        for col, step_item in zip(step_cols, action_steps):
            with col:
                st.markdown(
                    f"""
                    <div class="{card_style}">
                        <h4 style="margin-top:0; color:#14281D;">{step_item.get("step", "")}</h4>
                        <p style="font-size:0.92rem; margin-bottom:0;">{step_item.get("detail", "")}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # 3. Treatment OR Healthy Plant Maintenance
    tr = info.get("treatment_and_recovery", {})
    if is_healthy and info.get("healthy_guidance"):
        hg = info["healthy_guidance"]
        st.markdown("### 💚 3. Healthy Crop Maintenance & Preventive Care")
        st.markdown(
            f'<div class="card-green"><strong>Healthy Status:</strong> {hg.get("status_summary", "")}</div>',
            unsafe_allow_html=True,
        )
        h1, h2, h3 = st.columns(3, gap="medium")
        with h1:
            st.markdown('<div class="agri-card">', unsafe_allow_html=True)
            st.markdown("#### 🌿 Maintenance Tips")
            for tip in hg.get("crop_maintenance_tips", []):
                st.markdown(f"- {tip}")
            st.markdown("</div>", unsafe_allow_html=True)
        with h2:
            st.markdown('<div class="agri-card">', unsafe_allow_html=True)
            st.markdown("#### 🛡️ Prevention Measures")
            for item in hg.get("disease_prevention_measures", []):
                st.markdown(f"- {item}")
            st.markdown("</div>", unsafe_allow_html=True)
        with h3:
            st.markdown('<div class="agri-card">', unsafe_allow_html=True)
            st.markdown("#### 💧 Water & Nutrients")
            for item in hg.get("water_and_nutrient_guidance", []):
                st.markdown(f"- {item}")
            st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown("### 🩺 3. Treatment Recommendations & Field Management")
        t1, t2 = st.columns(2, gap="medium")
        with t1:
            st.markdown('<div class="agri-card">', unsafe_allow_html=True)
            st.markdown("#### ✅ Integrated Pest Management (IPM)")
            for opt in tr.get("recommended_options", []):
                st.markdown(f"- {opt}")
            st.markdown("#### 🌿 Biological & Organic Control")
            for bio in tr.get("organic_biological_options", []):
                st.markdown(f"- {bio}")
            st.markdown("</div>", unsafe_allow_html=True)
        with t2:
            st.markdown('<div class="agri-card">', unsafe_allow_html=True)
            st.markdown("#### 🧪 Approved Label & Chemical Guidance")
            st.write(tr.get("fungicide_guidance", ""))
            st.markdown("#### 💧 Irrigation & Nutrient Management")
            st.markdown(f"- **Irrigation:** {tr.get('irrigation_management', '')}")
            st.markdown(f"- **Soil & Nutrients:** {tr.get('soil_and_nutrient_management', '')}")
            st.markdown("</div>", unsafe_allow_html=True)

        with st.expander("🌱 Recovery Outlook & Expert Consultation Triggers", expanded=True):
            st.markdown(f"**Recovery & Monitoring:** {tr.get('crop_recovery_and_monitoring', '')}")
            st.markdown(
                f'<div class="card-red"><strong>👨‍🌾 When to Consult an Agricultural Expert:</strong> {tr.get("when_to_consult_expert", "")}</div>',
                unsafe_allow_html=True,
            )

    # 4. Prevention Measures
    pm = info.get("prevention_measures", {})
    st.markdown("### 🛡️ 4. Crop-Specific Prevention Measures")
    with st.expander("View All 7 Preventive Farming Practices", expanded=True):
        p1, p2 = st.columns(2, gap="medium")
        with p1:
            st.markdown(f"- **Plant Spacing:** {pm.get('plant_spacing', '')}")
            st.markdown(f"- **Crop Rotation:** {pm.get('crop_rotation', '')}")
            st.markdown(f"- **Watering Practices:** {pm.get('watering_practices', '')}")
            st.markdown(f"- **Regular Inspection:** {pm.get('regular_inspection', '')}")
        with p2:
            st.markdown(f"- **Field Sanitation:** {pm.get('field_sanitation', '')}")
            st.markdown(f"- **Balanced Fertilization:** {pm.get('balanced_fertilization', '')}")
            st.markdown(f"- **Resistant Varieties:** {pm.get('resistant_varieties', '')}")

    # 5. Recovery & Monitoring Plan
    rp = info.get("recovery_monitoring_plan", {})
    st.markdown("### 📅 5. Recovery & Monitoring Schedule")
    if rp.get("schedule_disclaimer"):
        st.markdown(
            f'<div class="card-orange"><strong>⏱️ Schedule Note:</strong> {rp["schedule_disclaimer"]}</div>',
            unsafe_allow_html=True,
        )
    timeline = rp.get("timeline", [])
    if timeline:
        tl_cols = st.columns(len(timeline), gap="medium")
        for col, item in zip(tl_cols, timeline):
            with col:
                st.markdown(
                    f"""
                    <div class="timeline-card">
                        <h4 style="margin-top:0; color:#1B4332;">{item.get("window", "")}</h4>
                        <p style="font-size:0.92rem; margin-bottom:0;">{item.get("action", "")}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # 6. Precautions, Limitations & References
    st.markdown("### ⚠️ 6. Important Precautions & Limitations")
    precautions = list(bundle["precautions"])
    if info.get("limitations"):
        precautions.append(f"Diagnostic Scope Limitation: {info['limitations']}")
    precaution_items_html = "".join(f"<li>{p}</li>" for p in precautions)
    st.markdown(
        f"""
        <div class="card-red">
            <strong>Safety, Confidence Measurement &amp; AI Scope Precautions</strong>
            <ul style="margin-top:0.5rem; margin-bottom:0;">
                {precaution_items_html}
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("📚 Agricultural Research & Extension References"):
        for ref in info.get("references", AGRICULTURAL_REFERENCES):
            st.markdown(f"- {ref}")

    st.markdown("---")
    st.markdown("### 📄 Printable Crop Diagnosis Report")
    diagnosed_at = datetime.now().astimezone()
    report_id = generate_report_id(diagnosed_at)
    report_filename = build_report_filename(result.predicted_label, report_dt=diagnosed_at)
    pdf_bytes = generate_diagnosis_pdf(
        predicted_label=result.predicted_label,
        confidence=result.confidence,
        probabilities=result.probabilities,
        uncertainty_level=result.uncertainty_level,
        warning_message=result.warning_message,
        source_name=source_caption,
        leaf_image=preview_image,
        report_id=report_id,
        diagnosed_at=diagnosed_at,
        model_version="2.0" if result.model_version == "v2" else "1.0",
        architecture=result.architecture,
        is_rejected=False,
        selected_crop=result.selected_crop,
    )
    st.markdown(
        f"""
        <div class="card-green">
            <strong>Ready for Offline Print &amp; Field Sharing</strong><br>
            Report ID: <code>{report_id}</code> • File: <code>{report_filename}</code><br>
            <small>Generated 100% offline. Uploaded photos remain in memory only and are never saved permanently.</small>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.download_button(
        label="Download Crop Diagnosis Report (PDF)",
        data=pdf_bytes,
        file_name=report_filename,
        mime="application/pdf",
        type="primary",
        width="stretch",
    )


def render_home_and_diagnosis(
    model: Any,
    class_labels: list[str] | None,
    load_err: str | None,
    active_version: str,
    model_meta: dict[str, Any],
) -> None:
    """Render multi-crop selection, upload/camera/sample input, and live diagnosis."""
    active_crops = sorted({lbl.split(" ", 1)[0] for lbl in (class_labels or [])})

    intro_left, intro_right = st.columns([1.65, 1.0], gap="large")
    with intro_left:
        st.markdown(
            f"""
            <div class="agri-card">
                <h3>Multi-Crop Foliar Disease Screening</h3>
                <p style="margin-bottom:0.55rem;">
                    <strong>AgriShield v2.0</strong> extends deep-learning crop protection across
                    <strong>{len(active_crops)} crops</strong> and <strong>{len(class_labels or [])} categories</strong>
                    using transfer learning, image-quality validation, and out-of-distribution rejection checks.
                </p>
                <p style="margin-bottom:0;">
                    Select <strong>Auto-Detect</strong> or specify your crop below, then upload a leaf photograph,
                    capture from camera, or test an offline demonstration sample.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with intro_right:
        model_ready = model is not None and class_labels is not None and load_err is None
        status_html = (
            f'<span class="status-pill-ready">● Model v{"2.0" if active_version == "v2" else "1.0"} Ready</span>'
            if model_ready
            else '<span class="status-pill-missing">● Model Unavailable</span>'
        )
        st.markdown(
            f"""
            <div class="agri-card">
                <h4>System Readiness</h4>
                <div style="margin-bottom:0.7rem;">{status_html}</div>
                <div style="font-size:0.89rem; color:#4A6355;">
                    <strong>Architecture:</strong> {model_meta.get("architecture", "MobileNetV2")}<br>
                    <strong>Active Classes:</strong> {len(class_labels or [])} across {len(active_crops)} crops<br>
                    <strong>OOD &amp; Quality Guard:</strong> Active (blur, dark, non-leaf, entropy)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if model is None or class_labels is None:
        render_setup_instructions()

    st.markdown("### Leaf Image Diagnosis")
    crop_options = ["Auto-Detect (All Crops)"] + active_crops
    selected_crop = st.selectbox(
        "Target Crop Mode (searchable — choose Auto-Detect or pick a crop):",
        options=crop_options,
        index=0,
        help="Manual crop selection does not force incompatible labels; mismatches are flagged transparently.",
    )

    input_col1, input_col2 = st.columns([1.25, 1.0], gap="large")
    samples = load_legitimate_samples()
    if selected_crop != "Auto-Detect (All Crops)" and samples:
        filtered_samples = [s for s in samples if s["crop"].lower() == selected_crop.lower()]
        display_samples = filtered_samples or samples
    else:
        display_samples = samples

    uploaded_file = None
    camera_file = None
    selected_sample: dict[str, Any] | None = None

    with input_col1:
        uploaded_file = st.file_uploader(
            "Upload a crop leaf photograph (JPG, JPEG, PNG — max 15 MB)",
            type=["jpg", "jpeg", "png"],
            help="Best results come from a sharp, well-lit close-up photo of a single leaf.",
        )
        with st.expander("📷 Capture Leaf Photo Using Camera (Mobile / Webcam)", expanded=False):
            camera_file = st.camera_input("Take a leaf photograph")

    with input_col2:
        st.markdown("**Offline Demonstration Samples (Unseen Test Split)**")
        if display_samples:
            sample_options = ["None (use uploaded/camera image)"] + [s["display_name"] for s in display_samples]
            chosen_name = st.selectbox("Select a held-out sample leaf:", options=sample_options, index=0)
            if chosen_name != "None (use uploaded/camera image)":
                selected_sample = next(s for s in display_samples if s["display_name"] == chosen_name)
                st.caption(f"Source: {selected_sample['source']}")
        else:
            st.info("No offline samples found in `assets/samples/`.")

    active_source: Any = None
    source_caption = ""
    if uploaded_file is not None:
        ok_meta, err_meta = validate_uploaded_file_metadata(uploaded_file.name, uploaded_file.size)
        if not ok_meta:
            st.error(err_meta)
            return
        active_source = uploaded_file
        source_caption = f"Uploaded: {sanitize_filename(uploaded_file.name)}"
    elif camera_file is not None:
        active_source = camera_file
        source_caption = "Camera Capture"
    elif selected_sample is not None:
        active_source = selected_sample["path"]
        source_caption = f"Sample: {selected_sample['filename']} (Ground Truth: {selected_sample.get('true_label', 'Test Split')})"

    if active_source is None:
        st.info("Upload a leaf photograph, use the camera input, or choose a sample image above to start diagnosis.")
        return

    try:
        preview_image = open_rgb_image(active_source)
    except (UnidentifiedImageError, ValueError, FileNotFoundError, OSError) as exc:
        st.error(f"Could not decode the selected image safely: {exc}")
        return

    if model is None or class_labels is None:
        st.image(preview_image, width=320, caption=source_caption)
        st.warning("Preview loaded, but inference is disabled until a trained model is available.")
        return

    paths = get_version_paths(active_version)
    with st.spinner("Running image quality checks and multi-crop CNN inference..."):
        result = predict_image(
            active_source,
            model=model,
            class_labels=class_labels,
            model_path=paths["model"],
            labels_path=paths["labels"],
            version=active_version,
            selected_crop=selected_crop,
            enforce_quality_gate=True,
            architecture=model_meta.get("architecture"),
        )

    render_prediction_panel(result, preview_image, source_caption)


def render_crop_library_tab(class_labels: list[str] | None) -> None:
    """Render searchable supported crop and disease library."""
    st.markdown("### Supported Crop & Disease Knowledge Library")
    search_q = st.text_input("Search crops, diseases, scientific names, or pathogens:", placeholder="e.g., Rice, Rust, Alternaria, Cotton...")
    library = get_crop_library_summary(class_labels)

    matched_crops = 0
    for group in library:
        crop = group["crop"]
        cats = group["categories"]
        if search_q.strip():
            q = search_q.strip().lower()
            cats = [
                c for c in cats
                if q in crop.lower()
                or q in c["class_label"].lower()
                or q in c["disease_name"].lower()
                or q in c["scientific_name"].lower()
                or q in c["disease_category"].lower()
            ]
        if not cats:
            continue
        matched_crops += 1
        with st.expander(f"🌱 {crop} ({len(cats)} categories)", expanded=bool(search_q.strip())):
            rows = [
                {
                    "Class Label": c["class_label"],
                    "Condition": c["disease_name"],
                    "Scientific Name": c["scientific_name"],
                    "Category": c["disease_category"],
                    "Status": "Healthy" if c["is_healthy"] else "Disease / Pest",
                }
                for c in cats
            ]
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            for c in cats:
                if "consolidat" in c["limitations"].lower() or "stalk" in c["limitations"].lower() or "elisa" in c["limitations"].lower():
                    st.caption(f"ℹ️ **{c['class_label']} Note:** {c['limitations']}")

    if matched_crops == 0:
        st.info("No crops or diseases matched your search query.")


def render_methodology_tab() -> None:
    """Render V2 methodology, data cleaning, OOD safeguards, and transfer learning architecture."""
    st.markdown("### AgriShield V2 Machine Learning Pipeline")
    cols = st.columns(4, gap="medium")
    steps = [
        ("1. Multi-Source Curation", "Combines PlantVillage (with official leaf-map grouping) and verified CC-BY / CC-BY-NC datasets for Cotton, Rice, Wheat, Sugarcane, Banana, and Soybean."),
        ("2. Cleaning & Leak-Free Splits", "Removes corrupted files, exact SHA-256 duplicates, and perceptual-hash near-duplicates before group-aware 70% / 15% / 15% splitting."),
        ("3. Transfer Learning", "Two-stage training (frozen ImageNet backbone + top-layer fine-tuning with frozen BatchNorm), balanced class weights, EarlyStopping, and ReduceLROnPlateau."),
        ("4. Quality & OOD Guardrails", "Pre-inference checks reject blurry, dark, flat, or non-leaf images; post-inference confidence, margin, and Shannon entropy checks withhold unreliable predictions."),
    ]
    for col, (title, body) in zip(cols, steps):
        with col:
            st.markdown(
                f'<div class="step-card"><h4 style="color:#1B4332; margin-top:0;">{title}</h4>'
                f'<p style="font-size:0.90rem; color:#2C4436; margin-bottom:0;">{body}</p></div>',
                unsafe_allow_html=True,
            )


def render_performance_tab() -> None:
    """Render V2 evaluation metrics alongside preserved historical V1 prototype metrics."""
    st.markdown("### Model Evaluation & Version Comparison")
    v2_metrics = load_real_metrics("v2")
    v1_metrics = load_real_metrics("v1")

    if v2_metrics is None:
        st.info("Version 2.0 evaluation metrics (`models/v2/metrics.json`) are not generated yet. Train or evaluate V2 first.")
    else:
        st.markdown("#### AgriShield v2.0 — Independent Unseen Test Set Performance")
        m1, m2, m3, m4, m5 = st.columns(5, gap="medium")
        m1.markdown(f'<div class="metric-box"><div class="metric-label">Test Accuracy</div><div class="metric-value">{v2_metrics["test_accuracy"]*100:.2f}%</div></div>', unsafe_allow_html=True)
        m2.markdown(f'<div class="metric-box"><div class="metric-label">Macro F1</div><div class="metric-value">{v2_metrics["macro_f1"]*100:.2f}%</div></div>', unsafe_allow_html=True)
        m3.markdown(f'<div class="metric-box"><div class="metric-label">Weighted F1</div><div class="metric-value">{v2_metrics["weighted_f1"]*100:.2f}%</div></div>', unsafe_allow_html=True)
        m4.markdown(f'<div class="metric-box"><div class="metric-label">Latency (CPU)</div><div class="metric-value">{v2_metrics.get("inference_latency_ms", "N/A")} ms</div></div>', unsafe_allow_html=True)
        m5.markdown(f'<div class="metric-box"><div class="metric-label">Model Size</div><div class="metric-value">{v2_metrics.get("model_size_mb", "N/A")} MB</div></div>', unsafe_allow_html=True)

        st.caption(
            f"Architecture: {v2_metrics.get('architecture', 'MobileNetV2')} • "
            f"Classes: {v2_metrics.get('num_classes')} across {v2_metrics.get('num_crops')} crops • "
            f"Trained (UTC): {v2_metrics.get('trained_at_utc', 'N/A')}"
        )

        v2_paths = get_version_paths("v2")
        p1, p2 = st.columns(2, gap="large")
        with p1:
            st.markdown("##### Training & Validation Curves")
            if v2_paths["history_plot"].exists():
                st.image(str(v2_paths["history_plot"]), width="stretch")
        with p2:
            st.markdown("##### Confusion Matrix (Unseen Test Split)")
            if v2_paths["confusion_plot"].exists():
                st.image(str(v2_paths["confusion_plot"]), width="stretch")

        crop_wise = v2_metrics.get("crop_wise_metrics", {})
        if crop_wise:
            st.markdown("##### Crop-Wise Performance Breakdown")
            c_rows = [
                {
                    "Crop": crop,
                    "Test Samples": vals.get("support", 0),
                    "Disease Accuracy (%)": round(vals.get("exact_disease_accuracy", 0.0) * 100, 2),
                    "Crop ID Accuracy (%)": round(vals.get("crop_identification_accuracy", 0.0) * 100, 2),
                    "Macro F1 (%)": round(vals.get("macro_f1", 0.0) * 100, 2),
                }
                for crop, vals in sorted(crop_wise.items())
            ]
            st.dataframe(pd.DataFrame(c_rows), width="stretch", hide_index=True)

        ext = v2_metrics.get("external_real_world_eval")
        if isinstance(ext, dict) and ext.get("samples"):
            st.markdown("##### External Real-World Field Test (PlantDoc — Unseen Domain)")
            st.info(
                f"Evaluated on {ext['samples']} real-world PlantDoc field photographs across "
                f"{len(ext.get('classes_evaluated', []))} overlapping classes: "
                f"Accuracy = **{ext['accuracy'] * 100:.2f}%**, Macro F1 = **{ext['macro_f1'] * 100:.2f}%**."
            )

        report = v2_metrics.get("classification_report", {})
        if report:
            with st.expander("View Full Per-Class Evaluation Report", expanded=False):
                rows = []
                for cls in v2_metrics.get("classes", []):
                    cm_d = report.get(cls, {})
                    rows.append(
                        {
                            "Class": cls,
                            "Accuracy (%)": round(cm_d.get("accuracy", 0.0) * 100, 2),
                            "Precision (%)": round(cm_d.get("precision", 0.0) * 100, 2),
                            "Recall (%)": round(cm_d.get("recall", 0.0) * 100, 2),
                            "F1-Score (%)": round(cm_d.get("f1-score", 0.0) * 100, 2),
                            "Support": int(cm_d.get("support", 0)),
                        }
                    )
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    if v1_metrics is not None:
        st.markdown("---")
        st.markdown("#### Version 1.0 Historical Prototype Baseline (4 Classes Only)")
        st.caption(
            "Preserved strictly for historical comparison — Version 1.0 evaluated only 4 Tomato/Potato Early Blight classes "
            f"(3,743 images). Historical V1 Test Accuracy: {v1_metrics['test_accuracy'] * 100:.2f}%, "
            f"Macro F1: {v1_metrics['macro_f1'] * 100:.2f}%."
        )


def render_about_and_setup_tab() -> None:
    """Render dataset registry, split audit, and offline architecture documentation."""
    st.markdown("### Dataset Provenance Registry")
    reg_entries = load_dataset_registry(DATASET_REGISTRY_PATH)
    if reg_entries:
        reg_df = pd.DataFrame(
            [
                {
                    "Dataset": e.get("dataset_name"),
                    "License": e.get("license"),
                    "Crops": ", ".join(e.get("supported_crops", [])),
                    "Images": e.get("number_of_images", 0),
                    "Status": e.get("status", ""),
                    "Source": e.get("source_url", ""),
                }
                for e in reg_entries
            ]
        )
        st.dataframe(reg_df, width="stretch", hide_index=True)

    if QUALITY_REPORT_PATH.exists():
        try:
            qr = json.loads(QUALITY_REPORT_PATH.read_text(encoding="utf-8"))
            st.markdown("### Automated Dataset Quality & Deduplication Audit")
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Raw Valid Images", qr.get("total_raw_valid", 0))
            q2.metric("Corrupt Removed", qr.get("corrupted_or_invalid_removed", 0))
            q3.metric("Duplicates Removed", qr.get("exact_duplicates_removed", 0) + qr.get("near_duplicates_removed", 0))
            q4.metric("Curated Clean Total", qr.get("total_processed_images", 0))
        except Exception:
            pass

    split_counts = get_split_counts(DATASET_DIR)
    if split_counts:
        st.markdown("### Local Dataset Split Distribution")
        st.dataframe(pd.DataFrame(split_counts), width="stretch")


def main() -> None:
    """Application entry point."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    reg = build_model_registry()
    available_versions = [m for m in reg["models"] if m["available"]]
    default_version = reg["default_version"]

    with st.sidebar:
        st.markdown("### ⚙️ Model Version Selection")
        if available_versions:
            version_options = [m["version_key"] for m in available_versions]
            version_labels = {m["version_key"]: m["display_name"] for m in available_versions}
            active_version = st.selectbox(
                "Active Inference Model:",
                options=version_options,
                index=version_options.index(default_version) if default_version in version_options else 0,
                format_func=lambda k: version_labels.get(k, k),
            )
        else:
            active_version = default_version
            st.warning("No trained model weights found locally.")

        st.markdown("---")
        st.caption("AgriShield operates 100% offline with in-memory image processing and zero paid APIs.")

    paths = get_version_paths(active_version)
    model, class_labels, load_err = get_cached_model_bundle(
        active_version,
        _file_mtime(paths["model"]),
        _file_mtime(paths["labels"]),
    )
    active_meta = next((m for m in reg["models"] if m["version_key"] == active_version), {})
    active_crops = sorted({lbl.split(" ", 1)[0] for lbl in (class_labels or [])})
    crop_pills_html = "".join(f'<span class="class-pill">{c}</span>' for c in active_crops)

    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-badge">AgriShield v2.0 • Multi-Crop Transfer Learning • 100% Offline Ready</div>
            <div class="hero-title">🌱 AgriShield: Multi-Crop &amp; Multi-Disease AI Detection</div>
            <div class="hero-subtitle">
                AI-powered foliar screening across {len(active_crops)} crops and {len(class_labels or [])} validated
                healthy and disease categories, featuring image-quality validation, out-of-distribution rejection,
                agronomic IPM guidance, and printable A4 PDF reports.
            </div>
            <div class="pill-row">{crop_pills_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_home, tab_lib, tab_method, tab_perf, tab_about = st.tabs(
        [
            "🌿 Leaf Diagnosis",
            "🌾 Supported Crop Library",
            "🧠 Methodology",
            "📊 Model Performance",
            "ℹ️ Dataset Registry & Setup",
        ]
    )

    with tab_home:
        render_home_and_diagnosis(model, class_labels, load_err, active_version, active_meta)
    with tab_lib:
        render_crop_library_tab(class_labels)
    with tab_method:
        render_methodology_tab()
    with tab_perf:
        render_performance_tab()
    with tab_about:
        render_about_and_setup_tab()

    st.markdown(
        '<div class="footer-note">AgriShield v2.0 • Multi-Crop &amp; Multi-Disease AI Detection System • Offline Python, Streamlit &amp; TensorFlow/Keras</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
