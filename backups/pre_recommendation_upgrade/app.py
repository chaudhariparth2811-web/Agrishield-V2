"""AgriShield: Early Blight Detection in Crops — Streamlit Web Application."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st

from config import (
    ALLOWED_IMAGE_EXTENSIONS,
    CANONICAL_CLASSES,
    CLASS_LABELS_PATH,
    CONFUSION_MATRIX_PLOT_PATH,
    DATASET_DIR,
    METRICS_PATH,
    MODEL_PATH,
    SAMPLES_DIR,
    TRAINING_HISTORY_PLOT_PATH,
)
from dataset_utils import get_split_counts
from disease_info import get_disease_info
from predict import PredictionResult, load_model_bundle, open_rgb_image, predict_image

st.set_page_config(
    page_title="AgriShield | Early Blight Detection in Crops",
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
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1180px;
    }

    .hero-banner {
        background: linear-gradient(135deg, #1B4332 0%, #2D6A4F 65%, #40916C 100%);
        color: #FFFFFF;
        padding: 2rem 2.2rem;
        border-radius: 18px;
        box-shadow: 0 10px 28px rgba(27, 67, 50, 0.14);
        margin-bottom: 1.4rem;
    }

    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.30);
        color: #FFFFFF;
        font-size: 0.80rem;
        font-weight: 600;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        letter-spacing: 0.03em;
        margin-bottom: 0.75rem;
    }

    .hero-title {
        font-size: 2.15rem;
        font-weight: 800;
        line-height: 1.2;
        margin: 0 0 0.5rem 0;
        color: #FFFFFF;
    }

    .hero-subtitle {
        font-size: 1.02rem;
        line-height: 1.55;
        color: #E9F7EE;
        margin: 0 0 1rem 0;
        max-width: 820px;
    }

    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }

    .class-pill {
        background: rgba(255, 255, 255, 0.14);
        color: #FFFFFF;
        border: 1px solid rgba(255, 255, 255, 0.24);
        padding: 0.28rem 0.72rem;
        border-radius: 999px;
        font-size: 0.84rem;
        font-weight: 500;
    }

    .agri-card {
        background: #FFFFFF;
        border: 1px solid var(--agri-border);
        border-radius: 14px;
        padding: 1.35rem 1.45rem;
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
        padding: 0.30rem 0.80rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.84rem;
    }

    .status-pill-missing {
        display: inline-block;
        background: #FEF3C7;
        color: #92400E;
        border: 1px solid #FCD34D;
        padding: 0.30rem 0.80rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.84rem;
    }

    .result-banner-healthy {
        background: #ECFDF3;
        border-left: 6px solid #2D6A4F;
        border-radius: 12px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 1rem;
    }

    .result-banner-disease {
        background: #FFF7ED;
        border-left: 6px solid #D97706;
        border-radius: 12px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 1rem;
    }

    .metric-box {
        background: #FFFFFF;
        border: 1px solid var(--agri-border);
        border-radius: 12px;
        padding: 1rem 1.1rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(27, 67, 50, 0.04);
    }

    .metric-label {
        font-size: 0.82rem;
        color: var(--agri-muted);
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }

    .metric-value {
        font-size: 1.65rem;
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

    @media (max-width: 768px) {
        .hero-banner {
            padding: 1.4rem 1.25rem;
        }
        .hero-title {
            font-size: 1.55rem;
        }
    }
</style>
"""


@st.cache_resource(show_spinner=False)
def get_cached_model_bundle(model_mtime: float, labels_mtime: float) -> tuple[Any, list[str] | None, str | None]:
    """Cache loaded model and class labels, invalidating automatically if files update."""
    _ = (model_mtime, labels_mtime)
    return load_model_bundle(MODEL_PATH, CLASS_LABELS_PATH)


def _file_mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else -1.0


def load_legitimate_samples() -> list[dict[str, Any]]:
    """Return legitimate sample images present in assets/samples/ (never synthetic fakes)."""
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
        true_label = meta.get("true_label", "PlantVillage Sample")
        samples.append(
            {
                "path": file_path,
                "filename": file_path.name,
                "display_name": f"{true_label} — {file_path.name}",
                "true_label": meta.get("true_label"),
                "source": meta.get("source", "Legitimate PlantVillage sample"),
            }
        )
    return samples


def load_real_metrics() -> dict[str, Any] | None:
    """Load saved evaluation metrics JSON if present and valid."""
    if not METRICS_PATH.exists():
        return None
    try:
        data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (json.JSONDecodeError, OSError):
        return None


def render_setup_instructions() -> None:
    """Display clear setup instructions when the trained model is unavailable."""
    st.warning(
        "Trained CNN model not found (`models/agrishield_mobilenetv2.keras` or "
        "`models/class_labels.json` is missing). AgriShield never simulates predictions—please "
        "train the model locally or via the included Google Colab notebook first."
    )
    with st.expander("Setup Instructions: Train Locally or in Google Colab", expanded=True):
        st.markdown(
            """
            **Option A — Train Locally (Command Line)**
            1. Download the 4 PlantVillage target classes and create stratified `train/val/test` splits:
               ```bash
               python dataset_utils.py --download --split --export-samples
               ```
            2. Train MobileNetV2 with Early Stopping and independent test evaluation:
               ```bash
               python train_model.py
               ```
            3. Click **Reload Model Status** or refresh this page once `models/agrishield_mobilenetv2.keras` is created.

            **Option B — Train on Free GPU in Google Colab**
            1. Open `notebooks/AgriShield_Colab_Training.ipynb` in [Google Colab](https://colab.research.google.com/).
            2. Enable GPU (`Runtime -> Change runtime type -> T4 GPU`) and run all cells.
            3. Download `agrishield_models.zip` and extract its contents into the local `models/` directory.
            """
        )


def render_prediction_panel(result: PredictionResult, preview_image: Image.Image, source_caption: str) -> None:
    """Render uploaded image preview, prediction confidence, warnings, and disease guidance."""
    col_img, col_res = st.columns([1.0, 1.35], gap="large")

    with col_img:
        st.markdown('<div class="agri-card">', unsafe_allow_html=True)
        st.markdown("#### Uploaded Leaf Preview")
        st.image(preview_image, use_container_width=True, caption=source_caption)
        st.caption(f"Resolution: {preview_image.width} × {preview_image.height} px • RGB Standardized (224 × 224 for inference)")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_res:
        if not result.success or not result.predicted_label:
            st.error(result.error_message or "Unable to complete prediction.")
            return

        info = result.disease_info
        is_healthy = bool(info.get("is_healthy", False))
        banner_cls = "result-banner-healthy" if is_healthy else "result-banner-disease"
        status_icon = "✅" if is_healthy else "⚠️"

        st.markdown(
            f"""
            <div class="{banner_cls}">
                <div style="font-size:0.85rem; font-weight:700; text-transform:uppercase; letter-spacing:0.04em; color:#374151;">
                    {info.get("severity_badge", "Prediction Result")}
                </div>
                <div style="font-size:1.65rem; font-weight:800; color:#14281D; margin:0.2rem 0;">
                    {status_icon} {result.predicted_label}
                </div>
                <div style="font-size:1.0rem; color:#1F2937;">
                    Model Confidence: <strong>{result.confidence * 100:.2f}%</strong>
                    &nbsp;|&nbsp; Crop: <strong>{info.get("crop", "N/A")}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.progress(min(max(result.confidence, 0.0), 1.0))

        if result.uncertainty_level == "high_uncertainty" and result.warning_message:
            st.error(f"**Uncertainty Warning:** {result.warning_message}")
        elif result.uncertainty_level == "moderate_uncertainty" and result.warning_message:
            st.warning(f"**Caution:** {result.warning_message}")
        else:
            st.success(
                "High-confidence prediction. Still verify visually against symptoms below "
                "and inspect multiple leaves across the plant."
            )

        st.markdown("#### Class Probability Distribution")
        prob_df = pd.DataFrame(
            [
                {"Class": label, "Probability (%)": round(prob * 100, 2)}
                for label, prob in result.probabilities.items()
            ]
        )
        st.dataframe(
            prob_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Probability (%)": st.column_config.ProgressColumn(
                    "Confidence (%)",
                    format="%.2f%%",
                    min_value=0.0,
                    max_value=100.0,
                )
            },
        )

    # Disease information, prevention, and recommendations section
    st.markdown("### Agronomic Guidance & Disease Information")
    g_col1, g_col2, g_col3 = st.columns(3, gap="medium")

    with g_col1:
        st.markdown('<div class="agri-card">', unsafe_allow_html=True)
        st.markdown("#### 🔬 Overview & Symptoms")
        st.markdown(f"**Pathogen:** {info.get('pathogen', 'N/A')}")
        st.write(info.get("summary", ""))
        st.markdown("**Key Visual Cues:**")
        for item in info.get("symptoms", []):
            st.markdown(f"- {item}")
        st.markdown("</div>", unsafe_allow_html=True)

    with g_col2:
        st.markdown('<div class="agri-card">', unsafe_allow_html=True)
        st.markdown("#### 🛡️ Prevention Guidance")
        for item in info.get("prevention", []):
            st.markdown(f"- {item}")
        st.markdown("</div>", unsafe_allow_html=True)

    with g_col3:
        st.markdown('<div class="agri-card">', unsafe_allow_html=True)
        st.markdown("#### 📋 Recommended Actions")
        for item in info.get("recommendations", []):
            st.markdown(f"- {item}")
        st.info(
            "Disclaimer: AgriShield is an educational AI screening aid. Always consult a local "
            "agricultural extension officer or agronomist before chemical treatment."
        )
        st.markdown("</div>", unsafe_allow_html=True)


def render_home_and_diagnosis(model: Any, class_labels: list[str] | None, load_err: str | None) -> None:
    """Render Homepage introduction, upload widget, legitimate samples, and live diagnosis."""
    intro_left, intro_right = st.columns([1.65, 1.0], gap="large")
    with intro_left:
        st.markdown(
            """
            <div class="agri-card">
                <h3>Early Detection Protects Yield</h3>
                <p style="margin-bottom:0.6rem;">
                    <strong>Early Blight</strong> (caused primarily by <em>Alternaria solani</em>)
                    is a damaging fungal disease in <strong>Tomato</strong> and <strong>Potato</strong> crops.
                    Identifying target-spot lesions early on lower foliage enables timely sanitation,
                    moisture control, and targeted intervention before severe defoliation occurs.
                </p>
                <p style="margin-bottom:0;">
                    Upload a clear close-up leaf image (JPG, JPEG, or PNG) below to classify it across
                    4 PlantVillage classes using MobileNetV2 transfer learning.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with intro_right:
        model_ready = model is not None and class_labels is not None and load_err is None
        status_html = (
            '<span class="status-pill-ready">● Model Ready for Inference</span>'
            if model_ready
            else '<span class="status-pill-missing">● Model Not Found — Setup Required</span>'
        )
        st.markdown(
            f"""
            <div class="agri-card">
                <h4>System Readiness</h4>
                <div style="margin-bottom:0.75rem;">{status_html}</div>
                <div style="font-size:0.9rem; color:#4A6355;">
                    <strong>Backbone:</strong> MobileNetV2 (224×224 RGB)<br>
                    <strong>Supported Formats:</strong> JPG, JPEG, PNG<br>
                    <strong>Uncertainty Guard:</strong> Active (&lt;60% warn, &lt;80% caution)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if model is None or class_labels is None:
        render_setup_instructions()

    st.markdown("### Leaf Image Diagnosis")
    input_col1, input_col2 = st.columns([1.3, 1.0], gap="large")

    uploaded_file = None
    selected_sample: dict[str, Any] | None = None
    samples = load_legitimate_samples()

    with input_col1:
        uploaded_file = st.file_uploader(
            "Upload a Tomato or Potato leaf image (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            help="Best results come from a single well-lit leaf against a simple background.",
        )

    with input_col2:
        st.markdown("**Demonstration Sample Images (PlantVillage Test Split)**")
        if samples:
            sample_options = ["None (use uploaded file)"] + [s["display_name"] for s in samples]
            chosen_name = st.selectbox(
                "Or test with a held-out sample image:",
                options=sample_options,
                index=0,
            )
            if chosen_name != "None (use uploaded file)":
                selected_sample = next(s for s in samples if s["display_name"] == chosen_name)
                st.caption(f"Source: {selected_sample['source']}")
        else:
            st.info(
                "No sample images found in `assets/samples/`. Run "
                "`python dataset_utils.py --download --split --export-samples` "
                "to populate legitimate PlantVillage test samples."
            )

    active_source: Any = None
    source_caption = ""
    if uploaded_file is not None:
        active_source = uploaded_file
        source_caption = f"Uploaded file: {uploaded_file.name}"
    elif selected_sample is not None:
        active_source = selected_sample["path"]
        source_caption = f"Sample: {selected_sample['filename']} (Ground Truth: {selected_sample.get('true_label', 'PlantVillage')})"

    if active_source is None:
        st.info("Upload a leaf image or select a sample image above to begin diagnosis.")
        return

    try:
        preview_image = open_rgb_image(active_source)
    except (UnidentifiedImageError, ValueError, FileNotFoundError, OSError) as exc:
        st.error(f"Could not read the selected image: {exc}")
        return

    if model is None or class_labels is None:
        st.image(preview_image, width=320, caption=source_caption)
        st.warning("Preview loaded, but inference is disabled until a trained model is available.")
        return

    with st.spinner("Analyzing leaf texture and lesion patterns..."):
        result = predict_image(active_source, model=model, class_labels=class_labels)

    render_prediction_panel(result, preview_image, source_caption)


def render_methodology_tab() -> None:
    """Render project methodology, preprocessing parity, and transfer learning architecture."""
    st.markdown("### End-to-End Machine Learning Methodology")
    cols = st.columns(4, gap="medium")
    steps = [
        (
            "1. Dataset & Splitting",
            "Curates 4 classes (Tomato/Potato Healthy & Early Blight) from PlantVillage. "
            "Applies a deterministic 70% train / 15% validation / 15% independent test split "
            "with zero cross-split leakage.",
        ),
        (
            "2. Consistent Preprocessing",
            "Both training and Streamlit inference decode RGB images with EXIF correction, "
            "resize bilinearly to 224×224, and apply MobileNetV2 `preprocess_input` scaling "
            "to `[-1.0, 1.0]`.",
        ),
        (
            "3. Transfer Learning",
            "Uses ImageNet-pretrained MobileNetV2 (`include_top=False`) with GlobalAveragePooling2D, "
            "BatchNorm, Dropout, and a 4-way Softmax head, trained with balanced class weights, "
            "EarlyStopping, and optional top-layer fine-tuning.",
        ),
        (
            "4. Evaluation & Guardrails",
            "Measures accuracy, loss, per-class precision/recall/F1, and confusion matrix on the "
            "unseen test split. Inference surfaces uncertainty warnings for low confidence or "
            "narrow class margins.",
        ),
    ]
    for col, (title, body) in zip(cols, steps):
        with col:
            st.markdown(
                f"""
                <div class="step-card">
                    <h4 style="color:#1B4332; margin-top:0;">{title}</h4>
                    <p style="font-size:0.92rem; color:#2C4436; margin-bottom:0;">{body}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### Model Architecture Summary")
    st.markdown(
        """
        <div class="agri-card">
            <ul>
                <li><strong>Input Tensor:</strong> <code>(224, 224, 3)</code> normalized via <code>mobilenet_v2.preprocess_input</code></li>
                <li><strong>Backbone:</strong> <code>MobileNetV2(weights="imagenet", include_top=False)</code> (depthwise separable convolutions for fast CPU/edge inference)</li>
                <li><strong>Classification Head:</strong> <code>GlobalAveragePooling2D</code> → <code>BatchNormalization</code> → <code>Dropout(0.30)</code> → <code>Dense(128, relu)</code> → <code>Dropout(0.20)</code> → <code>Dense(4, softmax)</code></li>
                <li><strong>Training Strategy:</strong> Stage 1 frozen backbone (Adam <code>1e-3</code>) + Stage 2 fine-tuning top 30 layers with BatchNorm frozen (Adam <code>1e-5</code>)</li>
                <li><strong>Regularization:</strong> Balanced class weights + training-only flips/rotation/zoom/contrast + <code>EarlyStopping</code> &amp; <code>ReduceLROnPlateau</code></li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_performance_tab() -> None:
    """Render genuine saved model metrics, training curves, and confusion matrix."""
    st.markdown("### Independent Test Set Model Performance")
    metrics = load_real_metrics()

    if metrics is None:
        st.warning(
            "No saved evaluation metrics (`models/metrics.json`) were found. "
            "AgriShield only displays genuine metrics measured on the independent test split."
        )
        st.info("Run `python train_model.py` (or the Colab notebook) to train the model and generate real metrics and plots.")
        return

    m1, m2, m3, m4 = st.columns(4, gap="medium")
    with m1:
        st.markdown(
            f'<div class="metric-box"><div class="metric-label">Test Accuracy</div>'
            f'<div class="metric-value">{metrics["test_accuracy"] * 100:.2f}%</div></div>',
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f'<div class="metric-box"><div class="metric-label">Test Loss</div>'
            f'<div class="metric-value">{metrics["test_loss"]:.4f}</div></div>',
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f'<div class="metric-box"><div class="metric-label">Macro F1 Score</div>'
            f'<div class="metric-value">{metrics["macro_f1"] * 100:.2f}%</div></div>',
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            f'<div class="metric-box"><div class="metric-label">Epochs Trained</div>'
            f'<div class="metric-value">{metrics.get("epochs_completed", "N/A")}</div></div>',
            unsafe_allow_html=True,
        )

    st.caption(
        f"Model: {metrics.get('model_name', 'MobileNetV2')} • "
        f"Trained (UTC): {metrics.get('trained_at_utc', 'N/A')}"
    )

    plot_col1, plot_col2 = st.columns(2, gap="large")
    with plot_col1:
        st.markdown("#### Accuracy & Loss Curves")
        if TRAINING_HISTORY_PLOT_PATH.exists():
            st.image(str(TRAINING_HISTORY_PLOT_PATH), use_container_width=True)
        else:
            st.info("Training history plot not found at `models/training_history.png`.")

    with plot_col2:
        st.markdown("#### Confusion Matrix (Unseen Test Split)")
        if CONFUSION_MATRIX_PLOT_PATH.exists():
            st.image(str(CONFUSION_MATRIX_PLOT_PATH), use_container_width=True)
        else:
            st.info("Confusion matrix plot not found at `models/confusion_matrix.png`.")

    report = metrics.get("classification_report", {})
    if report:
        st.markdown("#### Per-Class Evaluation Metrics")
        rows = []
        for cls in metrics.get("classes", CANONICAL_CLASSES):
            cls_metrics = report.get(cls, {})
            rows.append(
                {
                    "Class": cls,
                    "Precision": f"{cls_metrics.get('precision', 0.0) * 100:.2f}%",
                    "Recall": f"{cls_metrics.get('recall', 0.0) * 100:.2f}%",
                    "F1-Score": f"{cls_metrics.get('f1-score', 0.0) * 100:.2f}%",
                    "Test Samples": int(cls_metrics.get("support", 0)),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    split_counts = metrics.get("split_counts")
    if split_counts:
        st.markdown("#### Dataset Split Distribution Used for Training")
        split_df = pd.DataFrame(split_counts).T
        split_df.index.name = "Split"
        st.dataframe(split_df, use_container_width=True)


def render_about_and_setup_tab() -> None:
    """Render About Project, PlantVillage dataset guide, and local/Colab execution instructions."""
    col1, col2 = st.columns([1.2, 1.0], gap="large")
    with col1:
        st.markdown(
            """
            <div class="agri-card">
                <h3>About AgriShield</h3>
                <p>
                    <strong>AgriShield: Early Blight Detection in Crops</strong> is a B.Tech CSE
                    deep learning and computer vision project designed to assist farmers, students,
                    and agricultural researchers in rapidly screening Tomato and Potato foliage for
                    <strong>Early Blight</strong>.
                </p>
                <p><strong>Core Technology Stack:</strong></p>
                <ul>
                    <li><strong>Frontend &amp; UX:</strong> Python + Streamlit (responsive green &amp; white theme)</li>
                    <li><strong>Deep Learning:</strong> TensorFlow / Keras with MobileNetV2 transfer learning</li>
                    <li><strong>Image Processing:</strong> Pillow (RGB &amp; EXIF normalization) + NumPy</li>
                    <li><strong>Evaluation:</strong> scikit-learn (confusion matrix, F1), Matplotlib &amp; Seaborn</li>
                </ul>
                <p style="margin-bottom:0;">
                    <strong>Zero External Dependencies at Runtime:</strong> Runs 100% locally with no
                    paid APIs, databases, login walls, or cloud hosting required.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="agri-card">
                <h3>Obtaining the PlantVillage Dataset</h3>
                <p>
                    AgriShield uses the 4 Tomato and Potato Early Blight / Healthy classes from the
                    open-access <strong>PlantVillage</strong> benchmark dataset:
                </p>
                <ol>
                    <li><strong>Automated Script (Recommended):</strong> Fetches the 4 official folders from <code>spMohanty/PlantVillage-Dataset</code> on GitHub:<br>
                    <code>python dataset_utils.py --download --split --export-samples</code></li>
                    <li><strong>Kaggle / Mendeley Manual Download:</strong> Download PlantVillage color images and copy <code>Potato___Early_blight</code>, <code>Potato___healthy</code>, <code>Tomato___Early_blight</code>, and <code>Tomato___healthy</code> into <code>dataset/raw/</code>, then run:<br>
                    <code>python dataset_utils.py --split --export-samples</code></li>
                    <li><strong>Google Colab GPU Training:</strong> Upload <code>notebooks/AgriShield_Colab_Training.ipynb</code> to Colab and extract the exported <code>models/</code> zip locally.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    split_counts = get_split_counts(DATASET_DIR)
    st.markdown("### Local Dataset Directory Status")
    if split_counts:
        st.dataframe(pd.DataFrame(split_counts).T, use_container_width=True)
    else:
        st.info("No `dataset/train`, `dataset/val`, or `dataset/test` folders detected locally yet.")


def main() -> None:
    """Application entry point."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">B.Tech CSE Project • MobileNetV2 Transfer Learning • PlantVillage</div>
            <div class="hero-title">🌱 AgriShield: Early Blight Detection in Crops</div>
            <div class="hero-subtitle">
                AI-powered foliar screening for Tomato and Potato crops. Upload a leaf photograph
                for rapid classification, confidence scoring, uncertainty alerts, and agronomic prevention guidance.
            </div>
            <div class="pill-row">
                <span class="class-pill">Potato Healthy</span>
                <span class="class-pill">Potato Early Blight</span>
                <span class="class-pill">Tomato Healthy</span>
                <span class="class-pill">Tomato Early Blight</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model, class_labels, load_err = get_cached_model_bundle(
        _file_mtime(MODEL_PATH),
        _file_mtime(CLASS_LABELS_PATH),
    )

    tab_home, tab_method, tab_perf, tab_about = st.tabs(
        [
            "🌿 Home & Leaf Diagnosis",
            "🧠 Methodology",
            "📊 Model Performance",
            "ℹ️ About & Setup Guide",
        ]
    )

    with tab_home:
        render_home_and_diagnosis(model, class_labels, load_err)
    with tab_method:
        render_methodology_tab()
    with tab_perf:
        render_performance_tab()
    with tab_about:
        render_about_and_setup_tab()

    st.markdown(
        '<div class="footer-note">AgriShield • Early Blight Detection in Crops • Built with Python, Streamlit &amp; TensorFlow/Keras</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
