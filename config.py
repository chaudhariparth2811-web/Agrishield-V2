"""Central configuration, path constants, and crop-disease taxonomy for AgriShield V2."""

from __future__ import annotations

from pathlib import Path
from typing import Any

PROJECT_ROOT: Path = Path(__file__).resolve().parent

# Dataset directories
DATASET_DIR: Path = PROJECT_ROOT / "dataset"
RAW_DATASET_DIR: Path = DATASET_DIR / "raw"
PROCESSED_DATASET_DIR: Path = DATASET_DIR / "processed"
TRAIN_DIR: Path = DATASET_DIR / "train"
VAL_DIR: Path = DATASET_DIR / "validation"
TEST_DIR: Path = DATASET_DIR / "test"
EXTERNAL_TEST_DIR: Path = DATASET_DIR / "external_test"
DATASET_REGISTRY_PATH: Path = DATASET_DIR / "dataset_registry.json"
SPLIT_MANIFEST_PATH: Path = DATASET_DIR / "split_manifest.json"
QUALITY_REPORT_PATH: Path = DATASET_DIR / "dataset_quality_report.json"

# Model directories (V1 preserved read-only; V2 holds expanded models)
MODELS_DIR: Path = PROJECT_ROOT / "models"
V1_MODELS_DIR: Path = MODELS_DIR / "v1"
V2_MODELS_DIR: Path = MODELS_DIR / "v2"
V2_CHECKPOINTS_DIR: Path = V2_MODELS_DIR / "checkpoints"
MODEL_REGISTRY_PATH: Path = MODELS_DIR / "model_registry.json"

# V1 artifact paths
V1_MODEL_PATH: Path = V1_MODELS_DIR / "agrishield_mobilenetv2.keras"
V1_CLASS_LABELS_PATH: Path = V1_MODELS_DIR / "class_labels.json"
V1_METRICS_PATH: Path = V1_MODELS_DIR / "metrics.json"
V1_TRAINING_HISTORY_PLOT_PATH: Path = V1_MODELS_DIR / "training_history.png"
V1_CONFUSION_MATRIX_PLOT_PATH: Path = V1_MODELS_DIR / "confusion_matrix.png"

# V2 artifact paths
V2_MODEL_PATH: Path = V2_MODELS_DIR / "agrishield_v2_model.keras"
V2_CLASS_LABELS_PATH: Path = V2_MODELS_DIR / "class_labels.json"
V2_METRICS_PATH: Path = V2_MODELS_DIR / "metrics.json"
V2_CLASSIFICATION_REPORT_PATH: Path = V2_MODELS_DIR / "classification_report.json"
V2_MODEL_METADATA_PATH: Path = V2_MODELS_DIR / "model_metadata.json"
V2_TRAINING_HISTORY_PLOT_PATH: Path = V2_MODELS_DIR / "training_history.png"
V2_CONFUSION_MATRIX_PLOT_PATH: Path = V2_MODELS_DIR / "confusion_matrix.png"
V2_BENCHMARK_RESULTS_PATH: Path = V2_MODELS_DIR / "architecture_comparison.json"

# Active default model pointers (V2 primary)
MODEL_PATH: Path = V2_MODEL_PATH
CLASS_LABELS_PATH: Path = V2_CLASS_LABELS_PATH
METRICS_PATH: Path = V2_METRICS_PATH
TRAINING_HISTORY_PLOT_PATH: Path = V2_TRAINING_HISTORY_PLOT_PATH
CONFUSION_MATRIX_PLOT_PATH: Path = V2_CONFUSION_MATRIX_PLOT_PATH

# Supporting directories
ASSETS_DIR: Path = PROJECT_ROOT / "assets"
SAMPLES_DIR: Path = ASSETS_DIR / "samples"
KNOWLEDGE_BASE_DIR: Path = PROJECT_ROOT / "knowledge_base"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
DOCS_DIR: Path = PROJECT_ROOT / "documentation"
BACKUPS_DIR: Path = PROJECT_ROOT / "backups"

# Image & reproducibility constants
IMAGE_SIZE: tuple[int, int] = (224, 224)
IMAGE_CHANNELS: int = 3
RANDOM_SEED: int = 42
ALLOWED_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png")
MAX_UPLOAD_FILE_BYTES: int = 15 * 1024 * 1024  # 15 MB safety limit
MIN_IMAGE_DIMENSION: int = 64

# Dataset split ratios
TRAIN_SPLIT_RATIO: float = 0.70
VAL_SPLIT_RATIO: float = 0.15
TEST_SPLIT_RATIO: float = 0.15

# Inference uncertainty & OOD rejection thresholds
CONFIDENCE_HIGH_THRESHOLD: float = 0.80
CONFIDENCE_UNCERTAIN_THRESHOLD: float = 0.55
CONFIDENCE_MARGIN_THRESHOLD: float = 0.12
OOD_ENTROPY_THRESHOLD: float = 2.40  # High normalized Shannon entropy across 40+ classes indicates diffuse OOD
MIN_GREEN_Foliage_RATIO: float = 0.04  # Minimum green/chlorophyll/yellow-brown plant pixel fraction

REJECTED_IMAGE_WARNING: str = (
    "The uploaded image could not be reliably classified. Please upload a clear "
    "photograph of a supported crop leaf or consult an agricultural expert."
)

# Version 1.0 canonical classes (4-class prototype)
V1_CANONICAL_CLASSES: list[str] = [
    "Potato Early Blight",
    "Potato Healthy",
    "Tomato Early Blight",
    "Tomato Healthy",
]

# Version 2.0 full multi-crop canonical classes (alphabetical order matches Keras directory sorting)
V2_CANONICAL_CLASSES: list[str] = sorted([
    # Apple (4)
    "Apple Scab",
    "Apple Black Rot",
    "Apple Cedar Apple Rust",
    "Apple Healthy",
    # Banana (2)
    "Banana Healthy",
    "Banana Sigatoka",
    # Cotton (3)
    "Cotton Bacterial Blight",
    "Cotton Healthy",
    "Cotton Leaf Curl Disease",
    # Grape (4)
    "Grape Black Rot",
    "Grape Esca",
    "Grape Healthy",
    "Grape Leaf Blight",
    # Maize (4)
    "Maize Common Rust",
    "Maize Gray Leaf Spot",
    "Maize Healthy",
    "Maize Northern Leaf Blight",
    # Pepper (2)
    "Pepper Bacterial Spot",
    "Pepper Healthy",
    # Potato (3)
    "Potato Early Blight",
    "Potato Healthy",
    "Potato Late Blight",
    # Rice (4)
    "Rice Bacterial Leaf Blight",
    "Rice Brown Spot",
    "Rice Healthy",
    "Rice Leaf Blast",
    # Soybean (3)
    "Soybean Bacterial Blight",
    "Soybean Healthy",
    "Soybean Rust",
    # Sugarcane (4)
    "Sugarcane Healthy",
    "Sugarcane Mosaic Disease",
    "Sugarcane Red Rot",
    "Sugarcane Rust",
    # Tomato (10)
    "Tomato Bacterial Spot",
    "Tomato Early Blight",
    "Tomato Healthy",
    "Tomato Late Blight",
    "Tomato Leaf Mold",
    "Tomato Mosaic Virus",
    "Tomato Septoria Leaf Spot",
    "Tomato Spider Mite Damage",
    "Tomato Target Spot",
    "Tomato Yellow Leaf Curl Virus",
    # Wheat (3)
    "Wheat Brown Rust",
    "Wheat Healthy",
    "Wheat Yellow Rust",
])

# Backward-compatible alias (defaults to V1 list only if explicitly requested; V2 uses V2_CANONICAL_CLASSES)
CANONICAL_CLASSES: list[str] = list(V1_CANONICAL_CLASSES)

# Crop-to-classes mapping for UI crop selector and crop-wise evaluation
CROP_CLASSES_MAP: dict[str, list[str]] = {}
for _cls in V2_CANONICAL_CLASSES:
    _crop = _cls.split(" ", 1)[0]
    CROP_CLASSES_MAP.setdefault(_crop, []).append(_cls)

SUPPORTED_CROPS: list[str] = sorted(CROP_CLASSES_MAP.keys())

# Status registry distinguishing supported vs consolidated/limited/excluded categories
CATEGORY_STATUS_NOTES: dict[str, dict[str, str]] = {
    "Banana Black Sigatoka": {
        "status": "consolidated",
        "mapped_to": "Banana Sigatoka",
        "reason": (
            "Public field datasets (BananaLSD / Mendeley 10.17632/rjykr62kdh.1) label Sigatoka leaf spot "
            "collectively; macroscopic single-leaf RGB images cannot reliably separate Black vs Yellow "
            "Sigatoka without microscopic conidiophore inspection."
        ),
    },
    "Banana Yellow Sigatoka": {
        "status": "consolidated",
        "mapped_to": "Banana Sigatoka",
        "reason": (
            "Consolidated with Banana Sigatoka due to visual overlap in field smartphone images and dataset "
            "labeling granularity; field confirmation by a banana pathologist is recommended."
        ),
    },
    "Sugarcane Red Rot": {
        "status": "supported_with_limitation",
        "mapped_to": "Sugarcane Red Rot",
        "reason": (
            "Model evaluates midrib and leaf blade symptoms from the Mendeley Sugarcane Leaf Disease dataset. "
            "Definitive field diagnosis of Red Rot requires splitting the cane stalk longitudinally to inspect "
            "reddened internal pith with white cross-bands."
        ),
    },
}

# PlantVillage & external dataset folder normalization map
RAW_FOLDER_TO_CANONICAL: dict[str, str] = {
    # PlantVillage Apple
    "Apple___Apple_scab": "Apple Scab",
    "Apple___Black_rot": "Apple Black Rot",
    "Apple___Cedar_apple_rust": "Apple Cedar Apple Rust",
    "Apple___healthy": "Apple Healthy",
    # PlantVillage Grape
    "Grape___Black_rot": "Grape Black Rot",
    "Grape___Esca_(Black_Measles)": "Grape Esca",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "Grape Leaf Blight",
    "Grape___healthy": "Grape Healthy",
    # PlantVillage Maize (Corn)
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "Maize Gray Leaf Spot",
    "Corn_(maize)___Common_rust_": "Maize Common Rust",
    "Corn_(maize)___Northern_Leaf_Blight": "Maize Northern Leaf Blight",
    "Corn_(maize)___healthy": "Maize Healthy",
    # PlantVillage Pepper
    "Pepper,_bell___Bacterial_spot": "Pepper Bacterial Spot",
    "Pepper,_bell___healthy": "Pepper Healthy",
    # PlantVillage Potato
    "Potato___Early_blight": "Potato Early Blight",
    "Potato___Late_blight": "Potato Late Blight",
    "Potato___healthy": "Potato Healthy",
    # PlantVillage Soybean
    "Soybean___healthy": "Soybean Healthy",
    # PlantVillage Tomato
    "Tomato___Bacterial_spot": "Tomato Bacterial Spot",
    "Tomato___Early_blight": "Tomato Early Blight",
    "Tomato___Late_blight": "Tomato Late Blight",
    "Tomato___Leaf_Mold": "Tomato Leaf Mold",
    "Tomato___Septoria_leaf_spot": "Tomato Septoria Leaf Spot",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Tomato Spider Mite Damage",
    "Tomato___Target_Spot": "Tomato Target Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Tomato Yellow Leaf Curl Virus",
    "Tomato___Tomato_mosaic_virus": "Tomato Mosaic Virus",
    "Tomato___healthy": "Tomato Healthy",
    # Cotton (SAR-CLD-2024)
    "Bacterial Blight": "Cotton Bacterial Blight",
    "Curl Virus": "Cotton Leaf Curl Disease",
    "Healthy Leaf": "Cotton Healthy",
    "Cotton_Bacterial_Blight": "Cotton Bacterial Blight",
    "Cotton_Curl_Virus": "Cotton Leaf Curl Disease",
    "Cotton_Healthy": "Cotton Healthy",
    # Rice
    "Bacterial leaf blight": "Rice Bacterial Leaf Blight",
    "Bacterialblight": "Rice Bacterial Leaf Blight",
    "Brown spot": "Rice Brown Spot",
    "Brownspot": "Rice Brown Spot",
    "Leaf Blast": "Rice Leaf Blast",
    "Rice Blast": "Rice Leaf Blast",
    "Blast": "Rice Leaf Blast",
    "Rice_Healthy": "Rice Healthy",
    # Sugarcane (Daphal & Koli 2022)
    "RedRot": "Sugarcane Red Rot",
    "Redrot": "Sugarcane Red Rot",
    "Red Rot": "Sugarcane Red Rot",
    "Rust": "Sugarcane Rust",
    "Mosaic": "Sugarcane Mosaic Disease",
    "Sugarcane_Healthy": "Sugarcane Healthy",
    # Banana
    "Banana_Healthy": "Banana Healthy",
    "segatoka": "Banana Sigatoka",
    "Sigatoka": "Banana Sigatoka",
    # Soybean multi-class (Mendeley 6fhphxg297)
    "Soybean_Bacterial_Blight": "Soybean Bacterial Blight",
    "Soybean_Rust": "Soybean Rust",
    "Soybean_Healthy": "Soybean Healthy",
    # Wheat
    "Wheat_Healthy": "Wheat Healthy",
    "Wheat_Yellow_Rust": "Wheat Yellow Rust",
    "Wheat_Brown_Rust": "Wheat Brown Rust",
    "stripe_rust": "Wheat Yellow Rust",
}

CANONICAL_TO_PLANTVILLAGE: dict[str, str] = {
    "Potato Early Blight": "Potato___Early_blight",
    "Potato Healthy": "Potato___healthy",
    "Tomato Early Blight": "Tomato___Early_blight",
    "Tomato Healthy": "Tomato___healthy",
}

# Build lowercase lookup across all V2 classes
_LOWER_CANONICAL_LOOKUP: dict[str, str] = {c.lower(): c for c in V2_CANONICAL_CLASSES}
_LOWER_RAW_LOOKUP: dict[str, str] = {k.lower(): v for k, v in RAW_FOLDER_TO_CANONICAL.items()}


def normalize_class_name(folder_or_label: str, valid_classes: list[str] | None = None) -> str | None:
    """Resolve a dataset folder name or label variant to a canonical AgriShield class name."""
    if not folder_or_label:
        return None
    raw = folder_or_label.strip()
    allowed = set(valid_classes) if valid_classes is not None else set(V2_CANONICAL_CLASSES)

    candidate: str | None = None
    if raw in RAW_FOLDER_TO_CANONICAL:
        candidate = RAW_FOLDER_TO_CANONICAL[raw]
    elif raw.lower() in _LOWER_RAW_LOOKUP:
        candidate = _LOWER_RAW_LOOKUP[raw.lower()]
    elif raw in allowed:
        candidate = raw
    elif raw.lower() in _LOWER_CANONICAL_LOOKUP:
        candidate = _LOWER_CANONICAL_LOOKUP[raw.lower()]
    else:
        cleaned = " ".join(raw.replace("___", " ").replace("_", " ").split()).lower()
        candidate = _LOWER_CANONICAL_LOOKUP.get(cleaned)

    if candidate and candidate in allowed:
        return candidate
    return None


def get_crop_from_label(class_label: str) -> str:
    """Return the crop name for a canonical class label."""
    if not class_label or class_label == "Unknown":
        return "Unknown"
    return class_label.split(" ", 1)[0]


def get_active_v2_classes(labels_path: Path = V2_CLASS_LABELS_PATH) -> list[str]:
    """Return the trained V2 class list if available on disk, otherwise V2_CANONICAL_CLASSES."""
    import json

    if labels_path.exists():
        try:
            data = json.loads(labels_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("classes"), list) and data["classes"]:
                return [str(c) for c in data["classes"]]
        except Exception:
            pass
    return list(V2_CANONICAL_CLASSES)
