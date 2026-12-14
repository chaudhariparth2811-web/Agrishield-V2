"""Central configuration and path constants for AgriShield."""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent

DATASET_DIR: Path = PROJECT_ROOT / "dataset"
RAW_DATASET_DIR: Path = DATASET_DIR / "raw"
TRAIN_DIR: Path = DATASET_DIR / "train"
VAL_DIR: Path = DATASET_DIR / "val"
TEST_DIR: Path = DATASET_DIR / "test"

MODELS_DIR: Path = PROJECT_ROOT / "models"
MODEL_PATH: Path = MODELS_DIR / "agrishield_mobilenetv2.keras"
CLASS_LABELS_PATH: Path = MODELS_DIR / "class_labels.json"
METRICS_PATH: Path = MODELS_DIR / "metrics.json"
TRAINING_HISTORY_PLOT_PATH: Path = MODELS_DIR / "training_history.png"
CONFUSION_MATRIX_PLOT_PATH: Path = MODELS_DIR / "confusion_matrix.png"

ASSETS_DIR: Path = PROJECT_ROOT / "assets"
SAMPLES_DIR: Path = ASSETS_DIR / "samples"

IMAGE_SIZE: tuple[int, int] = (224, 224)
IMAGE_CHANNELS: int = 3
RANDOM_SEED: int = 42

# Alphabetical order aligns with Keras image_dataset_from_directory sorting.
CANONICAL_CLASSES: list[str] = [
    "Potato Early Blight",
    "Potato Healthy",
    "Tomato Early Blight",
    "Tomato Healthy",
]

# Maps PlantVillage directory names (and common variants) to canonical labels.
PLANTVILLAGE_FOLDER_MAP: dict[str, str] = {
    "Potato___Early_blight": "Potato Early Blight",
    "Potato___healthy": "Potato Healthy",
    "Tomato___Early_blight": "Tomato Early Blight",
    "Tomato___healthy": "Tomato Healthy",
    "Potato Early Blight": "Potato Early Blight",
    "Potato Healthy": "Potato Healthy",
    "Tomato Early Blight": "Tomato Early Blight",
    "Tomato Healthy": "Tomato Healthy",
}

CANONICAL_TO_PLANTVILLAGE: dict[str, str] = {
    "Potato Early Blight": "Potato___Early_blight",
    "Potato Healthy": "Potato___healthy",
    "Tomato Early Blight": "Tomato___Early_blight",
    "Tomato Healthy": "Tomato___healthy",
}

ALLOWED_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png")

# Confidence and uncertainty thresholds for inference reporting.
CONFIDENCE_HIGH_THRESHOLD: float = 0.80
CONFIDENCE_UNCERTAIN_THRESHOLD: float = 0.60
CONFIDENCE_MARGIN_THRESHOLD: float = 0.15

# Default dataset split ratios.
TRAIN_SPLIT_RATIO: float = 0.70
VAL_SPLIT_RATIO: float = 0.15
TEST_SPLIT_RATIO: float = 0.15


def normalize_class_name(folder_or_label: str) -> str | None:
    """Resolve a PlantVillage folder name or label variant to a canonical class name."""
    if folder_or_label in PLANTVILLAGE_FOLDER_MAP:
        return PLANTVILLAGE_FOLDER_MAP[folder_or_label]

    cleaned = folder_or_label.strip().replace("___", " ").replace("_", " ").lower()
    for canonical in CANONICAL_CLASSES:
        if cleaned == canonical.lower():
            return canonical
    return None
