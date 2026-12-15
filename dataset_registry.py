"""Dataset provenance registry, disk-space checks, and resumable downloads for AgriShield V2."""

from __future__ import annotations

import json
import shutil
import subprocess
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from config import DATASET_REGISTRY_PATH, RAW_DATASET_DIR


@dataclass
class DatasetRegistryEntry:
    """Metadata and provenance record for an agricultural dataset source."""

    dataset_id: str
    dataset_name: str
    source_url: str
    doi: str
    license: str
    supported_crops: list[str]
    supported_diseases: list[str]
    number_of_images: int
    image_quality: str
    dataset_limitations: str
    download_date: str = ""
    local_path: str = ""
    status: str = "registered"
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


DEFAULT_DATASET_SOURCES: list[dict[str, Any]] = [
    {
        "dataset_id": "plantvillage",
        "dataset_name": "PlantVillage Leaf Disease Dataset (Color + Leaf Map)",
        "source_url": "https://huggingface.co/datasets/mohanty/PlantVillage",
        "doi": "10.48550/arXiv.1511.08060",
        "license": "CC0-1.0 / Public Domain (spMohanty/PlantVillage-Dataset)",
        "supported_crops": ["Apple", "Grape", "Maize", "Pepper", "Potato", "Soybean", "Tomato"],
        "supported_diseases": [
            "Apple Scab", "Apple Black Rot", "Apple Cedar Apple Rust", "Apple Healthy",
            "Grape Black Rot", "Grape Esca", "Grape Leaf Blight", "Grape Healthy",
            "Maize Common Rust", "Maize Gray Leaf Spot", "Maize Northern Leaf Blight", "Maize Healthy",
            "Pepper Bacterial Spot", "Pepper Healthy",
            "Potato Early Blight", "Potato Late Blight", "Potato Healthy",
            "Soybean Healthy",
            "Tomato Bacterial Spot", "Tomato Early Blight", "Tomato Healthy",
            "Tomato Late Blight", "Tomato Leaf Mold", "Tomato Mosaic Virus",
            "Tomato Septoria Leaf Spot", "Tomato Spider Mite Damage",
            "Tomato Target Spot", "Tomato Yellow Leaf Curl Virus",
        ],
        "number_of_images": 0,
        "image_quality": "256x256 standardized laboratory studio photographs on uniform gray/tan backgrounds.",
        "dataset_limitations": (
            "Captured in controlled studio conditions with detached single leaves; real-world field lighting, "
            "cluttered soil/canopy backgrounds, and overlapping leaves can reduce generalization. "
            "Includes official leaf-map.json grouping to prevent same-leaf leakage across splits."
        ),
    },
    {
        "dataset_id": "cotton_sar_cld_2024",
        "dataset_name": "SAR-CLD-2024: Cotton Leaf Disease Dataset (Original Un-Augmented)",
        "source_url": "https://data.mendeley.com/datasets/b3jy2p6k8w/2",
        "doi": "10.17632/b3jy2p6k8w.2",
        "license": "CC BY 4.0",
        "supported_crops": ["Cotton"],
        "supported_diseases": ["Cotton Healthy", "Cotton Bacterial Blight", "Cotton Leaf Curl Disease"],
        "number_of_images": 0,
        "image_quality": "Field-captured smartphone RGB photographs in natural agricultural lighting.",
        "dataset_limitations": (
            "Only Original Dataset.zip is used (Augmented Dataset.zip excluded to avoid split leakage). "
            "Cotton Leaf Curl viral severity overlaps visually with nutrient/jassid stress in late stages."
        ),
    },
    {
        "dataset_id": "rice_disease_bangladesh_agml",
        "dataset_name": "Rice Disease Classification Bangladesh (AgML Raw Split)",
        "source_url": "https://huggingface.co/datasets/Project-AgML/rice_disease_classification_bangladesh",
        "doi": "AgML/rice_disease_classification_bangladesh",
        "license": "CC BY 4.0",
        "supported_crops": ["Rice"],
        "supported_diseases": ["Rice Healthy", "Rice Leaf Blast"],
        "number_of_images": 0,
        "image_quality": "High-resolution RGB field photographs (raw config only, augmented excluded).",
        "dataset_limitations": "Collected primarily in Bangladesh paddy fields; regional cultivar coloration varies.",
    },
    {
        "dataset_id": "rice_leaf_india_agml",
        "dataset_name": "Rice Leaf Disease Classification 2 / Sethy Field Dataset",
        "source_url": "https://huggingface.co/datasets/Project-AgML/rice_leaf_disease_classification_2",
        "doi": "AgML/rice_leaf_disease_classification_2",
        "license": "CC BY 4.0",
        "supported_crops": ["Rice"],
        "supported_diseases": ["Rice Bacterial Leaf Blight", "Rice Brown Spot", "Rice Leaf Blast"],
        "number_of_images": 0,
        "image_quality": "Natural agricultural field RGB images of rice leaves across 3 disease classes.",
        "dataset_limitations": "Early-stage Brown Spot and narrow leaf lesions may overlap visually with Blast.",
    },
    {
        "dataset_id": "sugarcane_daphal_2022",
        "dataset_name": "Sugarcane Leaf Disease Dataset (Daphal & Koli, 2022)",
        "source_url": "https://data.mendeley.com/datasets/9424skmnrk/1",
        "doi": "10.17632/9424skmnrk.1",
        "license": "CC BY 4.0",
        "supported_crops": ["Sugarcane"],
        "supported_diseases": [
            "Sugarcane Healthy", "Sugarcane Red Rot", "Sugarcane Rust", "Sugarcane Mosaic Disease"
        ],
        "number_of_images": 0,
        "image_quality": "Smartphone RGB photographs captured in Maharashtra, India fields under natural light.",
        "dataset_limitations": (
            "Red Rot diagnosis from leaf/midrib photographs alone is preliminary; definitive field "
            "confirmation requires splitting the sugarcane stalk to inspect internal red pith and white bands."
        ),
    },
    {
        "dataset_id": "banana_agml",
        "dataset_name": "Banana Leaf Disease Images (Genet et al. / AgML)",
        "source_url": "https://huggingface.co/datasets/Project-AgML/banana_leaf_disease_classification",
        "doi": "10.17632/rjykr62kdh.1",
        "license": "CC BY 4.0",
        "supported_crops": ["Banana"],
        "supported_diseases": ["Banana Healthy", "Banana Sigatoka"],
        "number_of_images": 0,
        "image_quality": "Field RGB photographs of banana leaves with Healthy and Sigatoka categories.",
        "dataset_limitations": (
            "Dataset labels Sigatoka collectively; Black Sigatoka (Pseudocercospora fijiensis) and "
            "Yellow Sigatoka (Pseudocercospora musae) are consolidated into 'Banana Sigatoka' because "
            "macroscopic single-leaf RGB separation without microscopic examination is unreliable."
        ),
    },
    {
        "dataset_id": "soybean_multiclass_mendeley",
        "dataset_name": "Multi-Class Soybean Leaf Disease Dataset (Thorwat et al.)",
        "source_url": "https://data.mendeley.com/datasets/6fhphxg297/2",
        "doi": "10.17632/6fhphxg297.2",
        "license": "CC BY 4.0",
        "supported_crops": ["Soybean"],
        "supported_diseases": ["Soybean Healthy", "Soybean Bacterial Blight", "Soybean Rust"],
        "number_of_images": 0,
        "image_quality": "High-resolution real-time field RGB photographs of soybean leaves.",
        "dataset_limitations": (
            "Field subset contains ~97-99 raw images per disease class (supplemented for Soybean Healthy "
            "by PlantVillage); early rust pustules may require underside leaf magnification."
        ),
    },
    {
        "dataset_id": "wheat_ethiopia_agml",
        "dataset_name": "Bread Wheat Leaf Disease Dataset (Ethiopia Stripe Rust & Healthy)",
        "source_url": "https://huggingface.co/datasets/InriaXagriscienceFM/bread_wheat_wheat_leaf_ethiopia_stripe_rust_classification",
        "doi": "10.17632/wgd66f8n6h.1",
        "license": "CC BY 4.0",
        "supported_crops": ["Wheat"],
        "supported_diseases": ["Wheat Healthy", "Wheat Yellow Rust"],
        "number_of_images": 0,
        "image_quality": "High-resolution natural field RGB images of bread wheat leaves.",
        "dataset_limitations": "Moderate sample count (~100-200 images per class); natural field clutter present.",
    },
    {
        "dataset_id": "wheat_leaf_rust_iari",
        "dataset_name": "Wheat Nitrogen Deficiency and Leaf Rust Dataset (IARI)",
        "source_url": "https://data.mendeley.com/datasets/th422bg4yd/1",
        "doi": "10.17632/th422bg4yd.1",
        "license": "CC BY 4.0",
        "supported_crops": ["Wheat"],
        "supported_diseases": ["Wheat Healthy", "Wheat Brown Rust"],
        "number_of_images": 0,
        "image_quality": "Controlled field RGB camera (Sony IMX363) images from IARI Rabi 2019-20 trials.",
        "dataset_limitations": "Only control (healthy) and leaf/brown rust categories used; nitrogen-deficiency class excluded.",
    },
    {
        "dataset_id": "plantdoc_external_test",
        "dataset_name": "PlantDoc Real-World Field Test Dataset",
        "source_url": "https://github.com/pratikkayal/PlantDoc-Dataset",
        "doi": "10.1145/3371158.3371196",
        "license": "CC BY 4.0",
        "supported_crops": ["Apple", "Grape", "Maize", "Pepper", "Potato", "Soybean", "Tomato"],
        "supported_diseases": ["External real-world validation across overlapping PlantVillage classes"],
        "number_of_images": 0,
        "image_quality": "In-the-wild internet/field photographs with varied lighting, angles, and backgrounds.",
        "dataset_limitations": "Used strictly as an isolated external test set (never used in training or validation).",
    },
]


def check_disk_space_gb(target_path: Path = RAW_DATASET_DIR) -> float:
    """Return available free disk space in GB for the volume containing target_path."""
    probe = target_path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return round(usage.free / (1024 ** 3), 2)


def ensure_min_disk_space(min_gb: float = 5.0, target_path: Path = RAW_DATASET_DIR) -> float:
    """Verify at least min_gb free disk space exists before downloading datasets."""
    free_gb = check_disk_space_gb(target_path)
    if free_gb < min_gb:
        raise OSError(
            f"Insufficient disk space at '{target_path}': {free_gb:.2f} GB free, "
            f"requires at least {min_gb:.2f} GB."
        )
    return free_gb


def download_file_resumable(
    url: str,
    dest_path: Path,
    timeout: int = 60,
    chunk_size: int = 1024 * 1024,
    headers: dict[str, str] | None = None,
    max_retries: int = 8,
) -> Path:
    """Download a file with HTTP Range resume support and automatic retries on transient drops."""
    import time

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return dest_path

    part_path = dest_path.with_suffix(dest_path.suffix + ".part")

    for attempt in range(1, max_retries + 1):
        req_headers = {"User-Agent": "AgriShield-V2-DatasetFetcher/1.0"}
        if headers:
            req_headers.update(headers)

        existing_bytes = part_path.stat().st_size if part_path.exists() else 0
        if existing_bytes > 0:
            req_headers["Range"] = f"bytes={existing_bytes}-"

        try:
            with requests.get(url, headers=req_headers, stream=True, timeout=(15, timeout)) as resp:
                if resp.status_code == 416:
                    for _ in range(10):
                        try:
                            part_path.replace(dest_path)
                            return dest_path
                        except PermissionError:
                            time.sleep(0.5)
                    part_path.replace(dest_path)
                    return dest_path
                resp.raise_for_status()

                mode = "ab" if (resp.status_code == 206 and existing_bytes > 0) else "wb"
                with part_path.open(mode) as fh:
                    for chunk in resp.iter_content(chunk_size=chunk_size):
                        if chunk:
                            fh.write(chunk)
                            fh.flush()
            for _ in range(15):
                try:
                    if part_path.exists():
                        part_path.replace(dest_path)
                    if dest_path.exists():
                        return dest_path
                except PermissionError:
                    time.sleep(1.0)
            if part_path.exists():
                shutil.copyfile(part_path, dest_path)
                try:
                    part_path.unlink(missing_ok=True)
                except PermissionError:
                    pass
            return dest_path
        except (requests.exceptions.RequestException, ConnectionError, TimeoutError, PermissionError) as exc:
            if attempt >= max_retries:
                raise
            wait_s = min(30, 2 ** min(attempt, 4))
            print(f"[Retry {attempt}/{max_retries}] Download interrupted for {dest_path.name}: {exc}. Resuming in {wait_s}s...", flush=True)
            time.sleep(wait_s)

    return dest_path


def extract_archive(archive_path: Path, extract_dir: Path) -> Path:
    """Extract .zip, .rar, or .7z archives using zipfile or Windows bsdtar."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    suffix = archive_path.suffix.lower()
    if suffix == ".zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(extract_dir)
        return extract_dir

    # Use system bsdtar (supports .rar, .7z, .tar.*)
    res = subprocess.run(
        ["tar", "-xf", str(archive_path), "-C", str(extract_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Failed to extract archive '{archive_path.name}' with tar: {res.stderr.strip()}"
        )
    return extract_dir


def load_dataset_registry(registry_path: Path = DATASET_REGISTRY_PATH) -> list[dict[str, Any]]:
    """Load dataset_registry.json if present, else initialize default registry entries."""
    if registry_path.exists():
        try:
            data = json.loads(registry_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("datasets"), list):
                return data["datasets"]
            if isinstance(data, list):
                return data
        except (json.JSONDecodeError, OSError):
            pass
    return [asdict(DatasetRegistryEntry(**item)) for item in DEFAULT_DATASET_SOURCES]


def save_dataset_registry(
    entries: list[dict[str, Any]],
    registry_path: Path = DATASET_REGISTRY_PATH,
) -> Path:
    """Persist dataset registry JSON with summary counts and timestamp."""
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "2.0",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_datasets": len(entries),
        "total_registered_images": sum(int(e.get("number_of_images", 0)) for e in entries),
        "datasets": entries,
    }
    registry_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return registry_path


def upsert_registry_entry(
    dataset_id: str,
    updates: dict[str, Any],
    registry_path: Path = DATASET_REGISTRY_PATH,
) -> list[dict[str, Any]]:
    """Update or insert a dataset registry record and persist to disk."""
    entries = load_dataset_registry(registry_path)
    found = False
    for entry in entries:
        if entry.get("dataset_id") == dataset_id:
            entry.update(updates)
            found = True
            break
    if not found:
        entries.append({"dataset_id": dataset_id, **updates})
    save_dataset_registry(entries, registry_path)
    return entries
