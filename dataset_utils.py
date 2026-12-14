"""Dataset acquisition, validation, and stratified train/val/test splitting utilities."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError
import requests

from config import (
    ALLOWED_IMAGE_EXTENSIONS,
    CANONICAL_CLASSES,
    CANONICAL_TO_PLANTVILLAGE,
    DATASET_DIR,
    RANDOM_SEED,
    RAW_DATASET_DIR,
    SAMPLES_DIR,
    TEST_DIR,
    TEST_SPLIT_RATIO,
    TRAIN_DIR,
    TRAIN_SPLIT_RATIO,
    VAL_DIR,
    VAL_SPLIT_RATIO,
    normalize_class_name,
)

GITHUB_REPO = "spMohanty/PlantVillage-Dataset"
GITHUB_CONTENTS_URL = f"https://api.github.com/repos/{GITHUB_REPO}/contents/raw/color"
GITHUB_TREE_URL = f"https://api.github.com/repos/{GITHUB_REPO}/git/trees"
RAW_GITHUB_BASE = f"https://raw.githubusercontent.com/{GITHUB_REPO}/master/raw/color"


def is_valid_image_file(path: Path) -> bool:
    """Return True if path has an allowed extension and can be decoded by Pillow."""
    if not path.is_file() or path.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
        return False
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def discover_class_images(source_dir: Path) -> dict[str, list[Path]]:
    """Scan source_dir for the 4 canonical crop/disease folders and collect valid images."""
    if not source_dir.exists():
        raise FileNotFoundError(f"Source dataset directory does not exist: {source_dir}")

    collected: dict[str, list[Path]] = {label: [] for label in CANONICAL_CLASSES}
    for subdir in sorted(source_dir.iterdir()):
        if not subdir.is_dir():
            continue
        canonical = normalize_class_name(subdir.name)
        if canonical is None:
            continue
        for file_path in sorted(subdir.rglob("*")):
            if is_valid_image_file(file_path):
                collected[canonical].append(file_path)
    return collected


def split_dataset(
    source_dir: Path = RAW_DATASET_DIR,
    output_dir: Path = DATASET_DIR,
    train_ratio: float = TRAIN_SPLIT_RATIO,
    val_ratio: float = VAL_SPLIT_RATIO,
    test_ratio: float = TEST_SPLIT_RATIO,
    seed: int = RANDOM_SEED,
    clear_existing: bool = True,
) -> dict[str, dict[str, int]]:
    """Create deterministic stratified train/val/test directories from raw class folders."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.4f}")

    class_images = discover_class_images(source_dir)
    empty_classes = [cls for cls, paths in class_images.items() if len(paths) < 3]
    if empty_classes:
        raise ValueError(
            "Insufficient images for stratified 3-way split in classes: "
            + ", ".join(f"{cls} ({len(class_images[cls])} found)" for cls in empty_classes)
        )

    split_dirs = {
        "train": output_dir / "train",
        "val": output_dir / "val",
        "test": output_dir / "test",
    }

    if clear_existing:
        for split_path in split_dirs.values():
            if split_path.exists():
                shutil.rmtree(split_path)

    for split_path in split_dirs.values():
        for cls in CANONICAL_CLASSES:
            (split_path / cls).mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    summary: dict[str, dict[str, int]] = {"train": {}, "val": {}, "test": {}}

    for cls in CANONICAL_CLASSES:
        files = list(class_images[cls])
        rng.shuffle(files)
        n_total = len(files)

        n_train = max(1, int(round(n_total * train_ratio)))
        n_val = max(1, int(round(n_total * val_ratio)))
        # Ensure at least 1 test image remains even on small fixture sets.
        if n_train + n_val >= n_total:
            n_train = max(1, n_total - 2)
            n_val = 1

        assignments = {
            "train": files[:n_train],
            "val": files[n_train : n_train + n_val],
            "test": files[n_train + n_val :],
        }

        for split_name, split_files in assignments.items():
            dest_dir = split_dirs[split_name] / cls
            for src_path in split_files:
                shutil.copy2(src_path, dest_dir / src_path.name)
            summary[split_name][cls] = len(split_files)

    return summary


def get_split_counts(dataset_dir: Path = DATASET_DIR) -> dict[str, dict[str, int]]:
    """Return image counts per split and canonical class if train/val/test exist."""
    counts: dict[str, dict[str, int]] = {}
    for split_name in ("train", "val", "test"):
        split_path = dataset_dir / split_name
        if not split_path.exists():
            continue
        split_counts: dict[str, int] = {}
        for cls in CANONICAL_CLASSES:
            cls_dir = split_path / cls
            if cls_dir.exists():
                split_counts[cls] = sum(
                    1
                    for p in cls_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
                )
            else:
                split_counts[cls] = 0
        counts[split_name] = split_counts
    return counts


def has_prepared_splits(dataset_dir: Path = DATASET_DIR) -> bool:
    """Return True if train, val, and test splits each contain at least one image per class."""
    counts = get_split_counts(dataset_dir)
    if set(counts.keys()) != {"train", "val", "test"}:
        return False
    return all(
        counts[split].get(cls, 0) > 0
        for split in ("train", "val", "test")
        for cls in CANONICAL_CLASSES
    )


def export_demo_samples(
    test_dir: Path = TEST_DIR,
    samples_dir: Path = SAMPLES_DIR,
    per_class: int = 2,
    seed: int = RANDOM_SEED,
) -> list[dict[str, str]]:
    """Copy a small number of held-out test images to assets/samples/ for app demos."""
    if not test_dir.exists():
        return []

    samples_dir.mkdir(parents=True, exist_ok=True)
    for existing in samples_dir.iterdir():
        if existing.is_file() and (
            existing.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS or existing.name == "manifest.json"
        ):
            existing.unlink()

    rng = random.Random(seed)
    manifest: list[dict[str, str]] = []

    for cls in CANONICAL_CLASSES:
        cls_dir = test_dir / cls
        if not cls_dir.exists():
            continue
        candidates = sorted(
            p for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
        )
        if not candidates:
            continue
        rng.shuffle(candidates)
        selected = candidates[:per_class]
        slug = cls.lower().replace(" ", "_")
        for idx, src in enumerate(selected, start=1):
            dest_name = f"{slug}_sample_{idx}{src.suffix.lower()}"
            dest_path = samples_dir / dest_name
            shutil.copy2(src, dest_path)
            manifest.append(
                {
                    "filename": dest_name,
                    "true_label": cls,
                    "source": "PlantVillage held-out test split",
                    "original_file": src.name,
                }
            )

    (samples_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _fetch_github_folder_files(folder_name: str, timeout: int = 30) -> list[str]:
    """Fetch all image filenames inside a PlantVillage class folder via GitHub Trees API."""
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "AgriShield-Dataset-Fetcher"}
    resp = requests.get(GITHUB_CONTENTS_URL, headers=headers, timeout=timeout)
    resp.raise_for_status()
    entries = resp.json()

    folder_sha = None
    for entry in entries:
        if entry.get("name") == folder_name and entry.get("type") == "dir":
            folder_sha = entry.get("sha")
            break
    if not folder_sha:
        raise ValueError(f"Folder '{folder_name}' not found in {GITHUB_REPO}/raw/color")

    tree_resp = requests.get(f"{GITHUB_TREE_URL}/{folder_sha}", headers=headers, timeout=timeout)
    tree_resp.raise_for_status()
    tree_data = tree_resp.json()
    return [
        item["path"]
        for item in tree_data.get("tree", [])
        if item.get("type") == "blob"
        and Path(item["path"]).suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
    ]


def _download_single_file(url: str, dest: Path, timeout: int = 30) -> bool:
    """Download a single file if it does not already exist on disk."""
    if dest.exists() and dest.stat().st_size > 0:
        return True
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return True


def download_plantvillage_subset(
    target_raw_dir: Path = RAW_DATASET_DIR,
    max_per_class: int | None = None,
    max_workers: int = 12,
    seed: int = RANDOM_SEED,
) -> dict[str, int]:
    """Download the 4 PlantVillage target classes from the official PlantVillage GitHub repo."""
    target_raw_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    counts: dict[str, int] = {}

    for canonical_label in CANONICAL_CLASSES:
        pv_folder = CANONICAL_TO_PLANTVILLAGE[canonical_label]
        dest_folder = target_raw_dir / pv_folder
        dest_folder.mkdir(parents=True, exist_ok=True)

        filenames = sorted(_fetch_github_folder_files(pv_folder))
        if max_per_class is not None and len(filenames) > max_per_class:
            rng.shuffle(filenames)
            filenames = filenames[:max_per_class]

        tasks: list[tuple[str, Path]] = [
            (f"{RAW_GITHUB_BASE}/{pv_folder}/{name}", dest_folder / Path(name).name)
            for name in filenames
        ]

        downloaded = 0
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_download_single_file, url, path): path
                for url, path in tasks
            }
            for future in as_completed(futures):
                if future.result():
                    downloaded += 1

        counts[canonical_label] = downloaded
        print(f"Downloaded {downloaded} images for '{canonical_label}' ({pv_folder})")

    return counts


def main() -> None:
    """CLI entry point for dataset download and train/val/test splitting."""
    parser = argparse.ArgumentParser(description="Prepare PlantVillage 4-class dataset for AgriShield.")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the 4 PlantVillage classes from the official spMohanty/PlantVillage-Dataset repo.",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Optional cap on images per class when downloading.",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=RAW_DATASET_DIR,
        help="Directory containing raw PlantVillage class folders.",
    )
    parser.add_argument(
        "--split",
        action="store_true",
        help="Create stratified train/val/test splits inside dataset/.",
    )
    parser.add_argument(
        "--export-samples",
        action="store_true",
        help="Copy held-out test images into assets/samples/ for app demonstration.",
    )
    args = parser.parse_args()

    if args.download:
        download_plantvillage_subset(target_raw_dir=args.source_dir, max_per_class=args.max_per_class)
    if args.split:
        summary = split_dataset(source_dir=args.source_dir, output_dir=DATASET_DIR)
        print("Split summary:", json.dumps(summary, indent=2))
    if args.export_samples:
        manifest = export_demo_samples()
        print(f"Exported {len(manifest)} demo sample images to {SAMPLES_DIR}")


if __name__ == "__main__":
    main()
