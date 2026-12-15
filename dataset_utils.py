"""Dataset acquisition, quality validation, deduplication, and leak-free splitting for AgriShield V2."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import random
import shutil
from typing import Any

import imagehash
from PIL import Image, ImageOps, UnidentifiedImageError
import pyarrow.parquet as pq
import requests

from config import (
    ALLOWED_IMAGE_EXTENSIONS,
    CANONICAL_TO_PLANTVILLAGE,
    DATASET_DIR,
    DATASET_REGISTRY_PATH,
    EXTERNAL_TEST_DIR,
    MIN_IMAGE_DIMENSION,
    PROCESSED_DATASET_DIR,
    QUALITY_REPORT_PATH,
    RANDOM_SEED,
    RAW_DATASET_DIR,
    SAMPLES_DIR,
    SPLIT_MANIFEST_PATH,
    TEST_DIR,
    TEST_SPLIT_RATIO,
    TRAIN_DIR,
    TRAIN_SPLIT_RATIO,
    V1_CANONICAL_CLASSES,
    V2_CANONICAL_CLASSES,
    VAL_DIR,
    VAL_SPLIT_RATIO,
    get_crop_from_label,
    normalize_class_name,
)
from dataset_registry import (
    download_file_resumable,
    ensure_min_disk_space,
    extract_archive,
    upsert_registry_entry,
)

GITHUB_REPO = "spMohanty/PlantVillage-Dataset"
GITHUB_CONTENTS_URL = f"https://api.github.com/repos/{GITHUB_REPO}/contents/raw/color"
GITHUB_TREE_URL = f"https://api.github.com/repos/{GITHUB_REPO}/git/trees"
RAW_GITHUB_BASE = f"https://raw.githubusercontent.com/{GITHUB_REPO}/master/raw/color"

PLANTVILLAGE_HF_ZIP_URL = "https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/data.zip"
PLANTVILLAGE_HF_LEAFMAP_URL = "https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/leaf_grouping/leaf-map.json"


def is_valid_image_file(path: Path, min_dim: int = MIN_IMAGE_DIMENSION) -> bool:
    """Return True if path has an allowed extension, non-zero size, and decodes cleanly with Pillow."""
    if not path.is_file() or path.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
        return False
    if path.stat().st_size == 0:
        return False
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            w, h = img.size
            if w < min_dim or h < min_dim:
                return False
            img.convert("RGB")
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_phash(path: Path) -> imagehash.ImageHash | None:
    """Compute perceptual hash (pHash) for near-duplicate detection."""
    try:
        with Image.open(path) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            return imagehash.phash(rgb)
    except Exception:
        return None


def discover_class_images(
    source_dir: Path,
    valid_classes: list[str] | None = None,
) -> dict[str, list[Path]]:
    """Scan source_dir (1 or 2 levels deep) for canonical class folders and collect valid images."""
    if not source_dir.exists():
        raise FileNotFoundError(f"Source dataset directory does not exist: {source_dir}")

    target_classes = list(valid_classes) if valid_classes is not None else list(V1_CANONICAL_CLASSES)
    collected: dict[str, list[Path]] = {label: [] for label in target_classes}

    # Support both source_dir/<class>/ and source_dir/<dataset_source>/<class>/
    candidate_dirs: list[Path] = []
    for sub in sorted(source_dir.iterdir()):
        if not sub.is_dir():
            continue
        if normalize_class_name(sub.name, valid_classes=target_classes) is not None:
            candidate_dirs.append(sub)
        else:
            for nested in sorted(sub.iterdir()):
                if nested.is_dir() and normalize_class_name(nested.name, valid_classes=target_classes) is not None:
                    candidate_dirs.append(nested)

    for subdir in candidate_dirs:
        canonical = normalize_class_name(subdir.name, valid_classes=target_classes)
        if canonical is None:
            continue
        for file_path in sorted(subdir.rglob("*")):
            if is_valid_image_file(file_path, min_dim=16):
                collected[canonical].append(file_path)
    return collected


def _load_plantvillage_leaf_map(raw_root: Path = RAW_DATASET_DIR) -> dict[str, str]:
    """Load PlantVillage leaf-map.json mapping normalized image stem -> physical leaf group ID."""
    leaf_map_path = raw_root / "plantvillage" / "leaf-map.json"
    if not leaf_map_path.exists():
        return {}
    try:
        raw_map = json.loads(leaf_map_path.read_text(encoding="utf-8"))
        stem_to_group: dict[str, str] = {}
        for key, vals in raw_map.items():
            if isinstance(vals, list) and vals:
                stem_to_group[key.strip().lower()] = f"pv::{vals[0]}"
        return stem_to_group
    except Exception:
        return {}


def _resolve_group_id(img_path: Path, canonical_cls: str, pv_leaf_map: dict[str, str]) -> str:
    """Determine source/leaf group ID for an image to prevent plant/leaf leakage across splits."""
    stem = img_path.stem
    # PlantVillage naming: "<uuid>___<leaf_stem>"
    if "___" in stem:
        pv_key = stem.split("___", 1)[1].strip().lower()
        if pv_key in pv_leaf_map:
            return pv_leaf_map[pv_key]
    return f"{canonical_cls}::{img_path.parent.parent.name}::{stem}"


def validate_and_deduplicate_dataset(
    raw_dir: Path = RAW_DATASET_DIR,
    processed_dir: Path = PROCESSED_DATASET_DIR,
    valid_classes: list[str] | None = None,
    phash_threshold: int = 4,
    max_per_class: int | None = 500,
    seed: int = RANDOM_SEED,
    min_dim: int = MIN_IMAGE_DIMENSION,
    quality_report_path: Path = QUALITY_REPORT_PATH,
) -> tuple[dict[str, list[tuple[Path, str]]], dict[str, Any]]:
    """
    Validate images, remove corrupted/empty/exact/near duplicates, standardize to RGB JPEG
    in dataset/processed/, and generate a detailed dataset quality report.
    """
    target_classes = list(valid_classes) if valid_classes is not None else list(V2_CANONICAL_CLASSES)
    pv_leaf_map = _load_plantvillage_leaf_map(raw_dir)

    if processed_dir.exists():
        shutil.rmtree(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Discover all candidate image paths per canonical class
    raw_candidates: dict[str, list[Path]] = {cls: [] for cls in target_classes}
    corrupted_files: list[dict[str, str]] = []
    unrecognized_folders: list[str] = []

    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset directory does not exist: {raw_dir}")

    candidate_dirs: list[Path] = []
    for sub in sorted(raw_dir.iterdir()):
        if not sub.is_dir():
            continue
        if normalize_class_name(sub.name, valid_classes=target_classes) is not None:
            candidate_dirs.append(sub)
        else:
            has_nested = False
            for nested in sorted(sub.iterdir()):
                if nested.is_dir():
                    if normalize_class_name(nested.name, valid_classes=target_classes) is not None:
                        candidate_dirs.append(nested)
                        has_nested = True
                    else:
                        unrecognized_folders.append(f"{sub.name}/{nested.name}")
            if not has_nested and sub.name not in ("_archives", "plantvillage"):
                unrecognized_folders.append(sub.name)

    def _inspect_candidate(file_path: Path) -> tuple[Path, bool, str | None, int | None]:
        if not is_valid_image_file(file_path, min_dim=min_dim):
            return file_path, False, None, None
        sha = compute_sha256(file_path)
        ph = compute_phash(file_path)
        ph_int = int(str(ph), 16) if ph is not None else None
        return file_path, True, sha, ph_int

    file_meta_cache: dict[Path, tuple[str | None, int | None]] = {}
    for subdir in candidate_dirs:
        canonical = normalize_class_name(subdir.name, valid_classes=target_classes)
        if canonical is None:
            continue
        files_to_check = [
            fp for fp in sorted(subdir.rglob("*"))
            if fp.is_file() and fp.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
        ]
        with ThreadPoolExecutor(max_workers=8) as pool:
            for fp, ok, sha, ph_int in pool.map(_inspect_candidate, files_to_check):
                if ok:
                    raw_candidates[canonical].append(fp)
                    file_meta_cache[fp] = (sha, ph_int)
                else:
                    corrupted_files.append({"path": str(fp), "class": canonical, "reason": "invalid_or_corrupt"})

    seen_sha256: dict[str, str] = {}
    class_phashes: dict[str, list[int]] = defaultdict(list)
    exact_duplicates_removed = 0
    near_duplicates_removed = 0
    cross_class_duplicates_removed = 0

    clean_by_class: dict[str, list[tuple[Path, str]]] = {}
    per_class_stats: dict[str, dict[str, Any]] = {}
    rng = random.Random(seed)

    for cls in target_classes:
        paths = list(raw_candidates[cls])
        rng.shuffle(paths)
        kept: list[tuple[Path, str]] = []
        cls_exact_dups = 0
        cls_near_dups = 0

        for src_path in paths:
            sha, ph_int = file_meta_cache.get(src_path, (None, None))
            if sha is None:
                sha = compute_sha256(src_path)
            if sha in seen_sha256:
                exact_duplicates_removed += 1
                cls_exact_dups += 1
                if seen_sha256[sha] != cls:
                    cross_class_duplicates_removed += 1
                continue

            is_near_dup = False
            if ph_int is not None:
                for prev_int in class_phashes[cls]:
                    if (ph_int ^ prev_int).bit_count() <= phash_threshold:
                        is_near_dup = True
                        break
            if is_near_dup:
                near_duplicates_removed += 1
                cls_near_dups += 1
                continue

            seen_sha256[sha] = cls
            if ph_int is not None:
                class_phashes[cls].append(ph_int)
            group_id = _resolve_group_id(src_path, cls, pv_leaf_map)
            kept.append((src_path, group_id))

        total_unique = len(kept)
        # Apply optional balanced cap preserving leaf groups together
        if max_per_class is not None and total_unique > max_per_class:
            grouped: dict[str, list[tuple[Path, str]]] = defaultdict(list)
            for item in kept:
                grouped[item[1]].append(item)
            group_keys = list(grouped.keys())
            rng.shuffle(group_keys)
            sampled: list[tuple[Path, str]] = []
            for gk in group_keys:
                if len(sampled) >= max_per_class:
                    break
                sampled.extend(grouped[gk])
            kept = sampled[:max_per_class]

        # Write standardized RGB JPEG into dataset/processed/<cls>/
        cls_proc_dir = processed_dir / cls
        cls_proc_dir.mkdir(parents=True, exist_ok=True)
        exported: list[tuple[Path, str]] = []
        for idx, (src_path, group_id) in enumerate(kept):
            dest_name = f"{cls.lower().replace(' ', '_')}_{idx:05d}.jpg"
            dest_path = cls_proc_dir / dest_name
            with Image.open(src_path) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                # Bound very large camera images (>1024px) to save disk & I/O while keeping crisp detail
                if max(rgb.size) > 1024:
                    rgb.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                rgb.save(dest_path, format="JPEG", quality=94)
            exported.append((dest_path, group_id))

        clean_by_class[cls] = exported
        per_class_stats[cls] = {
            "crop": get_crop_from_label(cls),
            "raw_valid_count": len(raw_candidates[cls]),
            "exact_duplicates_removed": cls_exact_dups,
            "near_duplicates_removed": cls_near_dups,
            "unique_clean_count": total_unique,
            "processed_selected_count": len(exported),
            "unique_groups": len({g for _, g in exported}),
            "sufficient_coverage": len(exported) >= 40,
        }

    selected_counts = [v["processed_selected_count"] for v in per_class_stats.values() if v["processed_selected_count"] > 0]
    min_c = min(selected_counts) if selected_counts else 0
    max_c = max(selected_counts) if selected_counts else 0
    imbalance_ratio = round(max_c / min_c, 2) if min_c > 0 else 0.0

    insufficient_classes = [
        cls for cls, st in per_class_stats.items() if st["processed_selected_count"] < 40
    ]

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "phash_threshold": phash_threshold,
        "max_per_class": max_per_class,
        "total_raw_valid": sum(len(v) for v in raw_candidates.values()),
        "corrupted_or_invalid_removed": len(corrupted_files),
        "exact_duplicates_removed": exact_duplicates_removed,
        "near_duplicates_removed": near_duplicates_removed,
        "cross_class_duplicates_removed": cross_class_duplicates_removed,
        "total_processed_images": sum(v["processed_selected_count"] for v in per_class_stats.values()),
        "active_classes_count": sum(1 for v in per_class_stats.values() if v["processed_selected_count"] > 0),
        "imbalance_ratio_max_min": imbalance_ratio,
        "insufficient_coverage_classes": insufficient_classes,
        "unrecognized_folders_ignored": sorted(set(unrecognized_folders)),
        "per_class": per_class_stats,
        "corrupted_samples": corrupted_files[:50],
    }
    quality_report_path.parent.mkdir(parents=True, exist_ok=True)
    quality_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return clean_by_class, report


def split_dataset(
    source_dir: Path = RAW_DATASET_DIR,
    output_dir: Path = DATASET_DIR,
    train_ratio: float = TRAIN_SPLIT_RATIO,
    val_ratio: float = VAL_SPLIT_RATIO,
    test_ratio: float = TEST_SPLIT_RATIO,
    seed: int = RANDOM_SEED,
    clear_existing: bool = True,
    valid_classes: list[str] | None = None,
    grouped_items: dict[str, list[tuple[Path, str]]] | None = None,
    save_manifest: bool = True,
) -> dict[str, dict[str, int]]:
    """Create deterministic, group-aware stratified train/validation/test splits."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.4f}")

    if grouped_items is not None:
        active_classes = [cls for cls, items in grouped_items.items() if len(items) >= 3]
        class_items = grouped_items
    else:
        target_classes = list(valid_classes) if valid_classes is not None else list(V1_CANONICAL_CLASSES)
        discovered = discover_class_images(source_dir, valid_classes=target_classes)
        empty_classes = [cls for cls, paths in discovered.items() if len(paths) < 3]
        if empty_classes:
            raise ValueError(
                "Insufficient images for stratified 3-way split in classes: "
                + ", ".join(f"{cls} ({len(discovered[cls])} found)" for cls in empty_classes)
            )
        active_classes = target_classes
        class_items = {
            cls: [(p, f"{cls}::{p.stem}") for p in paths]
            for cls, paths in discovered.items()
        }

    split_dirs = {
        "train": output_dir / "train",
        "validation": output_dir / "validation",
        "test": output_dir / "test",
    }

    if clear_existing:
        for split_path in split_dirs.values():
            if split_path.exists():
                shutil.rmtree(split_path)

    for split_path in split_dirs.values():
        for cls in active_classes:
            (split_path / cls).mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    summary: dict[str, dict[str, int]] = {"train": {}, "validation": {}, "test": {}}
    manifest_entries: dict[str, dict[str, list[str]]] = {"train": {}, "validation": {}, "test": {}}

    for cls in sorted(active_classes):
        items = list(class_items[cls])
        groups: dict[str, list[Path]] = defaultdict(list)
        for path, gid in items:
            groups[gid].append(path)

        group_list = list(groups.items())
        rng.shuffle(group_list)

        n_total = len(items)
        target_train = max(1, int(round(n_total * train_ratio)))
        target_val = max(1, int(round(n_total * val_ratio)))
        if target_train + target_val >= n_total:
            target_train = max(1, n_total - 2)
            target_val = 1

        assignments: dict[str, list[Path]] = {"train": [], "validation": [], "test": []}
        # Assign whole groups first to guarantee zero same-leaf leakage across splits.
        if len(group_list) >= 3:
            for _, g_paths in group_list:
                if len(assignments["train"]) < target_train:
                    assignments["train"].extend(g_paths)
                elif len(assignments["validation"]) < target_val:
                    assignments["validation"].extend(g_paths)
                else:
                    assignments["test"].extend(g_paths)
            # Rebalance if the last group pushed validation or test to empty
            for split_needed in ("validation", "test"):
                if not assignments[split_needed] and len(assignments["train"]) > 2:
                    assignments[split_needed].append(assignments["train"].pop())
        else:
            flat = [p for _, gp in group_list for p in gp]
            rng.shuffle(flat)
            assignments["train"] = flat[:target_train]
            assignments["validation"] = flat[target_train : target_train + target_val]
            assignments["test"] = flat[target_train + target_val :]

        for split_name, split_files in assignments.items():
            dest_dir = split_dirs[split_name] / cls
            for src_path in split_files:
                shutil.copy2(src_path, dest_dir / src_path.name)
            summary[split_name][cls] = len(split_files)
            manifest_entries[split_name][cls] = [p.name for p in split_files]

    if save_manifest:
        manifest_path = output_dir / "split_manifest.json"
        manifest_payload = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "random_seed": seed,
            "ratios": {"train": train_ratio, "validation": val_ratio, "test": test_ratio},
            "classes": sorted(active_classes),
            "counts": summary,
            "files": manifest_entries,
        }
        manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    return summary


def get_split_counts(
    dataset_dir: Path = DATASET_DIR,
    classes: list[str] | None = None,
) -> dict[str, dict[str, int]]:
    """Return image counts per split and class if train/validation/test exist."""
    counts: dict[str, dict[str, int]] = {}
    val_folder = "validation" if (dataset_dir / "validation").exists() else "val"
    for split_key, folder_name in (("train", "train"), ("validation", val_folder), ("test", "test")):
        split_path = dataset_dir / folder_name
        if not split_path.exists():
            continue
        target_classes = classes or sorted(d.name for d in split_path.iterdir() if d.is_dir())
        split_counts: dict[str, int] = {}
        for cls in target_classes:
            cls_dir = split_path / cls
            if cls_dir.exists():
                split_counts[cls] = sum(
                    1
                    for p in cls_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
                )
            else:
                split_counts[cls] = 0
        counts[split_key] = split_counts
    return counts


def has_prepared_splits(
    dataset_dir: Path = DATASET_DIR,
    classes: list[str] | None = None,
) -> bool:
    """Return True if train, validation, and test splits each contain images across classes."""
    counts = get_split_counts(dataset_dir, classes=classes)
    if set(counts.keys()) != {"train", "validation", "test"}:
        return False
    check_classes = classes or list(counts["train"].keys())
    if not check_classes:
        return False
    return all(
        counts[split].get(cls, 0) > 0
        for split in ("train", "validation", "test")
        for cls in check_classes
    )


def export_demo_samples(
    test_dir: Path = TEST_DIR,
    samples_dir: Path = SAMPLES_DIR,
    per_class: int = 1,
    seed: int = RANDOM_SEED,
    classes: list[str] | None = None,
) -> list[dict[str, str]]:
    """Copy held-out test images to assets/samples/ for offline app demonstration."""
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
    target_classes = classes or sorted(d.name for d in test_dir.iterdir() if d.is_dir())

    for cls in target_classes:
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
                    "crop": get_crop_from_label(cls),
                    "true_label": cls,
                    "source": "Held-out independent test split",
                    "original_file": src.name,
                }
            )

    (samples_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _extract_parquet_images(
    parquet_paths: list[Path],
    label_names: list[str],
    label_map: dict[str, str],
    out_raw_dir: Path,
    prefix: str,
) -> dict[str, int]:
    """Decode images and labels from HuggingFace parquet shards into class folders."""
    counts: dict[str, int] = defaultdict(int)
    for pq_path in parquet_paths:
        table = pq.read_table(pq_path, columns=["image", "label"])
        images_col = table["image"].to_pylist()
        labels_col = table["label"].to_pylist()
        for idx, (img_obj, lbl_val) in enumerate(zip(images_col, labels_col)):
            if isinstance(lbl_val, int) and 0 <= lbl_val < len(label_names):
                raw_label = label_names[lbl_val]
            else:
                raw_label = str(lbl_val)
            canonical = label_map.get(raw_label)
            if not canonical:
                continue
            img_bytes = img_obj.get("bytes") if isinstance(img_obj, dict) else None
            if not img_bytes:
                continue
            dest_dir = out_raw_dir / canonical
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_file = dest_dir / f"{prefix}_{pq_path.stem}_{idx:05d}.jpg"
            if dest_file.exists():
                counts[canonical] += 1
                continue
            try:
                with Image.open(io.BytesIO(img_bytes)) as im:
                    im.convert("RGB").save(dest_file, format="JPEG", quality=94)
                counts[canonical] += 1
            except Exception:
                continue
    return dict(counts)


def _hf_download_resilient(repo_id: str, filename: str, cache_dir: str, max_retries: int = 20) -> Path:
    """Download from HuggingFace Hub with automatic resume/retry on transient WinError 10054 drops."""
    import time
    from huggingface_hub import hf_hub_download

    for attempt in range(1, max_retries + 1):
        try:
            return Path(
                hf_hub_download(
                    repo_id,
                    filename,
                    repo_type="dataset",
                    cache_dir=cache_dir,
                )
            )
        except Exception as exc:
            if attempt >= max_retries:
                raise
            wait_s = min(15, 2 + attempt)
            print(f"[HF Retry {attempt}/{max_retries}] {repo_id}/{filename}: {exc}. Resuming in {wait_s}s...", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"Failed to download {repo_id}/{filename}")


def download_plantvillage_v2(raw_dir: Path = RAW_DATASET_DIR) -> dict[str, int]:
    """Download PlantVillage (28 target color classes across 7 crops) and leaf-map.json."""
    import subprocess

    ensure_min_disk_space(min_gb=4.0, target_path=raw_dir)
    archives_dir = raw_dir / "_archives"
    archives_dir.mkdir(parents=True, exist_ok=True)
    pv_dir = raw_dir / "plantvillage"
    pv_dir.mkdir(parents=True, exist_ok=True)

    hf_cache = str(archives_dir / "hf_cache")
    leaf_map_dest = pv_dir / "leaf-map.json"
    if not leaf_map_dest.exists():
        cached_lm = _hf_download_resilient("mohanty/PlantVillage", "leaf_grouping/leaf-map.json", hf_cache)
        shutil.copy2(cached_lm, leaf_map_dest)

    target_pv_folders = {
        "Apple___Apple_scab": "Apple Scab",
        "Apple___Black_rot": "Apple Black Rot",
        "Apple___Cedar_apple_rust": "Apple Cedar Apple Rust",
        "Apple___healthy": "Apple Healthy",
        "Grape___Black_rot": "Grape Black Rot",
        "Grape___Esca_(Black_Measles)": "Grape Esca",
        "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "Grape Leaf Blight",
        "Grape___healthy": "Grape Healthy",
        "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "Maize Gray Leaf Spot",
        "Corn_(maize)___Common_rust_": "Maize Common Rust",
        "Corn_(maize)___Northern_Leaf_Blight": "Maize Northern Leaf Blight",
        "Corn_(maize)___healthy": "Maize Healthy",
        "Pepper,_bell___Bacterial_spot": "Pepper Bacterial Spot",
        "Pepper,_bell___healthy": "Pepper Healthy",
        "Potato___Early_blight": "Potato Early Blight",
        "Potato___Late_blight": "Potato Late Blight",
        "Potato___healthy": "Potato Healthy",
        "Soybean___healthy": "Soybean Healthy",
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
    }

    git_exe = shutil.which("git") or r"C:\Program Files\Git\cmd\git.exe"
    sparse_repo = archives_dir / "pv_sparse_git"
    if Path(git_exe).exists():
        if not (sparse_repo / ".git").exists():
            if sparse_repo.exists():
                shutil.rmtree(sparse_repo)
            subprocess.run(
                [git_exe, "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                 f"https://github.com/{GITHUB_REPO}.git", str(sparse_repo)],
                check=True,
            )
        sparse_paths = [f"raw/color/{folder}" for folder in target_pv_folders]
        subprocess.run(
            [git_exe, "-C", str(sparse_repo), "sparse-checkout", "set", "--no-cone", *sparse_paths],
            check=True,
        )
        counts: dict[str, int] = defaultdict(int)
        for pv_folder, canonical in target_pv_folders.items():
            src_folder = sparse_repo / "raw" / "color" / pv_folder
            if not src_folder.exists():
                continue
            dest_dir = pv_dir / canonical
            dest_dir.mkdir(parents=True, exist_ok=True)
            for img in src_folder.iterdir():
                if img.is_file() and img.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS:
                    dest_file = dest_dir / img.name
                    if not dest_file.exists():
                        shutil.copy2(img, dest_file)
                    counts[canonical] += 1
    else:
        import zipfile
        zip_path = _hf_download_resilient("mohanty/PlantVillage", "data.zip", hf_cache)
        counts = defaultdict(int)
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                parts = Path(member.filename).parts
                if "color" not in parts:
                    continue
                color_idx = parts.index("color")
                if len(parts) <= color_idx + 2:
                    continue
                pv_folder = parts[color_idx + 1]
                canonical = target_pv_folders.get(pv_folder)
                if not canonical:
                    continue
                fname = Path(member.filename).name
                if Path(fname).suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
                    continue
                dest_dir = pv_dir / canonical
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest_file = dest_dir / fname
                if not dest_file.exists():
                    dest_file.write_bytes(zf.read(member.filename))
                counts[canonical] += 1

    upsert_registry_entry(
        "plantvillage",
        {
            "number_of_images": sum(counts.values()),
            "download_date": datetime.now(timezone.utc).date().isoformat(),
            "local_path": str(pv_dir),
            "status": "downloaded",
        },
        registry_path=DATASET_REGISTRY_PATH,
    )
    return dict(counts)


def download_crop_specific_datasets(raw_dir: Path = RAW_DATASET_DIR) -> dict[str, dict[str, int]]:
    """Download open-access Cotton, Rice, Sugarcane, Banana, Soybean, and Wheat datasets."""
    ensure_min_disk_space(min_gb=6.0, target_path=raw_dir)
    from huggingface_hub import hf_hub_download

    archives_dir = raw_dir / "_archives"
    archives_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "AgriShield-V2-DatasetFetcher/1.0"}
    summary: dict[str, dict[str, int]] = {}
    today = datetime.now(timezone.utc).date().isoformat()

    # 1. Cotton: SAR-CLD-2024 (Mendeley b3jy2p6k8w, Original Dataset.zip only)
    cotton_dir = raw_dir / "cotton_sar_cld_2024"
    meta = requests.get("https://data.mendeley.com/public-api/datasets/b3jy2p6k8w", headers=headers, timeout=30).json()
    orig_file = next(f for f in meta["files"] if "Original" in f["filename"])
    cotton_zip = download_file_resumable(
        orig_file["content_details"]["download_url"],
        archives_dir / "cotton_original.zip",
        timeout=120,
    )
    cotton_extract = archives_dir / "cotton_extracted"
    if not cotton_extract.exists():
        extract_archive(cotton_zip, cotton_extract)
    cotton_map = {
        "Bacterial Blight": "Cotton Bacterial Blight",
        "Curl Virus": "Cotton Leaf Curl Disease",
        "Healthy Leaf": "Cotton Healthy",
    }
    cotton_counts: dict[str, int] = defaultdict(int)
    for folder_name, canonical in cotton_map.items():
        for match_dir in cotton_extract.rglob(folder_name):
            if match_dir.is_dir():
                dest = cotton_dir / canonical
                dest.mkdir(parents=True, exist_ok=True)
                for p in match_dir.iterdir():
                    if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS:
                        shutil.copy2(p, dest / p.name)
                        cotton_counts[canonical] += 1
    upsert_registry_entry("cotton_sar_cld_2024", {"number_of_images": sum(cotton_counts.values()), "download_date": today, "local_path": str(cotton_dir), "status": "downloaded"})
    summary["cotton"] = dict(cotton_counts)

    # 2. Sugarcane: Daphal & Koli 2022 (Mendeley 9424skmnrk)
    cane_dir = raw_dir / "sugarcane_daphal"
    cane_meta = requests.get("https://data.mendeley.com/public-api/datasets/9424skmnrk", headers=headers, timeout=30).json()
    cane_rar = download_file_resumable(
        cane_meta["files"][0]["content_details"]["download_url"],
        archives_dir / "sugarcane.rar",
        timeout=120,
    )
    cane_extract = archives_dir / "sugarcane_extracted"
    if not cane_extract.exists():
        extract_archive(cane_rar, cane_extract)
    cane_map = {
        "healthy": "Sugarcane Healthy",
        "mosaic": "Sugarcane Mosaic Disease",
        "redrot": "Sugarcane Red Rot",
        "rust": "Sugarcane Rust",
    }
    cane_counts: dict[str, int] = defaultdict(int)
    for sub in cane_extract.rglob("*"):
        if sub.is_dir():
            key = sub.name.strip().lower().replace(" ", "")
            if key in cane_map:
                canonical = cane_map[key]
                dest = cane_dir / canonical
                dest.mkdir(parents=True, exist_ok=True)
                for p in sub.iterdir():
                    if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS:
                        shutil.copy2(p, dest / p.name)
                        cane_counts[canonical] += 1
    upsert_registry_entry("sugarcane_daphal_2022", {"number_of_images": sum(cane_counts.values()), "download_date": today, "local_path": str(cane_dir), "status": "downloaded"})
    summary["sugarcane"] = dict(cane_counts)

    # 3. Banana: Project-AgML/banana_leaf_disease_classification
    hf_cache = str(archives_dir / "hf_cache")
    banana_dir = raw_dir / "banana_agml"
    b_pq = _hf_download_resilient("Project-AgML/banana_leaf_disease_classification", "data/train-00000-of-00001.parquet", hf_cache)
    banana_counts = _extract_parquet_images(
        [b_pq],
        label_names=["healthy", "segatoka", "xamthomonas"],
        label_map={"healthy": "Banana Healthy", "segatoka": "Banana Sigatoka"},
        out_raw_dir=banana_dir,
        prefix="banana",
    )
    upsert_registry_entry("banana_agml", {"number_of_images": sum(banana_counts.values()), "download_date": today, "local_path": str(banana_dir), "status": "downloaded"})
    summary["banana"] = banana_counts

    # 4. Rice: Project-AgML/rice_leaf_disease_classification_2 (Blight, Brown Spot, Blast)
    #    + Project-AgML/rice_disease_classification_bangladesh raw (Healthy)
    rice_dir = raw_dir / "rice_agml"
    from huggingface_hub import HfApi
    hf_api = HfApi()
    r2_files = [
        _hf_download_resilient("Project-AgML/rice_leaf_disease_classification_2", f, hf_cache)
        for f in hf_api.list_repo_files("Project-AgML/rice_leaf_disease_classification_2", repo_type="dataset")
        if f.startswith("data/") and f.endswith(".parquet")
    ]
    rice_disease_counts = _extract_parquet_images(
        r2_files,
        label_names=["Bacterial leaf blight", "Brown spot", "Leaf Blast"],
        label_map={
            "Bacterial leaf blight": "Rice Bacterial Leaf Blight",
            "Brown spot": "Rice Brown Spot",
            "Leaf Blast": "Rice Leaf Blast",
        },
        out_raw_dir=rice_dir,
        prefix="rice2",
    )
    rbd_files = [
        _hf_download_resilient("Project-AgML/rice_disease_classification_bangladesh", f, hf_cache)
        for f in hf_api.list_repo_files("Project-AgML/rice_disease_classification_bangladesh", repo_type="dataset")
        if f.startswith("raw/") and f.endswith(".parquet")
    ]
    rice_healthy_counts = _extract_parquet_images(
        rbd_files,
        label_names=["Healthy", "Insect", "Leaf Scald", "Rice", "Rice Blast", "Rice Leaffolder", "Rice Stripes", "Rice Tungro"],
        label_map={"Healthy": "Rice Healthy"},
        out_raw_dir=rice_dir,
        prefix="ricebd",
    )
    rice_counts = {**rice_disease_counts, **rice_healthy_counts}
    upsert_registry_entry("rice_leaf_india_agml", {"number_of_images": sum(rice_disease_counts.values()), "download_date": today, "local_path": str(rice_dir), "status": "downloaded"})
    upsert_registry_entry("rice_disease_bangladesh_agml", {"number_of_images": sum(rice_healthy_counts.values()), "download_date": today, "local_path": str(rice_dir), "status": "downloaded"})
    summary["rice"] = rice_counts

    # 5. Soybean: Mendeley 6fhphxg297 (BB, RUST, HEALTHY)
    soy_dir = raw_dir / "soybean_mendeley"
    soy_meta = requests.get("https://data.mendeley.com/public-api/datasets/6fhphxg297", headers=headers, timeout=30).json()
    soy_counts: dict[str, int] = defaultdict(int)
    soy_tasks: list[tuple[str, Path, str]] = []
    seen_soy_dest: set[Path] = set()
    for fobj in soy_meta.get("files", []):
        fname = fobj.get("filename", "")
        upper = fname.upper()
        if upper.startswith("BB("):
            canonical = "Soybean Bacterial Blight"
        elif upper.startswith("RUST("):
            canonical = "Soybean Rust"
        elif upper.startswith("HEALTHY("):
            canonical = "Soybean Healthy"
        else:
            continue
        dest = soy_dir / canonical / fname
        if dest in seen_soy_dest:
            continue
        seen_soy_dest.add(dest)
        soy_tasks.append((fobj["content_details"]["download_url"], dest, canonical))

    def _fetch_soy(item: tuple[str, Path, str]) -> str:
        url, dest, cls_name = item
        if not (dest.exists() and dest.stat().st_size > 0):
            download_file_resumable(url, dest, timeout=60)
        return cls_name

    print(f"[Soybean] Verifying/downloading {len(soy_tasks)} Mendeley images...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_fetch_soy, t) for t in soy_tasks]
        for done_idx, fut in enumerate(as_completed(futures), start=1):
            cls_name = fut.result()
            soy_counts[cls_name] += 1
            if done_idx % 50 == 0 or done_idx == len(soy_tasks):
                print(f"[Soybean] Progress: {done_idx}/{len(soy_tasks)}", flush=True)
    upsert_registry_entry("soybean_multiclass_mendeley", {"number_of_images": sum(soy_counts.values()), "download_date": today, "local_path": str(soy_dir), "status": "downloaded"})
    summary["soybean"] = dict(soy_counts)

    # 6. Wheat: Ethiopia Stripe (Yellow) Rust & Healthy + IARI Brown (Leaf) Rust & Healthy
    wheat_dir = raw_dir / "wheat_combined"
    we_files = [
        _hf_download_resilient("InriaXagriscienceFM/bread_wheat_wheat_leaf_ethiopia_stripe_rust_classification", f, hf_cache)
        for f in hf_api.list_repo_files("InriaXagriscienceFM/bread_wheat_wheat_leaf_ethiopia_stripe_rust_classification", repo_type="dataset")
        if f.startswith("data/") and f.endswith(".parquet")
    ]
    wheat_eth_counts = _extract_parquet_images(
        we_files,
        label_names=["Healthy", "septoria", "stripe_rust"],
        label_map={"Healthy": "Wheat Healthy", "stripe_rust": "Wheat Yellow Rust"},
        out_raw_dir=wheat_dir,
        prefix="w_eth",
    )
    upsert_registry_entry("wheat_ethiopia_agml", {"number_of_images": sum(wheat_eth_counts.values()), "download_date": today, "local_path": str(wheat_dir), "status": "downloaded"})

    w_meta = requests.get("https://data.mendeley.com/public-api/datasets/th422bg4yd", headers=headers, timeout=30).json()
    w_rust_fobj = next(f for f in w_meta["files"] if "WheatLeafRust" in f["filename"])
    w_zip = download_file_resumable(w_rust_fobj["content_details"]["download_url"], archives_dir / "wheat_leaf_rust.zip", timeout=120)
    w_extract = archives_dir / "wheat_iari_extracted"
    if not w_extract.exists():
        extract_archive(w_zip, w_extract)
    wheat_iari_counts: dict[str, int] = defaultdict(int)
    for sub in w_extract.rglob("*"):
        if sub.is_dir():
            k = sub.name.strip().lower()
            if k in ("control", "healthy"):
                canonical = "Wheat Healthy"
            elif k in ("diseased", "rust", "leaf rust", "leaf_rust"):
                canonical = "Wheat Brown Rust"
            else:
                continue
            dest = wheat_dir / canonical
            dest.mkdir(parents=True, exist_ok=True)
            for p in sub.iterdir():
                if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS:
                    shutil.copy2(p, dest / f"iari_{p.name}")
                    wheat_iari_counts[canonical] += 1
    upsert_registry_entry("wheat_leaf_rust_iari", {"number_of_images": sum(wheat_iari_counts.values()), "download_date": today, "local_path": str(wheat_dir), "status": "downloaded"})
    summary["wheat"] = {
        "Wheat Healthy": wheat_eth_counts.get("Wheat Healthy", 0) + wheat_iari_counts.get("Wheat Healthy", 0),
        "Wheat Yellow Rust": wheat_eth_counts.get("Wheat Yellow Rust", 0),
        "Wheat Brown Rust": wheat_iari_counts.get("Wheat Brown Rust", 0),
    }

    return summary


def download_plantdoc_external_test(external_dir: Path = EXTERNAL_TEST_DIR) -> dict[str, int]:
    """Download PlantDoc test split into dataset/external_test/ for real-world field validation."""
    import zipfile

    ensure_min_disk_space(min_gb=2.0, target_path=external_dir)
    zip_path = download_file_resumable(
        "https://github.com/pratikkayal/PlantDoc-Dataset/archive/refs/heads/master.zip",
        RAW_DATASET_DIR / "_archives" / "plantdoc_master.zip",
        timeout=120,
    )

    plantdoc_map = {
        "Apple Scab Leaf": "Apple Scab",
        "Apple leaf": "Apple Healthy",
        "Apple rust leaf": "Apple Cedar Apple Rust",
        "Bell_pepper leaf spot": "Pepper Bacterial Spot",
        "Bell_pepper leaf": "Pepper Healthy",
        "Corn Gray leaf spot": "Maize Gray Leaf Spot",
        "Corn leaf blight": "Maize Northern Leaf Blight",
        "Corn rust leaf": "Maize Common Rust",
        "Potato leaf early blight": "Potato Early Blight",
        "Potato leaf late blight": "Potato Late Blight",
        "Soyabean leaf": "Soybean Healthy",
        "Tomato Early blight leaf": "Tomato Early Blight",
        "Tomato Septoria leaf spot": "Tomato Septoria Leaf Spot",
        "Tomato leaf bacterial spot": "Tomato Bacterial Spot",
        "Tomato leaf late blight": "Tomato Late Blight",
        "Tomato leaf mosaic virus": "Tomato Mosaic Virus",
        "Tomato leaf yellow virus": "Tomato Yellow Leaf Curl Virus",
        "Tomato leaf": "Tomato Healthy",
        "Tomato mold leaf": "Tomato Leaf Mold",
        "grape leaf black rot": "Grape Black Rot",
        "grape leaf": "Grape Healthy",
    }

    counts: dict[str, int] = defaultdict(int)
    external_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for idx, member in enumerate(zf.infolist()):
            if member.is_dir():
                continue
            parts = Path(member.filename).parts
            if "test" not in parts:
                continue
            t_idx = parts.index("test")
            if len(parts) <= t_idx + 2:
                continue
            pd_folder = parts[t_idx + 1]
            canonical = plantdoc_map.get(pd_folder)
            if not canonical:
                continue
            orig_name = Path(member.filename).name
            ext = Path(orig_name).suffix.lower()
            if ext not in ALLOWED_IMAGE_EXTENSIONS:
                continue
            # Avoid Windows 260-char MAX_PATH errors on long PlantDoc filenames
            safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in Path(orig_name).stem)[:45]
            dest_dir = external_dir / canonical
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_file = dest_dir / f"pd_{idx:04d}_{safe_stem}{ext}"
            if not dest_file.exists():
                dest_file.write_bytes(zf.read(member.filename))
            if is_valid_image_file(dest_file, min_dim=32):
                counts[canonical] += 1
            else:
                dest_file.unlink(missing_ok=True)

    upsert_registry_entry(
        "plantdoc_external_test",
        {
            "number_of_images": sum(counts.values()),
            "download_date": datetime.now(timezone.utc).date().isoformat(),
            "local_path": str(external_dir),
            "status": "downloaded",
        },
        registry_path=DATASET_REGISTRY_PATH,
    )
    return dict(counts)


def _fetch_github_folder_files(folder_name: str, timeout: int = 30) -> list[str]:
    """Fetch image filenames inside a PlantVillage class folder via GitHub Trees API (V1 compat)."""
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
    """Download the 4 PlantVillage V1 target classes from spMohanty/PlantVillage-Dataset."""
    target_raw_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    counts: dict[str, int] = {}

    for canonical_label in V1_CANONICAL_CLASSES:
        pv_folder = CANONICAL_TO_PLANTVILLAGE[canonical_label]
        dest_folder = target_raw_dir / pv_folder
        dest_folder.mkdir(parents=True, exist_ok=True)

        filenames = sorted(_fetch_github_folder_files(pv_folder))
        if max_per_class is not None and len(filenames) > max_per_class:
            rng.shuffle(filenames)
            filenames = filenames[:max_per_class]

        tasks = [
            (f"{RAW_GITHUB_BASE}/{pv_folder}/{name}", dest_folder / Path(name).name)
            for name in filenames
        ]
        downloaded = 0
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_download_single_file, url, path): path for url, path in tasks}
            for future in as_completed(futures):
                if future.result():
                    downloaded += 1
        counts[canonical_label] = downloaded
    return counts


def main() -> None:
    """CLI entry point for V2 dataset collection, validation, deduplication, and splitting."""
    parser = argparse.ArgumentParser(description="AgriShield V2 Multi-Crop Dataset Pipeline.")
    parser.add_argument("--download-plantvillage", action="store_true", help="Download PlantVillage 28 classes.")
    parser.add_argument("--download-crops", action="store_true", help="Download Cotton, Rice, Sugarcane, Banana, Soybean, Wheat.")
    parser.add_argument("--download-plantdoc", action="store_true", help="Download PlantDoc external test split.")
    parser.add_argument("--clean-and-split", action="store_true", help="Validate, deduplicate, and split into train/validation/test.")
    parser.add_argument("--max-per-class", type=int, default=500, help="Optional cap per class after deduplication.")
    parser.add_argument("--export-samples", action="store_true", help="Export held-out test samples to assets/samples/.")
    args = parser.parse_args()

    if args.download_plantvillage:
        pv = download_plantvillage_v2(RAW_DATASET_DIR)
        print("PlantVillage downloaded:", json.dumps(pv, indent=2))
    if args.download_crops:
        crops = download_crop_specific_datasets(RAW_DATASET_DIR)
        print("Crop-specific downloaded:", json.dumps(crops, indent=2))
    if args.download_plantdoc:
        pd_counts = download_plantdoc_external_test(EXTERNAL_TEST_DIR)
        print("PlantDoc external test downloaded:", json.dumps(pd_counts, indent=2))
    if args.clean_and_split:
        grouped_items, report = validate_and_deduplicate_dataset(
            raw_dir=RAW_DATASET_DIR,
            processed_dir=PROCESSED_DATASET_DIR,
            valid_classes=V2_CANONICAL_CLASSES,
            max_per_class=args.max_per_class,
        )
        print("Quality Report Summary:", {k: report[k] for k in ("total_raw_valid", "corrupted_or_invalid_removed", "exact_duplicates_removed", "near_duplicates_removed", "total_processed_images", "active_classes_count", "imbalance_ratio_max_min")})
        split_summary = split_dataset(
            output_dir=DATASET_DIR,
            grouped_items=grouped_items,
        )
        print("Split Totals:", {s: sum(v.values()) for s, v in split_summary.items()})
    if args.export_samples:
        manifest = export_demo_samples(test_dir=TEST_DIR, samples_dir=SAMPLES_DIR, per_class=1)
        print(f"Exported {len(manifest)} held-out demo samples.")


if __name__ == "__main__":
    main()
