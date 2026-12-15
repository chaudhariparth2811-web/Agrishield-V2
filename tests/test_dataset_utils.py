"""Tests for dataset validation, deduplication, split integrity, and registry management."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from config import CANONICAL_TO_PLANTVILLAGE, V1_CANONICAL_CLASSES
from dataset_registry import check_disk_space_gb, load_dataset_registry, save_dataset_registry
from dataset_utils import (
    discover_class_images,
    export_demo_samples,
    get_split_counts,
    has_prepared_splits,
    split_dataset,
    validate_and_deduplicate_dataset,
)


def _create_unique_image(path: Path, seed: int, size: int = 80) -> None:
    rng = np.random.default_rng(seed)
    arr = rng.integers(20, 220, size=(size, size, 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="JPEG", quality=95)


def test_split_dataset_stratified_and_leak_free(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "dataset"

    for idx, cls in enumerate(V1_CANONICAL_CLASSES):
        pv_dir = raw_dir / CANONICAL_TO_PLANTVILLAGE[cls]
        pv_dir.mkdir(parents=True)
        for i in range(10):
            _create_unique_image(pv_dir / f"img_{idx}_{i}.jpg", seed=idx * 100 + i)
        (pv_dir / f"corrupt_{idx}.jpg").write_bytes(b"not-a-valid-jpeg")

    discovered = discover_class_images(raw_dir, valid_classes=V1_CANONICAL_CLASSES)
    for cls in V1_CANONICAL_CLASSES:
        assert len(discovered[cls]) == 10

    summary = split_dataset(
        source_dir=raw_dir,
        output_dir=out_dir,
        valid_classes=V1_CANONICAL_CLASSES,
    )
    assert has_prepared_splits(out_dir, classes=V1_CANONICAL_CLASSES)

    counts = get_split_counts(out_dir, classes=V1_CANONICAL_CLASSES)
    assert counts == summary
    assert (out_dir / "split_manifest.json").exists()

    for cls in V1_CANONICAL_CLASSES:
        assert summary["train"][cls] == 7
        assert summary["validation"][cls] == 2
        assert summary["test"][cls] == 1

        train_names = {p.name for p in (out_dir / "train" / cls).iterdir()}
        val_names = {p.name for p in (out_dir / "validation" / cls).iterdir()}
        test_names = {p.name for p in (out_dir / "test" / cls).iterdir()}

        assert train_names.isdisjoint(val_names)
        assert train_names.isdisjoint(test_names)
        assert val_names.isdisjoint(test_names)
        assert len(train_names | val_names | test_names) == 10


def test_validate_and_deduplicate_removes_exact_duplicates_and_corrupt(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    qr_path = tmp_path / "quality_report.json"

    cls = "Tomato Healthy"
    cls_dir = raw_dir / "Tomato___healthy"
    cls_dir.mkdir(parents=True)
    for i in range(6):
        _create_unique_image(cls_dir / f"uniq_{i}.jpg", seed=500 + i)
    # Create exact duplicate
    (cls_dir / "dup_copy.jpg").write_bytes((cls_dir / "uniq_0.jpg").read_bytes())
    # Create corrupt & empty files
    (cls_dir / "corrupt.jpg").write_bytes(b"corrupt")
    (cls_dir / "empty.jpg").write_bytes(b"")

    clean, report = validate_and_deduplicate_dataset(
        raw_dir=raw_dir,
        processed_dir=proc_dir,
        valid_classes=[cls],
        quality_report_path=qr_path,
    )
    assert len(clean[cls]) == 6
    assert report["exact_duplicates_removed"] >= 1
    assert report["corrupted_or_invalid_removed"] >= 1
    assert qr_path.exists()


def test_split_dataset_raises_on_insufficient_images(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    for cls in V1_CANONICAL_CLASSES:
        pv_dir = raw_dir / CANONICAL_TO_PLANTVILLAGE[cls]
        pv_dir.mkdir(parents=True)
        _create_unique_image(pv_dir / "only_one.jpg", seed=1)

    with pytest.raises(ValueError, match="Insufficient images"):
        split_dataset(source_dir=raw_dir, output_dir=tmp_path / "dataset", valid_classes=V1_CANONICAL_CLASSES)


def test_export_demo_samples_and_registry(tmp_path: Path):
    test_dir = tmp_path / "test"
    samples_dir = tmp_path / "samples"
    for cls in V1_CANONICAL_CLASSES:
        cls_dir = test_dir / cls
        cls_dir.mkdir(parents=True)
        _create_unique_image(cls_dir / "sample_a.png", seed=10)
        _create_unique_image(cls_dir / "sample_b.png", seed=20)

    manifest = export_demo_samples(test_dir=test_dir, samples_dir=samples_dir, per_class=1, classes=V1_CANONICAL_CLASSES)
    assert len(manifest) == len(V1_CANONICAL_CLASSES)
    saved_manifest = json.loads((samples_dir / "manifest.json").read_text(encoding="utf-8"))
    assert len(saved_manifest) == len(V1_CANONICAL_CLASSES)

    assert check_disk_space_gb(tmp_path) > 0.0
    reg_path = tmp_path / "dataset_registry.json"
    entries = load_dataset_registry(reg_path)
    save_dataset_registry(entries, reg_path)
    assert reg_path.exists()
