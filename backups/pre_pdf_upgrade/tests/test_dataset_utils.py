"""Tests for dataset validation, stratified splitting, and demo sample export."""

import json
from pathlib import Path

from PIL import Image
import pytest

from config import CANONICAL_CLASSES, CANONICAL_TO_PLANTVILLAGE
from dataset_utils import (
    discover_class_images,
    export_demo_samples,
    get_split_counts,
    has_prepared_splits,
    split_dataset,
)


def _create_dummy_image(path: Path, color: tuple[int, int, int] = (40, 140, 60)) -> None:
    img = Image.new("RGB", (64, 64), color=color)
    img.save(path)


def test_split_dataset_stratified_and_leak_free(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "dataset"

    for idx, cls in enumerate(CANONICAL_CLASSES):
        pv_dir = raw_dir / CANONICAL_TO_PLANTVILLAGE[cls]
        pv_dir.mkdir(parents=True)
        for i in range(10):
            _create_dummy_image(pv_dir / f"img_{idx}_{i}.jpg")
        # Include one corrupt image to confirm validation skips it cleanly.
        (pv_dir / f"corrupt_{idx}.jpg").write_bytes(b"not-a-valid-jpeg")

    discovered = discover_class_images(raw_dir)
    for cls in CANONICAL_CLASSES:
        assert len(discovered[cls]) == 10

    summary = split_dataset(source_dir=raw_dir, output_dir=out_dir)
    assert has_prepared_splits(out_dir)

    counts = get_split_counts(out_dir)
    assert counts == summary

    for cls in CANONICAL_CLASSES:
        assert summary["train"][cls] == 7
        assert summary["val"][cls] == 2
        assert summary["test"][cls] == 1

        train_names = {p.name for p in (out_dir / "train" / cls).iterdir()}
        val_names = {p.name for p in (out_dir / "val" / cls).iterdir()}
        test_names = {p.name for p in (out_dir / "test" / cls).iterdir()}

        assert train_names.isdisjoint(val_names)
        assert train_names.isdisjoint(test_names)
        assert val_names.isdisjoint(test_names)
        assert len(train_names | val_names | test_names) == 10


def test_split_dataset_raises_on_insufficient_images(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    for cls in CANONICAL_CLASSES:
        pv_dir = raw_dir / CANONICAL_TO_PLANTVILLAGE[cls]
        pv_dir.mkdir(parents=True)
        _create_dummy_image(pv_dir / "only_one.jpg")

    with pytest.raises(ValueError, match="Insufficient images"):
        split_dataset(source_dir=raw_dir, output_dir=tmp_path / "dataset")


def test_export_demo_samples(tmp_path: Path):
    test_dir = tmp_path / "test"
    samples_dir = tmp_path / "samples"
    for cls in CANONICAL_CLASSES:
        cls_dir = test_dir / cls
        cls_dir.mkdir(parents=True)
        _create_dummy_image(cls_dir / "sample_a.png")
        _create_dummy_image(cls_dir / "sample_b.png")

    manifest = export_demo_samples(test_dir=test_dir, samples_dir=samples_dir, per_class=1)
    assert len(manifest) == len(CANONICAL_CLASSES)
    saved_manifest = json.loads((samples_dir / "manifest.json").read_text(encoding="utf-8"))
    assert len(saved_manifest) == len(CANONICAL_CLASSES)
    for item in manifest:
        assert (samples_dir / item["filename"]).exists()
