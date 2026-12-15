"""Comprehensive model evaluation, crop-wise analysis, and artifact export for AgriShield V2."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
import tensorflow as tf

from config import (
    EXTERNAL_TEST_DIR,
    IMAGE_SIZE,
    TEST_DIR,
    V2_CLASSIFICATION_REPORT_PATH,
    V2_CLASS_LABELS_PATH,
    V2_CONFUSION_MATRIX_PLOT_PATH,
    V2_METRICS_PATH,
    V2_MODEL_METADATA_PATH,
    V2_MODEL_PATH,
    get_crop_from_label,
)
from model_registry import save_model_registry
from predict import apply_architecture_preprocessing, load_class_labels_metadata


def plot_confusion_matrix_v2(
    cm: np.ndarray,
    class_names: list[str],
    output_path: Path = V2_CONFUSION_MATRIX_PLOT_PATH,
    title: str = "Independent Test Set Confusion Matrix (AgriShield V2)",
) -> Path:
    """Save a high-resolution, readable confusion matrix heatmap scaled for multi-crop classes."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(class_names)
    fig_dim = max(9.0, min(22.0, n * 0.42))
    fig, ax = plt.subplots(figsize=(fig_dim, fig_dim * 0.85))
    fig.patch.set_facecolor("#FFFFFF")

    annot_kws = {"size": 7 if n > 20 else 9}
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Sample Count"},
        annot_kws=annot_kws,
        ax=ax,
    )
    ax.set_title(title, fontsize=13, fontweight="bold", color="#1B4332", pad=12)
    ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Class", fontsize=11, fontweight="bold")
    tick_size = 7.5 if n > 20 else 9.5
    plt.xticks(rotation=65 if n > 12 else 25, ha="right", fontsize=tick_size)
    plt.yticks(rotation=0, fontsize=tick_size)
    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def compute_crop_wise_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> dict[str, dict[str, Any]]:
    """Aggregate accuracy, macro F1, and sample support grouped by crop."""
    true_crops = [get_crop_from_label(class_names[i]) for i in y_true]
    pred_crops = [get_crop_from_label(class_names[i]) for i in y_pred]
    crops = sorted({get_crop_from_label(c) for c in class_names})

    crop_metrics: dict[str, dict[str, Any]] = {}
    for crop in crops:
        idx = [i for i, tc in enumerate(true_crops) if tc == crop]
        if not idx:
            continue
        yt_sub = y_true[idx]
        yp_sub = y_pred[idx]
        crop_class_acc = float(np.mean(yt_sub == yp_sub))
        crop_species_acc = float(
            np.mean([1 if pred_crops[i] == crop else 0 for i in idx])
        )
        present_labels = sorted(set(yt_sub.tolist()))
        crop_macro_f1 = float(
            f1_score(yt_sub, yp_sub, labels=present_labels, average="macro", zero_division=0)
        )
        crop_metrics[crop] = {
            "support": len(idx),
            "exact_disease_accuracy": round(crop_class_acc, 4),
            "crop_identification_accuracy": round(crop_species_acc, 4),
            "macro_f1": round(crop_macro_f1, 4),
        }
    return crop_metrics


def benchmark_inference_latency(
    model: tf.keras.Model,
    architecture: str = "MobileNetV2",
    image_size: tuple[int, int] = IMAGE_SIZE,
    runs: int = 20,
) -> float:
    """Measure single-image CPU inference latency in milliseconds (after warm-up)."""
    dummy = np.random.uniform(0, 255, size=(1, *image_size, 3)).astype(np.float32)
    dummy = tf.convert_to_tensor(apply_architecture_preprocessing(dummy, architecture=architecture))
    # Warm-up passes
    for _ in range(3):
        _ = model(dummy, training=False).numpy()

    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model(dummy, training=False).numpy()
    elapsed_ms = ((time.perf_counter() - t0) / runs) * 1000.0
    return round(float(elapsed_ms), 2)


def evaluate_directory_dataset(
    model: tf.keras.Model,
    dataset_dir: Path,
    class_names: list[str],
    architecture: str = "MobileNetV2",
    image_size: tuple[int, int] = IMAGE_SIZE,
    batch_size: int = 32,
) -> dict[str, Any] | None:
    """Evaluate a directory split containing any subset of class_names."""
    if not dataset_dir.exists():
        return None
    present_classes = sorted(
        d.name for d in dataset_dir.iterdir()
        if d.is_dir() and d.name in class_names and any(d.iterdir())
    )
    if not present_classes:
        return None

    ds_raw = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        labels="inferred",
        label_mode="int",
        class_names=present_classes,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=False,
    )

    class_to_global_idx = {name: i for i, name in enumerate(class_names)}
    local_to_global = np.array([class_to_global_idx[c] for c in present_classes], dtype=np.int64)

    y_true_list: list[np.ndarray] = []
    y_pred_list: list[np.ndarray] = []
    for imgs, lbls in ds_raw:
        arr = apply_architecture_preprocessing(imgs.numpy().astype(np.float32), architecture=architecture)
        probs = model.predict(arr, verbose=0)
        y_true_list.append(local_to_global[lbls.numpy()])
        y_pred_list.append(np.argmax(probs, axis=1))

    y_true = np.concatenate(y_true_list, axis=0)
    y_pred = np.concatenate(y_pred_list, axis=0)

    acc = float(accuracy_score(y_true, y_pred))
    present_global_idx = [class_to_global_idx[c] for c in present_classes]
    macro_f1 = float(f1_score(y_true, y_pred, labels=present_global_idx, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=present_global_idx, average="weighted", zero_division=0))

    return {
        "samples": int(len(y_true)),
        "classes_evaluated": present_classes,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "crop_wise": compute_crop_wise_metrics(y_true, y_pred, class_names),
    }


def evaluate_saved_model(
    model_path: Path = V2_MODEL_PATH,
    labels_path: Path = V2_CLASS_LABELS_PATH,
    test_dir: Path = TEST_DIR,
    external_test_dir: Path | None = EXTERNAL_TEST_DIR,
    metrics_out_path: Path = V2_METRICS_PATH,
    report_out_path: Path = V2_CLASSIFICATION_REPORT_PATH,
    confusion_out_path: Path = V2_CONFUSION_MATRIX_PLOT_PATH,
    metadata_out_path: Path = V2_MODEL_METADATA_PATH,
    extra_history: dict[str, Any] | None = None,
    split_counts: dict[str, Any] | None = None,
    training_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run complete independent test evaluation and persist all V2 metrics and reports."""
    class_names, label_meta = load_class_labels_metadata(labels_path)
    architecture = str(label_meta.get("architecture", (training_info or {}).get("architecture", "MobileNetV2")))
    image_size_list = label_meta.get("image_size", list(IMAGE_SIZE))
    image_size = (int(image_size_list[0]), int(image_size_list[1]))

    model = tf.keras.models.load_model(model_path)

    test_raw = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=class_names,
        image_size=image_size,
        batch_size=32,
        shuffle=False,
    )

    def _prep(imgs: tf.Tensor, lbls: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        if "mobilenetv3" in architecture.lower() or "mobilenet_v3" in architecture.lower():
            from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
        elif "efficientnet" in architecture.lower():
            from tensorflow.keras.applications.efficientnet import preprocess_input
        else:
            from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
        return preprocess_input(tf.cast(imgs, tf.float32)), lbls

    test_ds = test_raw.map(_prep, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    y_true_batches: list[np.ndarray] = []
    y_prob_batches: list[np.ndarray] = []
    for imgs_b, lbls_b in test_ds:
        y_true_batches.append(np.argmax(lbls_b.numpy(), axis=1))
        y_prob_batches.append(model.predict(imgs_b, verbose=0))

    y_true = np.concatenate(y_true_batches, axis=0)
    y_prob = np.concatenate(y_prob_batches, axis=0)
    y_pred = np.argmax(y_prob, axis=1)
    test_accuracy_keras = float(np.mean(y_true == y_pred))
    eps = 1e-7
    clipped = np.clip(y_prob, eps, 1.0 - eps)
    test_loss = float(-np.mean(np.log(clipped[np.arange(len(y_true)), y_true])))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    # Compute per-class accuracy explicitly alongside precision/recall/F1/support
    per_class_accuracy: dict[str, float] = {}
    for i, cls_name in enumerate(class_names):
        row_sum = int(np.sum(cm[i, :]))
        per_class_accuracy[cls_name] = round(float(cm[i, i] / row_sum), 4) if row_sum > 0 else 0.0
        if cls_name in report and isinstance(report[cls_name], dict):
            report[cls_name]["accuracy"] = per_class_accuracy[cls_name]

    crop_wise = compute_crop_wise_metrics(y_true, y_pred, class_names)
    latency_ms = benchmark_inference_latency(model, architecture=architecture, image_size=image_size)
    model_size_mb = round(model_path.stat().st_size / (1024 * 1024), 2)

    plot_confusion_matrix_v2(cm, class_names=class_names, output_path=confusion_out_path)

    external_eval = None
    if external_test_dir and external_test_dir.exists():
        external_eval = evaluate_directory_dataset(
            model,
            dataset_dir=external_test_dir,
            class_names=class_names,
            architecture=architecture,
            image_size=image_size,
        )

    if split_counts is None:
        manifest_path = test_dir.parent / "split_manifest.json"
        if manifest_path.exists():
            try:
                split_counts = json.loads(manifest_path.read_text(encoding="utf-8")).get("counts", {})
            except Exception:
                split_counts = {}

    if extra_history is None and metrics_out_path.exists():
        try:
            prev_m = json.loads(metrics_out_path.read_text(encoding="utf-8"))
            if isinstance(prev_m.get("history"), dict) and prev_m["history"]:
                extra_history = prev_m["history"]
        except Exception:
            pass

    now_utc = datetime.now(timezone.utc).isoformat()
    metrics_payload: dict[str, Any] = {
        "version": "2.0",
        "model_name": f"{architecture} Multi-Crop Transfer Learning",
        "architecture": architecture,
        "trained_at_utc": (training_info or {}).get("trained_at_utc", now_utc),
        "evaluated_at_utc": now_utc,
        "image_size": list(image_size),
        "num_classes": len(class_names),
        "num_crops": len({get_crop_from_label(c) for c in class_names}),
        "classes": class_names,
        "test_accuracy": float(test_accuracy_keras),
        "test_loss": float(test_loss),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "inference_latency_ms": latency_ms,
        "model_size_mb": model_size_mb,
        "per_class_accuracy": per_class_accuracy,
        "crop_wise_metrics": crop_wise,
        "split_counts": split_counts or {},
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "external_real_world_eval": external_eval,
        "history": extra_history or {},
        "epochs_completed": len((extra_history or {}).get("accuracy", [])),
    }

    metrics_out_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_out_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    report_out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    metadata_payload: dict[str, Any] = {
        "version": "2.0",
        "architecture": architecture,
        "preprocessing": label_meta.get("preprocessing", f"{architecture} preprocess_input"),
        "image_size": list(image_size),
        "num_classes": len(class_names),
        "supported_crops": sorted({get_crop_from_label(c) for c in class_names}),
        "supported_classes": class_names,
        "training_dataset": "PlantVillage + Mendeley/AgML Multi-Crop Curated Datasets",
        "trained_at_utc": metrics_payload["trained_at_utc"],
        "model_path": str(model_path),
        "model_size_mb": model_size_mb,
        "inference_latency_ms": latency_ms,
        "test_accuracy": metrics_payload["test_accuracy"],
        "macro_f1": metrics_payload["macro_f1"],
        "weighted_f1": metrics_payload["weighted_f1"],
        "training_config": training_info or {},
    }
    metadata_out_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")
    save_model_registry()
    return metrics_payload


def main() -> None:
    """CLI entry point for standalone model evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate AgriShield V2 model on unseen test set.")
    parser.add_argument("--model", type=Path, default=V2_MODEL_PATH)
    parser.add_argument("--labels", type=Path, default=V2_CLASS_LABELS_PATH)
    parser.add_argument("--test-dir", type=Path, default=TEST_DIR)
    parser.add_argument("--external-dir", type=Path, default=EXTERNAL_TEST_DIR)
    args = parser.parse_args()

    res = evaluate_saved_model(
        model_path=args.model,
        labels_path=args.labels,
        test_dir=args.test_dir,
        external_test_dir=args.external_dir,
    )
    print(
        f"Test Accuracy: {res['test_accuracy'] * 100:.2f}% | "
        f"Macro F1: {res['macro_f1'] * 100:.2f}% | "
        f"Weighted F1: {res['weighted_f1'] * 100:.2f}% | "
        f"Latency: {res['inference_latency_ms']} ms | Size: {res['model_size_mb']} MB"
    )


if __name__ == "__main__":
    main()
